#!/usr/bin/env python3
"""Phase 9 acceptance: Menter k-omega SST + high-Re impeller (v0.9.0).

Real stdio JSON-RPC E2E against the release `cfd-mcp` binary
(every stdout line asserted to be a legal JSON-RPC frame by the
Phase 3 client harness):

A. Zero-pressure-gradient flat-plate turbulent boundary layer
   (custom_geo structured quad mesh, Re_L = 2e6): local Cf(x)
   against the White/Schoenherr correlation
   Cf = [2 log10(Re_x) - 0.65]^-2.3 over x in [0.5, 1.95]
   (inlet/transition region x < 0.5 excluded), gate mean and max
   |error| <= 10%; semilog u+(y+) profile at x ~ 1.0 with the
   viscous sublayer u+ = y+ and log law u+ = (1/kappa) ln y+ + 5.0,
   log-region (y+ in [50, 200]) fit slope/intercept reported.
B. High-Re impeller: Phase 8 backward-curved 6-blade geometry +
   SST at Re_omega = rho*omega*R_tip^2/mu = 2e4, parameter sweep
   over inlet radial velocity (design point first, warm-start
   continuation), Q-H-eta curve, per-point residual / mass
   imbalance / outlet backflow / wall y+ / mu_t/mu, BEP interior,
   delta_p_total(Q) decreasing, eta in (0, 1).
C. Turbulence MCP E2E: generate/create SST cases -> start ->
   query_wall_forces -> render nut + yplus -> export VTU and
   assert k/omega/nut cell fields are present.
D. Laminar regression spot check: the Phase 8 design point
   (laminar, Re_omega = 128) on the Phase 8 mesh configuration
   reproduces eta ~ 0.568 with zero outlet backflow.

Figures: figures/phase9_flatplate_cf.png,
figures/phase9_flatplate_uplus.png,
figures/phase9_impeller_performance_curve.png,
figures/phase9_impeller_nut.png, figures/phase9_impeller_yplus.png.
Writes validation/phase9.json.

Usage:
    .venv/bin/python scripts/validate_phase9.py [--no-build]
"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location(
    "validate_phase3", ROOT / "scripts" / "validate_phase3.py"
)
phase3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase3)
McpClient = phase3.McpClient
check = phase3.check
poll_case = phase3.poll_case
png_dimensions = phase3.png_dimensions

WORK = ROOT / "cases" / "phase9-validation"
KAPPA = 0.41

# --- flat plate configuration -------------------------------------------
FP_L = 2.0
FP_H = 0.25
FP_NX = 160
FP_NY = 68
FP_GROWTH = 1.10
FP_U = 1.0
FP_RHO = 1.0
FP_MU = 1.0e-6
FP_RE_L = FP_RHO * FP_U * FP_L / FP_MU
FP_INTENSITY = 0.001
FP_RATIO = 10.0
FP_MAX_ITER = 1200
CF_STATION_RANGE = (0.5, 1.95)

FLATPLATE_GEO = f"""
// Zero-pressure-gradient flat plate, structured quad mesh.
// Plate x in [0,{FP_L}], height {FP_H}; first cell height ~3.8e-5
// (centroid y+ ~ 0.85), wall-normal progression {FP_GROWTH},
// {FP_NY} layers; {FP_NX} streamwise cells.
nx = {FP_NX};
ny = {FP_NY};
L = {FP_L};
H = {FP_H};
Point(1) = {{0, 0, 0}};
Point(2) = {{L, 0, 0}};
Point(3) = {{L, H, 0}};
Point(4) = {{0, H, 0}};
Line(1) = {{1, 2}};
Line(2) = {{2, 3}};
Line(3) = {{3, 4}};
Line(4) = {{1, 4}};
Curve Loop(1) = {{1, 2, 3, -4}};
Plane Surface(1) = {{1}};
Transfinite Curve {{1, 3}} = nx + 1;
Transfinite Curve {{2}} = ny + 1 Using Progression {FP_GROWTH};
Transfinite Curve {{4}} = ny + 1 Using Progression {FP_GROWTH};
Transfinite Surface {{1}};
Recombine Surface {{1}};
Physical Curve("plate") = {{1}};
Physical Curve("outlet") = {{2}};
Physical Curve("top") = {{3}};
Physical Curve("inlet") = {{4}};
Physical Surface("fluid") = {{1}};
"""

# --- impeller configuration ---------------------------------------------
OMEGA = 2.0
RHO = 1.0
R_EYE = 0.35
R_TIP = 0.80
R_INTERFACE = 0.85
R_OUTER = 1.3
BETA2 = 40.0
RE_OMEGA = 2.0e4
MU = RHO * OMEGA * R_TIP**2 / RE_OMEGA
SURFACE_SIZE = 0.035
U_R_SWEEP = [0.25, 0.40, 0.55, 0.70, 0.90, 1.10]
DESIGN_U_R = 0.25
IMPELLER_MAX_ITER = 3000


def cargo_path():
    return shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")


def local_libs_env():
    """LD_LIBRARY_PATH for the extracted libGLU (Phase 8 workaround)
    when the system library is missing; empty dict otherwise."""
    libs = (Path.home() / "workspace" / ".local-libs" / "extracted"
            / "usr" / "lib" / "x86_64-linux-gnu")
    if (libs / "libGLU.so.1").exists():
        return {"LD_LIBRARY_PATH": str(libs)}
    return {}


def spalding_u_plus(y_plus):
    """Invert Spalding's law of the wall (kappa=0.41, B=5.0)."""
    e = math.exp(-KAPPA * 5.0)
    lo, hi = 0.0, 60.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        ku = KAPPA * mid
        val = mid + e * (math.exp(ku) - 1 - ku - ku**2 / 2 - ku**3 / 6)
        if val < y_plus:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def u_tau_from(speed, y, nu):
    lo, hi = 1e-12, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid * spalding_u_plus(mid * y / nu) < speed:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def parse_vtu(path):
    root = ET.parse(path).getroot()
    piece = root.find(".//Piece")

    def arr(parent, name=None):
        for da in parent.findall("DataArray"):
            if name is None or da.get("Name") == name:
                return [float(x) for x in da.text.split()]
        raise KeyError(name)

    pts = arr(piece.find("Points"))
    points = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 3)]
    cells_el = piece.find("Cells")
    conn = [int(x) for x in arr(cells_el, "connectivity")]
    off = [int(x) for x in arr(cells_el, "offsets")]
    cells, start = [], 0
    for o in off:
        cells.append(conn[start:o])
        start = o
    fields = {da.get("Name"): [float(x) for x in da.text.split()]
              for da in piece.find("CellData").findall("DataArray")}
    centres = [(sum(points[i][0] for i in c) / len(c),
                sum(points[i][1] for i in c) / len(c)) for c in cells]
    return centres, fields


def flatplate_analysis(vtu_path):
    """Cf(x) stations + u+(y+) profile from the exported VTU."""
    centres, fields = parse_vtu(vtu_path)
    nu = FP_MU / FP_RHO
    u = fields["u"]
    columns = {}
    for i, (x, y) in enumerate(centres):
        key = round(x, 6)
        if key not in columns or y < columns[key][1]:
            columns[key] = (x, y, u[i])
    stations = []
    for x, y, uu in sorted(columns.values()):
        u_tau = u_tau_from(uu, y, nu)
        cf = 2.0 * (u_tau / FP_U) ** 2
        re_x = FP_U * x / nu
        cf_white = (2.0 * math.log10(re_x) - 0.65) ** -2.3 if re_x > 10 else None
        stations.append({
            "x": x, "re_x": re_x, "cf": cf, "cf_white": cf_white,
            "error_percent": (100.0 * (cf / cf_white - 1.0)
                              if cf_white else None),
            "y_plus_first_cell": u_tau * y / nu,
            "u_tau": u_tau,
        })
    lo, hi = CF_STATION_RANGE
    compared = [s for s in stations if lo <= s["x"] <= hi]
    errors = [s["error_percent"] for s in compared]
    stats = {
        "station_range_x": [lo, hi],
        "stations": len(compared),
        "mean_error_percent": sum(errors) / len(errors),
        "min_error_percent": min(errors),
        "max_error_percent": max(errors),
        "rms_error_percent": math.sqrt(
            sum(e * e for e in errors) / len(errors)),
        "max_abs_error_percent": max(abs(e) for e in errors),
    }
    # u+(y+) profile at the column nearest x = 1.0.
    x_target = min(centres, key=lambda c: abs(c[0] - 1.0))[0]
    column = sorted((y, u[i]) for i, (x, y) in enumerate(centres)
                    if abs(x - x_target) < 1e-9)
    y1, u1 = column[0]
    u_tau = u_tau_from(u1, y1, nu)
    profile = [{"y": y, "u": uu, "y_plus": u_tau * y / nu,
                "u_plus": uu / u_tau} for y, uu in column]
    log_pts = [(math.log(p["y_plus"]), p["u_plus"]) for p in profile
               if 50.0 <= p["y_plus"] <= 200.0]
    n = len(log_pts)
    sx = sum(p[0] for p in log_pts)
    sy = sum(p[1] for p in log_pts)
    sxx = sum(p[0] ** 2 for p in log_pts)
    sxy = sum(p[0] * p[1] for p in log_pts)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    intercept = (sy - slope * sx) / n
    deviations = [p["u_plus"] - (math.log(p["y_plus"]) / KAPPA + 5.0)
                  for p in profile if 50.0 <= p["y_plus"] <= 200.0]
    profile_stats = {
        "x": x_target,
        "u_tau": u_tau,
        "cf": 2.0 * (u_tau / FP_U) ** 2,
        "log_region_y_plus": [50.0, 200.0],
        "log_fit_slope": slope,
        "log_fit_slope_theory": 1.0 / KAPPA,
        "log_fit_intercept": intercept,
        "log_fit_intercept_theory": 5.0,
        "mean_deviation_from_log_law": sum(deviations) / len(deviations),
        "max_abs_deviation_from_log_law": max(abs(d) for d in deviations),
    }
    return stations, stats, profile, profile_stats


def flatplate_figures(stations, profile, profile_stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compared = [s for s in stations if s["x"] >= 0.1]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot([s["x"] for s in compared], [s["cf"] for s in compared],
            label="openflow-rs SST Cf(x)")
    ax.plot([s["x"] for s in compared],
            [s["cf_white"] for s in compared], "--",
            label="White/Schoenherr [2log10(Re_x)-0.65]^-2.3")
    ax.axvspan(CF_STATION_RANGE[0], CF_STATION_RANGE[1], alpha=0.08,
               label="comparison stations")
    ax.set_xlabel("x (Re_x = 1e6 x, Re_L = 2e6)")
    ax.set_ylabel("local skin-friction coefficient Cf")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("Flat-plate SST Cf(x), y+ ~ 0.85 first cell")
    fig.tight_layout()
    cf_fig = ROOT / "figures" / "phase9_flatplate_cf.png"
    fig.savefig(cf_fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    pts = [p for p in profile if p["y_plus"] <= 400.0]
    ax.semilogx([p["y_plus"] for p in pts], [p["u_plus"] for p in pts],
                "o-", ms=3, label="openflow-rs SST u+(y+) at x=%.3f"
                % profile_stats["x"])
    yp = [0.5 * 1.15**i for i in range(60)]
    ax.semilogx(yp, yp, "--", label="viscous sublayer u+ = y+")
    ax.semilogx(yp, [math.log(v) / KAPPA + 5.0 for v in yp], "--",
                label="log law u+ = (1/0.41) ln y+ + 5.0")
    ax.set_xlim(0.5, 400)
    ax.set_ylim(0, 22)
    ax.set_xlabel("y+")
    ax.set_ylabel("u+")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title("Flat-plate SST mean-velocity profile (semilog)")
    fig.tight_layout()
    uplus_fig = ROOT / "figures" / "phase9_flatplate_uplus.png"
    fig.savefig(uplus_fig)
    plt.close(fig)
    return cf_fig, uplus_fig


def impeller_case(name, mu, turbulence):
    case = {
        "name": name,
        "dynamic_viscosity": mu,
        "density": RHO,
        "inlet_velocity": [0.0, 0.0],
        "initial_velocity": [0.0, 0.0],
        "reference_velocity": OMEGA * R_TIP,
        "reference_length": 2 * R_TIP,
        "max_iterations": IMPELLER_MAX_ITER,
        "residual_tolerance": 1e-6,
        "mrf": {"zone_name": "rotor", "omega": OMEGA, "centre": [0.0, 0.0],
                "rotating_wall_patches": ["blades"]},
        "boundaries": [
            {"name": "inlet", "kind": "inlet",
             "velocity": [DESIGN_U_R, 0.0],
             "profile": {"kind": "radial", "centre": [0.0, 0.0]}},
            {"name": "outlet", "kind": "pressure_outlet", "pressure": 0.0},
        ],
    }
    if turbulence:
        case.update({
            "turbulence_model": "k_omega_sst",
            "turbulence_intensity": 0.05,
            "turbulent_viscosity_ratio": 10.0,
        })
    return case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "target" / "release" / "cfd-mcp")
    args = parser.parse_args()

    if not args.no_build:
        print("[build] cargo build --release --workspace")
        subprocess.run([cargo_path(), "build", "--release", "--workspace"],
                       cwd=ROOT, check=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    env = {"OPENFLOW_CASES_DIR": str(WORK / "cases"),
           "OPENFLOW_PYTHON": str(ROOT / ".venv" / "bin" / "python")}
    env.update(local_libs_env())
    client = McpClient(args.binary, env, "phase9")
    report = {"phase": 9}
    try:
        init = client.initialize()
        report["server"] = init.get("serverInfo")
        check(report["server"]["version"] == "0.9.0",
              f"server version {report['server']['version']}")
        tools = client.request("tools/list", {})["result"]["tools"]
        names = [tool["name"] for tool in tools]
        check(len(names) == 15, f"tools/list has 15 tools: {names}")

        # ---- A/C: flat plate SST via custom_geo --------------------
        print("[flatplate] generate_mesh custom_geo + SST case")
        mesh = client.call_tool("generate_mesh", {
            "template": "custom_geo",
            "parameters": {"geo_script": FLATPLATE_GEO},
        })
        check("_error" not in mesh, f"generate_mesh: {mesh.get('_error')}")
        print(f"  cells={mesh['cells']} patches="
              f"{[p['name'] for p in mesh['patches']]}")
        fp_case = {
            "name": "flatplate-sst",
            "density": FP_RHO,
            "dynamic_viscosity": FP_MU,
            "inlet_velocity": [FP_U, 0.0],
            "initial_velocity": [FP_U, 0.0],
            "reference_velocity": FP_U,
            "reference_length": FP_L,
            "max_iterations": FP_MAX_ITER,
            "residual_tolerance": 1e-6,
            "turbulence_model": "k_omega_sst",
            "turbulence_intensity": FP_INTENSITY,
            "turbulent_viscosity_ratio": FP_RATIO,
            "boundaries": [
                {"name": "inlet", "kind": "inlet", "velocity": [FP_U, 0.0]},
                {"name": "outlet", "kind": "pressure_outlet",
                 "pressure": 0.0},
                {"name": "plate", "kind": "wall"},
                {"name": "top", "kind": "symmetry"},
            ],
        }
        created = client.call_tool("create_or_update_case", {
            "mesh_id": mesh["mesh_id"], "case": fp_case})
        check("_error" not in created, f"create case: {created.get('_error')}")
        fp_id = created["case_id"]
        started = time.time()
        client.call_tool("start_simulation", {
            "case_id": fp_id, "timeout_seconds": 900})
        status, _, _ = poll_case(client, fp_id,
                                 {"completed", "failed", "cancelled"},
                                 timeout=900)
        check(status["state"] == "completed",
              f"flatplate completed ({status['state']}, "
              f"{time.time() - started:.0f}s)")
        compared = client.call_tool("compare_cases", {"case_ids": [fp_id]})
        row = compared["cases"][0]
        print(f"  residual={row['final_residual']:.3e} "
              f"k_res={row['k_residual']:.3e} "
              f"omega_res={row['omega_residual']:.3e} "
              f"y+ min/mean/max={row['yplus_min']:.3f}/"
              f"{row['yplus_mean']:.3f}/{row['yplus_max']:.3f} "
              f"nut_ratio max/mean={row['nut_ratio_max']:.1f}/"
              f"{row['nut_ratio_mean']:.2f} "
              f"backflow={row['outlet_backflow_fraction']}")
        check(row["turbulence_model"] == "k_omega_sst",
              "compare_cases reports k_omega_sst")
        check(row["yplus_max"] < 5.0,
              f"flatplate wall y+ max {row['yplus_max']:.3f} < 5 "
              f"(low-Re SST resolution)")
        forces = client.call_tool("query_wall_forces", {
            "case_id": fp_id, "patch": "plate"})
        check("_error" not in forces, "query_wall_forces plate ok")
        plate_force = forces["wall_forces"]["plate"]["force"]
        cf_average = plate_force[0] / (0.5 * FP_RHO * FP_U**2 * FP_L)
        print(f"  plate Fx={plate_force[0]:.6f} average Cf={cf_average:.6f}")

        for kind, figure in (
                ("nut", ROOT / "figures" / "phase9_flatplate_nut.png"),
                ("yplus", ROOT / "figures" / "phase9_flatplate_yplus.png")):
            rendered = client.call_tool("render_case_result", {
                "case_id": fp_id, "kind": kind,
                "output_path": str(figure)}, timeout=300)
            check("_error" not in rendered,
                  f"render {kind}: {rendered.get('_error')}")
            w, h = png_dimensions(figure)
            check(w > 0 and h > 0, f"render {kind} PNG {w}x{h}")
        exported = client.call_tool("export_case_result", {
            "case_id": fp_id, "format": "vtu",
            "output_path": str(WORK / "flatplate.vtu")})
        check("_error" not in exported, "export VTU ok")
        centres, fields = parse_vtu(WORK / "flatplate.vtu")
        for field in ("k", "omega", "nut"):
            check(field in fields and len(fields[field]) == len(centres),
                  f"VTU contains cell field {field}")
        check(all(v > 0 for v in fields["k"]),
              "VTU k strictly positive")
        check(all(v > 0 for v in fields["omega"]),
              "VTU omega strictly positive")

        stations, cf_stats, profile, profile_stats = flatplate_analysis(
            WORK / "flatplate.vtu")
        print(f"  Cf stations x in {CF_STATION_RANGE}: "
              f"n={cf_stats['stations']} "
              f"mean err {cf_stats['mean_error_percent']:+.2f}% "
              f"max |err| {cf_stats['max_abs_error_percent']:.2f}% "
              f"rms {cf_stats['rms_error_percent']:.2f}%")
        for s in stations:
            if abs(s["x"] * 10 - round(s["x"] * 10)) < 0.07 and s["x"] > 0.15:
                print(f"    x={s['x']:.3f} Re_x={s['re_x']:.3e} "
                      f"Cf={s['cf']:.5f} White={s['cf_white']:.5f} "
                      f"err={s['error_percent']:+.2f}% "
                      f"y+1={s['y_plus_first_cell']:.3f}")
        check(abs(cf_stats["mean_error_percent"]) <= 10.0,
              "flatplate Cf mean error within 10%")
        check(cf_stats["max_abs_error_percent"] <= 10.0,
              "flatplate Cf max station error within 10%")
        print(f"  u+ profile x={profile_stats['x']:.3f} "
              f"log fit slope={profile_stats['log_fit_slope']:.3f} "
              f"(theory {profile_stats['log_fit_slope_theory']:.3f}) "
              f"intercept={profile_stats['log_fit_intercept']:.3f} "
              f"(theory 5.0) mean deviation "
              f"{profile_stats['mean_deviation_from_log_law']:+.3f}")
        cf_fig, uplus_fig = flatplate_figures(stations, profile,
                                              profile_stats)
        report["flatplate"] = {
            "domain": {"x": [0.0, FP_L], "height": FP_H,
                       "top": "symmetry (zero pressure gradient)"},
            "inlet": {"velocity": FP_U, "turbulence_intensity": FP_INTENSITY,
                      "turbulent_viscosity_ratio": FP_RATIO},
            "rho": FP_RHO, "mu": FP_MU, "re_l": FP_RE_L,
            "mesh": {"cells": mesh["cells"], "nx": FP_NX, "ny": FP_NY,
                     "wall_normal_growth": FP_GROWTH,
                     "first_cell_height_approx": 3.8e-5},
            "case_id": fp_id,
            "compare_row": row,
            "plate_force": plate_force,
            "cf_average": cf_average,
            "cf_comparison": cf_stats,
            "cf_stations": [s for s in stations
                            if CF_STATION_RANGE[0] <= s["x"]
                            <= CF_STATION_RANGE[1]],
            "uplus_profile": profile_stats,
            "figures": [str(cf_fig.relative_to(ROOT)),
                        str(uplus_fig.relative_to(ROOT)),
                        "figures/phase9_flatplate_nut.png",
                        "figures/phase9_flatplate_yplus.png"],
        }

        # ---- B: high-Re impeller sweep -----------------------------
        print("[impeller] generate_mesh backward-curved + SST sweep "
              f"Re_omega={RE_OMEGA:.0e} mu={MU:.3e}")
        mesh = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": {
                "blades": 6, "surface_size": SURFACE_SIZE,
                "inner_radius": R_EYE, "outer_radius": R_OUTER,
                "blade_tip_radius": R_TIP, "rotor_radius": R_INTERFACE,
                "blade_outlet_angle_deg": BETA2, "backward_curved": True,
            },
        })
        check("_error" not in mesh, f"generate_mesh: {mesh.get('_error')}")
        zones = {z["name"]: z["cells"] for z in mesh["cell_zones"]}
        print(f"  cells={mesh['cells']} zones={zones}")
        sweep = client.call_tool(
            "run_parameter_sweep",
            {"parameter": "inlet_radial_velocity",
             "values": U_R_SWEEP,
             "mesh_id": mesh["mesh_id"],
             "case": impeller_case("impeller-sst", MU, True),
             "timeout_seconds_per_case": 1800,
             "name_prefix": "phase9"},
            meta={"progressToken": "phase9-sweep"},
            timeout=7200.0,
        )
        check("_error" not in sweep, f"sweep: {sweep.get('_error')}")
        client.drain_notifications(0.5)
        points = sweep["points"]
        check(sweep["completed"] == len(U_R_SWEEP),
              f"all sweep points completed ({sweep['completed']}/"
              f"{len(U_R_SWEEP)}, failed={sweep['failed']})")
        by_q = sorted(points, key=lambda p: p["flow_rate_q"])
        for p in by_q:
            print(f"  u_r={p['parameter_value']:.2f} Q={p['flow_rate_q']:.4f} "
                  f"dP={p['delta_p_total']:.4f} P={p['shaft_power']:.4f} "
                  f"eta={p['efficiency']:.4f} iter={p['iterations']} "
                  f"res={p['final_residual']:.2e} "
                  f"mass={p['mass_relative_imbalance']:.2e} "
                  f"backflow={p['outlet_backflow_fraction']:.3f} "
                  f"y+mean={p.get('yplus_mean')} "
                  f"nut_max={p.get('nut_ratio_max')}")
            check(0.0 < p["efficiency"] < 1.0,
                  f"u_r={p['parameter_value']} eta in (0,1)")
            check(p["mass_relative_imbalance"] < 1e-4,
                  f"u_r={p['parameter_value']} mass imbalance "
                  f"{p['mass_relative_imbalance']:.2e} < 1e-4")
        dps = [p["delta_p_total"] for p in by_q]
        check(all(b < a * 1.02 for a, b in zip(dps, dps[1:]))
              and dps[-1] < dps[0],
              f"delta_p_total(Q) decreasing: {[round(d, 3) for d in dps]}")
        etas = [p["efficiency"] for p in by_q]
        bep = sweep["bep"]
        bep_index = max(range(len(etas)), key=lambda i: etas[i])
        check(0 < bep_index < len(etas) - 1,
              f"eta(Q) peak interior (BEP index {bep_index}): "
              f"{[round(e, 3) for e in etas]}")
        print(f"  BEP Q={bep['flow_rate_q']:.4f} eta={bep['efficiency']:.4f} "
              f"dP={bep['delta_p_total']:.4f}")

        compared = client.call_tool(
            "compare_cases", {"case_ids": sweep["case_ids"]})
        check("_error" not in compared, "compare_cases sweep ok")
        for row in compared["cases"]:
            check(row["turbulence_model"] == "k_omega_sst"
                  and row["yplus_mean"] is not None,
                  f"compare {row['case_id']} carries y+/SST metrics")

        figure = ROOT / "figures" / "phase9_impeller_performance_curve.png"
        rendered = client.call_tool("render_case_result", {
            "case_ids": sweep["case_ids"], "kind": "performance_curve",
            "output_path": str(figure)}, timeout=300)
        check("_error" not in rendered,
              f"render performance_curve: {rendered.get('_error')}")
        w, h = png_dimensions(figure)
        check(w > 0 and h > 0, f"performance curve PNG {w}x{h}")
        bep_id = bep["case_id"]
        for kind in ("nut", "yplus"):
            figure = ROOT / "figures" / f"phase9_impeller_{kind}.png"
            rendered = client.call_tool("render_case_result", {
                "case_id": bep_id, "kind": kind,
                "output_path": str(figure)}, timeout=300)
            check("_error" not in rendered,
                  f"render impeller {kind}: {rendered.get('_error')}")
            w, h = png_dimensions(figure)
            check(w > 0 and h > 0, f"impeller {kind} PNG {w}x{h}")
        exported = client.call_tool("export_case_result", {
            "case_id": bep_id, "format": "vtu",
            "output_path": str(WORK / "impeller_bep.vtu")})
        check("_error" not in exported, "export impeller VTU ok")
        centres, fields = parse_vtu(WORK / "impeller_bep.vtu")
        for field in ("k", "omega", "nut"):
            check(field in fields, f"impeller VTU contains {field}")
        torque = client.call_tool("query_wall_torque", {
            "case_id": bep_id, "patch": "blades"})
        check("_error" not in torque, "query_wall_torque blades ok")
        report["impeller"] = {
            "geometry": {"blades": 6, "blade_outlet_angle_deg": BETA2,
                         "inner_radius": R_EYE, "blade_tip_radius": R_TIP,
                         "rotor_radius": R_INTERFACE,
                         "outer_radius": R_OUTER,
                         "surface_size": SURFACE_SIZE},
            "operating": {"rho": RHO, "mu": MU, "omega": OMEGA,
                          "re_omega": RE_OMEGA,
                          "re_omega_definition":
                              "rho*omega*R_tip^2/mu",
                          "turbulence_intensity": 0.05,
                          "turbulent_viscosity_ratio": 10.0,
                          "inlet_radial_velocity_sweep": U_R_SWEEP,
                          "max_iterations": IMPELLER_MAX_ITER,
                          "residual_tolerance": 1e-6},
            "mesh": {"cells": mesh["cells"], "zones": zones,
                     "max_non_orthogonality_deg":
                         mesh["max_non_orthogonality_deg"]},
            "sweep": sweep,
            "compare_rows": compared["cases"],
            "figures": ["figures/phase9_impeller_performance_curve.png",
                        "figures/phase9_impeller_nut.png",
                        "figures/phase9_impeller_yplus.png"],
        }

        # ---- D: laminar regression spot check ----------------------
        print("[regression] laminar Phase 8 design point")
        mesh8 = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": {
                "blades": 6, "surface_size": 0.035,
                "inner_radius": R_EYE, "outer_radius": R_OUTER,
                "blade_tip_radius": R_TIP, "rotor_radius": R_INTERFACE,
                "blade_outlet_angle_deg": BETA2, "backward_curved": True,
            },
        })
        check("_error" not in mesh8, "generate Phase 8 mesh ok")
        laminar_case = impeller_case("impeller-laminar-regression",
                                     0.01, False)
        laminar_case["max_iterations"] = 6000
        created = client.call_tool("create_or_update_case", {
            "mesh_id": mesh8["mesh_id"], "case": laminar_case})
        lam_id = created["case_id"]
        client.call_tool("start_simulation", {
            "case_id": lam_id, "timeout_seconds": 900})
        status, _, _ = poll_case(client, lam_id,
                                 {"completed", "failed", "cancelled"},
                                 timeout=900)
        check(status["state"] == "completed", "laminar regression completed")
        row = client.call_tool("compare_cases",
                               {"case_ids": [lam_id]})["cases"][0]
        print(f"  laminar eta={row['efficiency']:.4f} "
              f"dP={row['delta_p_total']:.4f} "
              f"res={row['final_residual']:.2e} "
              f"backflow={row['outlet_backflow_fraction']}")
        check(row["turbulence_model"] == "laminar"
              and row["yplus_mean"] is None,
              "laminar row has null turbulence metrics")
        check(abs(row["efficiency"] - 0.568) < 0.02,
              f"laminar eta {row['efficiency']:.4f} reproduces "
              f"Phase 8 design eta 0.568")
        check(row["final_residual"] < 1e-6,
              "laminar regression residual < 1e-6")
        report["laminar_regression"] = row
        report["stdout_lines"] = client.stdout_lines
    finally:
        client.close()
    out = ROOT / "validation" / "phase9.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"[done] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
