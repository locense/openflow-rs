#!/usr/bin/env python3
"""Phase 10 acceptance: SST audit fixes, turbulent backward step,
boundary-layer impeller mesh, URANS time averaging, BVH wall
distance (v1.0.0 candidate).

Real stdio JSON-RPC E2E against the release `cfd-mcp` binary
(every stdout line asserted to be a legal JSON-RPC frame by the
Phase 3 client harness):

A. Flat plate Re_L = 2e6 (Phase 9 setup, unchanged): Cf(x) vs
   White/Schoenherr, gate mean/max |error| <= 5%; u+(y+) log-region
   (y+ in [50, 200]) fit slope gate 2.44 +/- 0.15, intercept
   reported against 5.0.
B. Turbulent backward-facing step, Driver & Seegmiller (1985)
   configuration: expansion ratio 9/8, Re_H = U*H/nu = 36000,
   upstream development length 60H, downstream 45H, structured
   quad mesh with y+ ~ 1 first cells on the step-side walls.
   Reattachment xr/H from the lower-wall Cf sign change, compared
   with the experimental xr/H = 6.26 +/- 0.10 (NASA Turbulence
   Modeling Resource summary of Driver & Seegmiller 1985).
C. High-Re impeller Re_omega = 2e4 on a boundary-layer-refined
   mesh (boundary_layer_first_height/ratio/layers): steady sweep
   (warm-start continuation) then URANS (transient PIMPLE + SST +
   MRF, frozen rotor) per point warm-started from its steady
   solution, dt = 0.01; low-flow points (u_r <= 0.4, separated
   diffuser) end_time = 8, time_average_start = 4, others
   end_time = 3, time_average_start = 1.5 (a 1.5-long window at
   u_r = 0.25 was measured statistically unconverged: half-window
   eta difference 0.038 and a spurious delta_p droop).
   Gates: time-averaged delta_p_total(Q) strictly decreasing,
   eta(Q) single interior peak, mass imbalance < 1e-4, no
   mu_t/mu spike (max < 1000), snapshot VTU contains k/omega/nut,
   first/second half-window eta difference reported.
D. Wall-distance BVH benchmark (exact vs brute force).
E. Laminar regression spot check (Phase 8 design point eta).

Every gate is recorded in validation/phase10.json with pass/fail;
the script exits nonzero if any gate fails (figures and JSON are
written either way, so a failed gate still leaves its evidence).

Usage:
    .venv/bin/python scripts/validate_phase10.py [--no-build]
"""

import argparse
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


phase3 = load_module("validate_phase3", ROOT / "scripts" / "validate_phase3.py")
phase9 = load_module("validate_phase9", ROOT / "scripts" / "validate_phase9.py")
McpClient = phase3.McpClient
check = phase3.check
poll_case = phase3.poll_case
png_dimensions = phase3.png_dimensions
parse_vtu = phase9.parse_vtu
u_tau_from = phase9.u_tau_from

WORK = ROOT / "cases" / "phase10-validation"
KAPPA = 0.41
GATES = {}


def gate(name, passed, detail):
    GATES[name] = {"pass": bool(passed), "detail": detail}
    print(f"  gate {name}: {'PASS' if passed else 'FAIL'} ({detail})")
    return passed


def cargo_path():
    return shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")


def local_libs_env():
    libs = (Path.home() / "workspace" / ".local-libs" / "extracted"
            / "usr" / "lib" / "x86_64-linux-gnu")
    if (libs / "libGLU.so.1").exists():
        return {"LD_LIBRARY_PATH": str(libs)}
    return {}


# --- A: flat plate (Phase 9 setup verbatim) ------------------------------
FLATPLATE_GEO = phase9.FLATPLATE_GEO

# --- B: Driver & Seegmiller backward step --------------------------------
BS_H = 1.0
BS_U = 1.0
BS_NU = 1.0 / 36000.0
BS_RE_H = BS_U * BS_H / BS_NU
BS_XR_EXP = 6.26
BS_XR_EXP_UNC = 0.10
BACKSTEP_GEO = """
// Driver & Seegmiller (1985) backward step: H=1, upstream height
// 8H, downstream 9H (expansion ratio 9/8), step at x=0, upstream
// development -60H, downstream 45H. Structured quad blocks with
// y+ ~ 1 first cells on lower / step-lip / top walls.
xs[] = {-60, -10, 0, 15, 45};
ys[] = {0, 1, 2, 8, 9};
For i In {0:4}
  For j In {0:4}
    If (i > 1 || j > 0)
      Point(10*i+j+1) = {xs[i], ys[j], 0};
    EndIf
  EndFor
EndFor
For i In {0:3}
  For j In {0:4}
    If (i > 1 || j > 0)
      Line(100+10*i+j) = {10*i+j+1, 10*(i+1)+j+1};
    EndIf
  EndFor
EndFor
For i In {0:4}
  For j In {0:3}
    If (i > 1 || j > 0)
      Line(200+10*i+j) = {10*i+j+1, 10*i+j+2};
    EndIf
  EndFor
EndFor
For i In {0:3}
  For j In {0:3}
    If (i > 1 || j > 0)
      Curve Loop(300+10*i+j) = {100+10*i+j, 200+10*(i+1)+j,
                                -(100+10*i+j+1), -(200+10*i+j)};
      Plane Surface(300+10*i+j) = {300+10*i+j};
    EndIf
  EndFor
EndFor
nx[] = {40, 40, 120, 50};
prog[] = {0.97, 0.98, 1.01, 1.03};
For i In {0:3}
  For j In {0:4}
    If (i > 1 || j > 0)
      Transfinite Curve {100+10*i+j} = nx[i]+1 Using Progression prog[i];
    EndIf
  EndFor
EndFor
ny[] = {40, 40, 24, 40};
yprog[] = {1.12, 1.12, 1.0, 0.893};
For i In {0:4}
  For j In {0:3}
    If (i > 1 || j > 0)
      Transfinite Curve {200+10*i+j} = ny[j]+1 Using Progression yprog[j];
    EndIf
  EndFor
EndFor
For i In {0:3}
  For j In {0:3}
    If (i > 1 || j > 0)
      Transfinite Surface {300+10*i+j};
      Recombine Surface {300+10*i+j};
    EndIf
  EndFor
EndFor
Physical Curve("inlet") = {201, 202, 203};
Physical Curve("outlet") = {240, 241, 242, 243};
Physical Curve("bottom") = {120, 130};
Physical Curve("top") = {104, 114, 124, 134};
Physical Curve("step") = {220};
Physical Curve("upstream_bottom") = {101, 111};
Physical Surface("fluid") = {301, 302, 303, 311, 312, 313,
                              320, 321, 322, 323, 330, 331, 332, 333};
"""

# --- C: impeller ----------------------------------------------------------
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
BL_FIRST = 0.0016
BL_RATIO = 1.2
BL_LAYERS = 12
U_R_SWEEP = [0.25, 0.40, 0.55, 0.70, 0.90, 1.10, 1.30]
URANS_DT = 0.01
URANS_END = 3.0
URANS_AVG_START = 1.5
URANS_OUTER = 40
# Phase 9 steady table (v0.9.0, validation/phase9.json) for the
# point-by-point comparison: u_r -> (Q, delta_p, eta, nut_ratio_max)
PHASE9_STEADY = {
    0.25: (0.503, 1.667, 0.623, 897),
    0.40: (0.804, 1.560, 0.744, 6750),
    0.55: (1.106, 1.218, 0.737, 1510),
    0.70: (1.408, 0.911, 0.818, 4088),
    0.90: (1.810, 0.907, 0.849, 14810),
    1.10: (2.212, 0.821, 0.831, 103983),
}


def impeller_case(name, mu, turbulence, transient=False):
    case = {
        "name": name,
        "dynamic_viscosity": mu,
        "density": RHO,
        "inlet_velocity": [0.0, 0.0],
        "initial_velocity": [0.0, 0.0],
        "reference_velocity": OMEGA * R_TIP,
        "reference_length": 2 * R_TIP,
        "max_iterations": URANS_OUTER if transient else 2000,
        "residual_tolerance": 1e-6,
        "mrf": {"zone_name": "rotor", "omega": OMEGA, "centre": [0.0, 0.0],
                "rotating_wall_patches": ["blades"]},
        "boundaries": [
            {"name": "inlet", "kind": "inlet",
             "velocity": [U_R_SWEEP[0], 0.0],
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
    if transient:
        case.update({
            "solver": "transient",
            "time_step": URANS_DT,
            "end_time": URANS_END,
            "time_average_start": URANS_AVG_START,
            "snapshot_interval": 0.5,
        })
    return case


def flatplate_figures(stations, profile, profile_stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compared = [s for s in stations if s["x"] >= 0.1]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot([s["x"] for s in compared], [s["cf"] for s in compared],
            label="openflow-rs SST Cf(x) (Phase 10)")
    ax.plot([s["x"] for s in compared],
            [s["cf_white"] for s in compared], "--",
            label="White/Schoenherr [2log10(Re_x)-0.65]^-2.3")
    ax.axvspan(0.5, 1.95, alpha=0.08, label="comparison stations")
    ax.set_xlabel("x (Re_x = 1e6 x, Re_L = 2e6)")
    ax.set_ylabel("local skin-friction coefficient Cf")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("Flat-plate SST Cf(x), y+ ~ 0.85 first cell (Phase 10)")
    fig.tight_layout()
    cf_fig = ROOT / "figures" / "phase10_flatplate_cf.png"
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
    ax.set_title("Flat-plate SST mean-velocity profile (Phase 10)")
    fig.tight_layout()
    uplus_fig = ROOT / "figures" / "phase10_flatplate_uplus.png"
    fig.savefig(uplus_fig)
    plt.close(fig)
    return cf_fig, uplus_fig


def backstep_analysis(vtu_path):
    """Lower-wall Cf(x/H), reattachment, first-cell y+, inlet BL."""
    centres, fields = parse_vtu(vtu_path)
    u = fields["u"]
    cols = {}
    for i, (x, y) in enumerate(centres):
        if x > 0:
            key = round(x, 6)
            if key not in cols or y < cols[key][1]:
                cols[key] = (x, y, u[i])
    pts = []
    for x, y, uu in sorted(cols.values()):
        u_tau = u_tau_from(abs(uu), y, BS_NU)
        pts.append({"x_over_h": x / BS_H,
                    "cf": math.copysign(2.0 * (u_tau / BS_U) ** 2, uu),
                    "y_plus_first_cell": u_tau * y / BS_NU})
    xr = None
    for a, b in zip(pts, pts[1:]):
        if a["cf"] < 0.0 <= b["cf"] and a["x_over_h"] > 1.0:
            xr = a["x_over_h"] + (b["x_over_h"] - a["x_over_h"]) * (
                -a["cf"] / (b["cf"] - a["cf"]))
            break
    yplus = [p["y_plus_first_cell"] for p in pts if p["x_over_h"] <= 20.0]
    # Inlet boundary layer just upstream of the step (x ~ -1):
    # delta_99 and momentum thickness from the column profile.
    xs = sorted(set(round(x, 4) for x, y in centres if abs(x + 1.0) < 1.0))
    x0 = min(xs, key=lambda v: abs(v + 1.0))
    col = sorted((y, u[i]) for i, (x, y) in enumerate(centres)
                 if abs(x - x0) < 2e-3 and y > 1.0)
    u_max = max(v for _, v in col)
    delta99 = next((y - 1.0 for y, v in col if v >= 0.99 * u_max), None)
    theta = 0.0
    for (y1, v1), (y2, v2) in zip(col, col[1:]):
        if y2 - 1.0 > (delta99 or 9.0):
            break
        theta += 0.5 * ((v1 / u_max) * (1 - v1 / u_max)
                        + (v2 / u_max) * (1 - v2 / u_max)) * (y2 - y1)
    inlet_bl = {"x": x0, "u_max": u_max, "delta99_over_h": delta99,
                "theta_over_h": theta,
                "re_theta": u_max * theta / BS_NU}
    return pts, xr, {
        "y_plus_first_cell_min": min(yplus),
        "y_plus_first_cell_mean": sum(yplus) / len(yplus),
        "y_plus_first_cell_max": max(yplus),
    }, inlet_bl


def backstep_figure(pts, xr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = [p for p in pts if p["x_over_h"] <= 20.0]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot([p["x_over_h"] for p in sel], [p["cf"] for p in sel],
            label="openflow-rs SST lower-wall Cf")
    ax.axhline(0.0, color="k", lw=0.8)
    if xr is not None:
        ax.axvline(xr, color="r", ls="--",
                   label=f"reattachment xr/H = {xr:.2f}")
    ax.axvspan(BS_XR_EXP - BS_XR_EXP_UNC, BS_XR_EXP + BS_XR_EXP_UNC,
               alpha=0.15, label="Driver & Seegmiller xr/H = 6.26 +/- 0.10")
    ax.set_xlabel("x/H downstream of step")
    ax.set_ylabel("lower-wall skin-friction coefficient Cf")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("Turbulent backward step SST (Re_H = 36000, ER = 9/8)")
    fig.tight_layout()
    fig_path = ROOT / "figures" / "phase10_backstep_cf.png"
    fig.savefig(fig_path)
    plt.close(fig)
    return fig_path


def run_case(client, mesh_id, case, timeout=1800, warm_start_from=None):
    created = client.call_tool("create_or_update_case",
                               {"mesh_id": mesh_id, "case": case})
    check("_error" not in created, f"create case: {created.get('_error')}")
    case_id = created["case_id"]
    params = {"case_id": case_id, "timeout_seconds": timeout}
    if warm_start_from is not None:
        params["warm_start_from"] = warm_start_from
    started = time.time()
    client.call_tool("start_simulation", params)
    status, _, _ = poll_case(client, case_id,
                             {"completed", "failed", "cancelled"},
                             timeout=timeout)
    check(status["state"] == "completed",
          f"{case['name']} completed ({status['state']}, "
          f"{time.time() - started:.0f}s)")
    row = client.call_tool("compare_cases", {"case_ids": [case_id]})["cases"][0]
    return case_id, row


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
    client = McpClient(args.binary, env, "phase10")
    report = {"phase": 10}
    try:
        init = client.initialize()
        report["server"] = init.get("serverInfo")
        tools = client.request("tools/list", {})["result"]["tools"]
        names = [tool["name"] for tool in tools]
        check(len(names) == 15, f"tools/list has 15 tools: {names}")
        print(f"  server version {report['server']['version']}")

        # ---- A: flat plate ------------------------------------------
        print("[flatplate] Re_L=2e6 SST (Phase 9 setup)")
        mesh = client.call_tool("generate_mesh", {
            "template": "custom_geo",
            "parameters": {"geo_script": FLATPLATE_GEO},
        })
        check("_error" not in mesh, f"generate_mesh: {mesh.get('_error')}")
        fp_case = {
            "name": "flatplate-sst", "density": 1.0,
            "dynamic_viscosity": 1.0e-6, "inlet_velocity": [1.0, 0.0],
            "initial_velocity": [1.0, 0.0], "reference_velocity": 1.0,
            "reference_length": 2.0, "max_iterations": 1200,
            "residual_tolerance": 1e-6,
            "turbulence_model": "k_omega_sst",
            "turbulence_intensity": 0.001,
            "turbulent_viscosity_ratio": 10.0,
            "boundaries": [
                {"name": "inlet", "kind": "inlet", "velocity": [1.0, 0.0]},
                {"name": "outlet", "kind": "pressure_outlet",
                 "pressure": 0.0},
                {"name": "plate", "kind": "wall"},
                {"name": "top", "kind": "symmetry"},
            ],
        }
        fp_id, row = run_case(client, mesh["mesh_id"], fp_case, timeout=900)
        print(f"  residual={row['final_residual']:.3e} "
              f"k_res={row['k_residual']:.3e} "
              f"y+ {row['yplus_min']:.3f}/{row['yplus_mean']:.3f}/"
              f"{row['yplus_max']:.3f} nut_max={row['nut_ratio_max']:.1f}")
        exported = client.call_tool("export_case_result", {
            "case_id": fp_id, "format": "vtu",
            "output_path": str(WORK / "flatplate.vtu")})
        check("_error" not in exported, "export flatplate VTU ok")
        stations, cf_stats, profile, profile_stats = \
            phase9.flatplate_analysis(WORK / "flatplate.vtu")
        print(f"  Cf mean err {cf_stats['mean_error_percent']:+.2f}% "
              f"max |err| {cf_stats['max_abs_error_percent']:.2f}% "
              f"n={cf_stats['stations']}")
        print(f"  u+ log fit slope={profile_stats['log_fit_slope']:.3f} "
              f"(theory {1.0 / KAPPA:.3f}) "
              f"intercept={profile_stats['log_fit_intercept']:.3f} "
              f"(theory 5.0)")
        gate("flatplate_cf_mean_le_5pct",
             abs(cf_stats["mean_error_percent"]) <= 5.0,
             f"mean {cf_stats['mean_error_percent']:+.2f}%")
        gate("flatplate_cf_max_le_5pct",
             cf_stats["max_abs_error_percent"] <= 5.0,
             f"max {cf_stats['max_abs_error_percent']:.2f}%")
        gate("flatplate_log_slope_2.44_pm_0.15",
             abs(profile_stats["log_fit_slope"] - 1.0 / KAPPA) <= 0.15,
             f"slope {profile_stats['log_fit_slope']:.3f} vs "
             f"{1.0 / KAPPA:.3f}, intercept "
             f"{profile_stats['log_fit_intercept']:.3f} vs 5.0")
        cf_fig, uplus_fig = flatplate_figures(stations, profile,
                                              profile_stats)
        report["flatplate"] = {
            "setup": "Phase 9 verbatim: x in [0,2], H=0.25, top symmetry, "
                     "U=1, rho=1, mu=1e-6, Re_L=2e6, 160x68 quad, "
                     "growth 1.10, inlet I=0.001, mu_t/mu=10, 1200 iter",
            "mesh_cells": mesh["cells"], "compare_row": row,
            "cf_comparison": cf_stats, "uplus_profile": profile_stats,
            "figures": [str(cf_fig.relative_to(ROOT)),
                        str(uplus_fig.relative_to(ROOT))],
        }

        # ---- B: turbulent backward step ------------------------------
        print("[backstep] Driver & Seegmiller Re_H=36000 ER=9/8")
        mesh = client.call_tool("generate_mesh", {
            "template": "custom_geo",
            "parameters": {"geo_script": BACKSTEP_GEO},
        })
        check("_error" not in mesh, f"generate_mesh: {mesh.get('_error')}")
        print(f"  cells={mesh['cells']} types={mesh['cell_types']}")
        bs_case = {
            "name": "backstep-sst", "density": 1.0,
            "dynamic_viscosity": BS_NU, "inlet_velocity": [BS_U, 0.0],
            "initial_velocity": [BS_U, 0.0], "reference_velocity": BS_U,
            "reference_length": BS_H, "max_iterations": 2500,
            "residual_tolerance": 1e-6, "pseudo_transient_cfl": 2.0,
            "turbulence_model": "k_omega_sst",
            "turbulence_intensity": 0.01,
            "turbulent_viscosity_ratio": 10.0,
            "boundaries": [
                {"name": "inlet", "kind": "inlet",
                 "velocity": [BS_U, 0.0]},
                {"name": "outlet", "kind": "pressure_outlet",
                 "pressure": 0.0},
                {"name": "bottom", "kind": "wall"},
                {"name": "top", "kind": "wall"},
                {"name": "step", "kind": "wall"},
                {"name": "upstream_bottom", "kind": "wall"},
            ],
        }
        bs_id, row = run_case(client, mesh["mesh_id"], bs_case, timeout=1800)
        print(f"  residual={row['final_residual']:.3e} "
              f"y+ {row['yplus_min']:.3f}/{row['yplus_mean']:.3f}/"
              f"{row['yplus_max']:.3f} nut_max={row['nut_ratio_max']:.0f} "
              f"backflow={row['outlet_backflow_fraction']}")
        exported = client.call_tool("export_case_result", {
            "case_id": bs_id, "format": "vtu",
            "output_path": str(WORK / "backstep.vtu")})
        check("_error" not in exported, "export backstep VTU ok")
        pts, xr, yplus_stats, inlet_bl = backstep_analysis(
            WORK / "backstep.vtu")
        print(f"  xr/H={xr} (exp {BS_XR_EXP} +/- {BS_XR_EXP_UNC}) "
              f"inlet BL delta99/H={inlet_bl['delta99_over_h']} "
              f"Re_theta={inlet_bl['re_theta']:.0f} "
              f"bottom y+ mean={yplus_stats['y_plus_first_cell_mean']:.2f}")
        gate("backstep_reattachment_found", xr is not None,
             f"xr/H={xr}")
        if xr is not None:
            gate("backstep_xr_within_15pct_exp",
                 abs(xr / BS_XR_EXP - 1.0) <= 0.15,
                 f"xr/H={xr:.3f} vs exp {BS_XR_EXP} "
                 f"({100.0 * (xr / BS_XR_EXP - 1.0):+.1f}%)")
        bs_fig = backstep_figure(pts, xr)
        report["backstep"] = {
            "configuration": "Driver & Seegmiller 1985: H=1, upstream "
                             "height 8H, downstream 9H, ER=9/8, "
                             "Re_H=U*H/nu=36000, U=1, nu=1/36000, "
                             "upstream development 60H (uniform inlet, "
                             "I=0.01, mu_t/mu=10), downstream 45H, "
                             "structured quad blocks, y+~1 first cells "
                             "on bottom/step-lip/top walls",
            "experiment": {"xr_over_h": BS_XR_EXP,
                           "uncertainty": BS_XR_EXP_UNC,
                           "source": "Driver & Seegmiller, AIAA J. "
                                     "23(2), 1985, via NASA Turbulence "
                                     "Modeling Resource summary"},
            "mesh_cells": mesh["cells"], "compare_row": row,
            "xr_over_h": xr,
            "xr_deviation_percent": (100.0 * (xr / BS_XR_EXP - 1.0)
                                     if xr else None),
            "bottom_yplus": yplus_stats, "inlet_boundary_layer": inlet_bl,
            "cf_curve": [p for p in pts if p["x_over_h"] <= 20.0],
            "figure": str(bs_fig.relative_to(ROOT)),
        }


        # ---- C: impeller BL mesh, steady sweep, URANS -----------------
        print("[impeller] boundary-layer mesh + steady sweep + URANS "
              f"Re_omega={RE_OMEGA:.0e}")
        mesh = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": {
                "blades": 6, "surface_size": SURFACE_SIZE,
                "inner_radius": R_EYE, "outer_radius": R_OUTER,
                "blade_tip_radius": R_TIP, "rotor_radius": R_INTERFACE,
                "blade_outlet_angle_deg": BETA2, "backward_curved": True,
                "boundary_layer_first_height": BL_FIRST,
                "boundary_layer_ratio": BL_RATIO,
                "boundary_layer_layers": BL_LAYERS,
            },
        })
        check("_error" not in mesh, f"generate_mesh: {mesh.get('_error')}")
        print(f"  cells={mesh['cells']} types={mesh['cell_types']} "
              f"max_nonorth={mesh['max_non_orthogonality_deg']:.1f} deg")
        sweep = client.call_tool(
            "run_parameter_sweep",
            {"parameter": "inlet_radial_velocity",
             "values": U_R_SWEEP,
             "mesh_id": mesh["mesh_id"],
             "case": impeller_case("impeller-sst-steady", MU, True),
             "timeout_seconds_per_case": 1800,
             "name_prefix": "phase10-steady"},
            meta={"progressToken": "phase10-steady-sweep"},
            timeout=7200.0,
        )
        check("_error" not in sweep, f"sweep: {sweep.get('_error')}")
        client.drain_notifications(0.5)
        steady_points = sweep["points"]
        check(sweep["completed"] == len(U_R_SWEEP),
              f"steady sweep completed {sweep['completed']}/"
              f"{len(U_R_SWEEP)}")
        for p in sorted(steady_points, key=lambda r: r["flow_rate_q"]):
            print(f"  steady u_r={p['parameter_value']:.2f} "
                  f"Q={p['flow_rate_q']:.4f} dP={p['delta_p_total']:.4f} "
                  f"eta={p['efficiency']:.4f} res={p['final_residual']:.2e} "
                  f"backflow={p['outlet_backflow_fraction']:.3f} "
                  f"y+mean={p['yplus_mean']:.2f} "
                  f"nut_max={p['nut_ratio_max']:.0f}")
        gate("steady_nut_no_spike",
             all(p["nut_ratio_max"] < 1000.0 for p in steady_points),
             "max mu_t/mu over sweep = "
             f"{max(p['nut_ratio_max'] for p in steady_points):.0f}")
        gate("blade_yplus_mean_le_2.2",
             all(p["yplus_mean"] <= 2.2 for p in steady_points),
             "y+ mean range "
             f"{min(p['yplus_mean'] for p in steady_points):.2f}.."
             f"{max(p['yplus_mean'] for p in steady_points):.2f}, "
             f"max {max(p['yplus_max'] for p in steady_points):.2f}")

        steady_by_ur = {p["parameter_value"]: p for p in steady_points}
        urans_rows = []
        urans_ids = []
        for u_r in U_R_SWEEP:
            case = impeller_case(f"impeller-urans-{u_r}", MU, True,
                                 transient=True)
            case["boundaries"][0]["velocity"] = [u_r, 0.0]
            if u_r <= 0.40:
                case["end_time"] = 8.0
                case["time_average_start"] = 4.0
            case_id, row = run_case(
                client, mesh["mesh_id"], case, timeout=1800,
                warm_start_from=steady_by_ur[u_r]["case_id"])
            urans_ids.append(case_id)
            row["parameter_value"] = u_r
            summary = json.loads(
                (WORK / "cases" / case_id / "summary.json").read_text())
            transient = summary.get("transient", {})
            row["urans_steps"] = transient.get("steps")
            row["urans_converged_steps"] = transient.get("converged_steps")
            row["urans_total_outer_iterations"] = transient.get(
                "total_outer_iterations")
            row["urans_cfl_max"] = transient.get("cfl_max")
            row["urans_dt"] = transient.get("time_step")
            urans_rows.append(row)
            half = (row["time_average_first_half"]["efficiency"],
                    row["time_average_second_half"]["efficiency"])
            print(f"  URANS u_r={u_r:.2f} Q={row['flow_rate_q']:.4f} "
                  f"dP={row['delta_p_total']:.4f} "
                  f"Tz={row['torque_z']:.4f} P={row['shaft_power']:.4f} "
                  f"eta={row['efficiency']:.4f} "
                  f"(halves {half[0]:.4f}/{half[1]:.4f}) "
                  f"res={row['final_residual']:.2e} "
                  f"mass={row['mass_relative_imbalance']:.2e} "
                  f"backflow_mean={row['time_average_backflow_fraction']:.3f} "
                  f"nut_max={row['nut_ratio_max']:.0f} "
                  f"samples={row['time_average_samples']}")
        by_q = sorted(urans_rows, key=lambda r: r["flow_rate_q"])
        dps = [r["delta_p_total"] for r in by_q]
        etas = [r["efficiency"] for r in by_q]
        gate("urans_dp_strictly_decreasing",
             all(b < a for a, b in zip(dps, dps[1:])),
             f"dP(Q)={[round(d, 4) for d in dps]}")
        bep_index = max(range(len(etas)), key=lambda i: etas[i])
        gate("urans_eta_single_interior_peak",
             0 < bep_index < len(etas) - 1
             and all(etas[i] < etas[i + 1] for i in range(bep_index))
             and all(etas[i] > etas[i + 1]
                     for i in range(bep_index, len(etas) - 1)),
             f"eta(Q)={[round(e, 4) for e in etas]} BEP index {bep_index}")
        gate("urans_mass_conservation",
             all(r["mass_relative_imbalance"] < 1e-4 for r in urans_rows),
             "max mass imbalance "
             f"{max(r['mass_relative_imbalance'] for r in urans_rows):.2e}")
        gate("urans_nut_no_spike",
             all(r["nut_ratio_max"] < 1000.0 for r in urans_rows),
             "max mu_t/mu = "
             f"{max(r['nut_ratio_max'] for r in urans_rows):.0f}")
        half_diffs = [
            abs(r["time_average_first_half"]["efficiency"]
                - r["time_average_second_half"]["efficiency"])
            for r in urans_rows]
        gate("urans_half_window_eta_diff_le_0.02",
             max(half_diffs) <= 0.02,
             f"max |eta_half1-eta_half2| = {max(half_diffs):.4f}")
        # Snapshot VTU carries k/omega/nut (BEP case work dir).
        bep_id = by_q[bep_index]["case_id"]
        snap_dir = (WORK / "cases" / bep_id / "snapshots")
        snaps = sorted(snap_dir.glob("step_*.vtu"))
        check(len(snaps) >= 2, f"URANS snapshots present: {len(snaps)}")
        _, fields = parse_vtu(snaps[-1])
        for field in ("k", "omega", "nut"):
            check(field in fields, f"snapshot VTU contains {field}")
        gate("urans_snapshot_turbulence_fields", True,
             f"{snaps[-1].name} fields {sorted(fields)}")
        figure = ROOT / "figures" / "phase10_urans_performance_curve.png"
        rendered = client.call_tool("render_case_result", {
            "case_ids": urans_ids, "kind": "performance_curve",
            "output_path": str(figure)}, timeout=300)
        check("_error" not in rendered,
              f"render performance_curve: {rendered.get('_error')}")
        w, h = png_dimensions(figure)
        check(w > 0 and h > 0, f"URANS performance curve PNG {w}x{h}")
        for kind in ("nut", "yplus"):
            fig_path = ROOT / "figures" / f"phase10_impeller_{kind}.png"
            rendered = client.call_tool("render_case_result", {
                "case_id": bep_id, "kind": kind,
                "output_path": str(fig_path)}, timeout=300)
            check("_error" not in rendered,
                  f"render impeller {kind}: {rendered.get('_error')}")
        comparison = []
        for u_r in U_R_SWEEP:
            q9, dp9, eta9, nut9 = PHASE9_STEADY.get(
                u_r, (None, None, None, None))
            steady = steady_by_ur[u_r]
            urans = next(r for r in urans_rows
                         if r["parameter_value"] == u_r)
            comparison.append({
                "u_r": u_r,
                "phase9_steady": {"q": q9, "delta_p_total": dp9,
                                  "efficiency": eta9,
                                  "nut_ratio_max": nut9},
                "phase10_steady": {
                    "q": steady["flow_rate_q"],
                    "delta_p_total": steady["delta_p_total"],
                    "efficiency": steady["efficiency"],
                    "nut_ratio_max": steady["nut_ratio_max"],
                    "final_residual": steady["final_residual"]},
                "phase10_urans_time_averaged": {
                    "q": urans["flow_rate_q"],
                    "delta_p_total": urans["delta_p_total"],
                    "torque_z": urans["torque_z"],
                    "shaft_power": urans["shaft_power"],
                    "efficiency": urans["efficiency"],
                    "nut_ratio_max": urans["nut_ratio_max"],
                    "backflow_fraction_mean":
                        urans["time_average_backflow_fraction"]},
            })
        report["impeller"] = {
            "geometry": {"blades": 6, "blade_outlet_angle_deg": BETA2,
                         "inner_radius": R_EYE, "blade_tip_radius": R_TIP,
                         "rotor_radius": R_INTERFACE,
                         "outer_radius": R_OUTER,
                         "surface_size": SURFACE_SIZE,
                         "boundary_layer_first_height": BL_FIRST,
                         "boundary_layer_ratio": BL_RATIO,
                         "boundary_layer_layers": BL_LAYERS},
            "mesh": {"cells": mesh["cells"],
                     "cell_types": mesh["cell_types"],
                     "max_non_orthogonality_deg":
                         mesh["max_non_orthogonality_deg"],
                     "max_aspect_ratio": mesh["max_aspect_ratio"]},
            "operating": {"rho": RHO, "mu": MU, "omega": OMEGA,
                          "re_omega": RE_OMEGA,
                          "urans": {"dt": URANS_DT, "end_time": URANS_END,
                                    "time_average_start": URANS_AVG_START,
                                    "outer_iterations_per_step": URANS_OUTER,
                                    "residual_tolerance": 1e-6,
                                    "warm_start": "steady solution of "
                                                  "the same point"}},
            "steady_sweep": sweep,
            "urans_rows": urans_rows,
            "comparison_phase9": comparison,
            "figures": ["figures/phase10_urans_performance_curve.png",
                        "figures/phase10_impeller_nut.png",
                        "figures/phase10_impeller_yplus.png"],
        }

        # ---- E: laminar regression ------------------------------------
        print("[regression] laminar Phase 8 design point")
        mesh8 = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": {
                "blades": 6, "surface_size": SURFACE_SIZE,
                "inner_radius": R_EYE, "outer_radius": R_OUTER,
                "blade_tip_radius": R_TIP, "rotor_radius": R_INTERFACE,
                "blade_outlet_angle_deg": BETA2, "backward_curved": True,
            },
        })
        check("_error" not in mesh8, "generate Phase 8 mesh ok")
        laminar_case = impeller_case("impeller-laminar-regression",
                                     0.01, False)
        laminar_case["max_iterations"] = 6000
        _, row = run_case(client, mesh8["mesh_id"], laminar_case,
                          timeout=900)
        print(f"  laminar eta={row['efficiency']:.4f} "
              f"dP={row['delta_p_total']:.4f} "
              f"res={row['final_residual']:.2e} "
              f"backflow={row['outlet_backflow_fraction']}")
        gate("laminar_regression_eta",
             abs(row["efficiency"] - 0.568) < 0.02
             and row["final_residual"] < 1e-6,
             f"eta={row['efficiency']:.4f} vs Phase 8 0.568, "
             f"res={row['final_residual']:.2e}")
        report["laminar_regression"] = row
        report["stdout_lines"] = client.stdout_lines
    finally:
        client.close()

    # ---- D: BVH benchmark ---------------------------------------------
    print("[bvh] wall-distance benchmark")
    bench = subprocess.run(
        [cargo_path(), "run", "--release", "-q", "-p", "cfd-cli",
         "--example", "wall_distance_bench"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in bench.stdout.splitlines()
            if line.startswith("{")]
    for r in rows:
        print(f"  segments={r['segments']} points={r['points']} "
              f"brute={r['brute_seconds']:.3f}s bvh={r['bvh_seconds']:.3f}s "
              f"speedup={r['speedup']:.1f}x max_diff={r['max_abs_diff']:.1e} "
              f"memory={r['memory_bytes']} B")
    gate("bvh_exact_vs_brute",
         all(r["max_abs_diff"] < 1e-12 for r in rows),
         f"max diff {max(r['max_abs_diff'] for r in rows):.1e}")
    report["wall_distance_bvh"] = rows
    report["gates"] = GATES
    out = ROOT / "validation" / "phase10.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    failed = [name for name, g in GATES.items() if not g["pass"]]
    print(f"[done] wrote {out}; gates {len(GATES) - len(failed)}/"
          f"{len(GATES)} passed"
          + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
