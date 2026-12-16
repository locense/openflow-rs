#!/usr/bin/env python3
"""Phase 5 acceptance: MRF rotating zones + 2D centrifugal impeller (v0.7.0).

1. Taylor-Couette R1=1, R2=2, omega=1, mu=0.01 (polar quad mesh):
   single-domain rotating inner wall vs dual-zone MRF (inner zone rotating,
   outer stationary, co-node interface r=1.5). Gates: torque difference
   < 2.5%, both torques close to analytic, interface u_theta excess jump
   small, profile close to analytic u_theta = -r/3 + 4/(3r).
2. 2D centrifugal impeller, 6 blades (main) and 4 blades (trend), meshes
   from the real MCP `generate_mesh(impeller)` template (rotor/stator
   zones), steady absolute-velocity MRF. Operating point: rho=1,
   mu=0.01, omega=2, blade tip R=0.80 so Re_omega = rho*omega*R_tip^2/mu
   = 128; hub-eye radial inlet u_r=+0.25 (flow enters the eye and is
   pumped outward), outer pressure outlet p=0. Gates: converged, mass
   conservation, pressure-side mean blade pressure > suction-side,
   0 < eta = Q*dP_total/P_shaft < 1 with P_shaft = omega*Tz_on_fluid and
   dP_total the mass-weighted total-pressure rise inlet->outlet.
3. Impeller MRF MCP E2E over real stdio JSON-RPC (coarse mesh):
   generate_mesh(impeller) -> inspect_mesh (rotor/stator zones) ->
   create MRF case -> start (progress notifications) -> completed ->
   query_wall_torque (finite, fluid-on-blades torque < 0 for omega > 0)
   -> query_wall_forces -> render velocity PNG -> export VTU.

Writes validation/phase5.json and figures/phase5_*.png.
Usage:
    .venv/bin/python scripts/validate_phase5.py [--no-build]
        [--only couette|impeller|mcp] [--surface-size 0.022]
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

def workspace_version():
    """Current workspace version from Cargo.toml (regression scripts
    must stay runnable after later version bumps)."""
    import re as _re
    text = (ROOT / "Cargo.toml").read_text()
    match = _re.search(r'^version = "([^"]+)"', text, _re.M)
    return match.group(1) if match else ""


spec = importlib.util.spec_from_file_location(
    "validate_phase3", ROOT / "scripts" / "validate_phase3.py"
)
phase3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase3)
McpClient = phase3.McpClient
check = phase3.check
poll_case = phase3.poll_case
png_dimensions = phase3.png_dimensions

WORK = ROOT / "cases" / "phase5-validation"

# Impeller operating point (shared by the 4/6-blade cases and the E2E).
OMEGA = 2.0
MU = 0.01
RHO = 1.0
R_EYE = 0.35
R_TIP = 0.80
R_INTERFACE = 0.85
R_OUTER = 1.0
U_R_INLET = 0.25
RE_OMEGA = RHO * OMEGA * R_TIP**2 / MU


def cargo_path():
    return shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")


def run_json(command):
    proc = subprocess.run(command, cwd=ROOT, check=True,
                          capture_output=True, text=True)
    for line in proc.stderr.splitlines():
        print(f"    {line}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def couette_section(example: Path):
    print("[couette] Taylor-Couette single-domain vs dual-zone MRF")
    WORK.mkdir(parents=True, exist_ok=True)
    data = run_json([str(example), "couette",
                     "--field-out", str(WORK / "couette_field.json")])
    single, dual = data["single_domain"], data["dual_zone_mrf"]
    analytic = data["analytic_torque_inner"]
    for name, run in [("single", single), ("dual MRF", dual)]:
        check(run["converged"], f"{name} converged in {run['iterations']} iters")
        err = abs(run["torque_inner"] - analytic) / abs(analytic)
        check(err < 0.025,
              f"{name} inner torque {run['torque_inner']:.5f} vs analytic "
              f"{analytic:.5f} (err {err:.2%})")
        print(f"  {name}: cells={run['cells']} torque_inner="
              f"{run['torque_inner']:.5f} torque_outer={run['torque_outer']:.5f} "
              f"profile_max_err={run['profile_max_abs_error']:.2e} "
              f"residual={run['residuals']['overall']:.2e}")
    rel = data["torque_relative_difference"]
    check(rel < 0.025, f"dual-vs-single torque difference {rel:.3%} < 2.5%")
    jump = dual["interface"]["max_abs_excess_jump"]
    check(jump < 0.01,
          f"interface u_theta max excess jump {jump:.2e} (no step)")
    check(dual["profile_max_abs_error"] < 0.01,
          f"dual profile max error {dual['profile_max_abs_error']:.2e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for run, label, style in [(single, "single-domain", "o"),
                              (dual, "dual-zone MRF", "s")]:
        r = [row["r"] for row in run["profile"]]
        ut = [row["u_theta"] for row in run["profile"]]
        axes[0].plot(r, ut, style, ms=3, label=label)
    r = np.linspace(1.0, 2.0, 200)
    axes[0].plot(r, -r / 3 + 4 / (3 * r), "-", label="analytic")
    axes[0].axvline(1.5, color="gray", ls="--", lw=1)
    axes[0].text(1.52, 0.85, "MRF interface", rotation=90, fontsize=8)
    axes[0].set_xlabel("r")
    axes[0].set_ylabel(r"$u_\theta$")
    axes[0].set_title("Taylor-Couette $u_\\theta(r)$ (R1=1, R2=2, $\\omega$=1)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    labels = ["single", "dual MRF", "analytic"]
    values = [single["torque_inner"], dual["torque_inner"], analytic]
    axes[1].bar(labels, values)
    axes[1].set_ylabel("inner-wall torque (fluid on wall)")
    axes[1].set_title(f"Torque: dual-vs-single diff {rel:.3%}")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig_path = ROOT / "figures" / "phase5_couette.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    data["figure"] = str(fig_path.relative_to(ROOT))
    return data


def impeller_case_toml(blades: int, mesh_name: str) -> Path:
    path = WORK / f"impeller{blades}.toml"
    path.write_text(f'''name = "impeller{blades}-mrf"
solver = "steady"
mesh_path = "{mesh_name}"
density = {RHO}
dynamic_viscosity = {MU}
inlet_velocity = [0.0, 0.0]
initial_velocity = [0.0, 0.0]
reference_velocity = {OMEGA * R_TIP}
reference_length = {2 * R_TIP}
max_iterations = 4000
residual_tolerance = 1e-6

[mrf]
zone_name = "rotor"
omega = {OMEGA}
centre = [0.0, 0.0]
rotating_wall_patches = ["blades"]

[[boundaries]]
name = "inlet"
kind = "inlet"
velocity = [{U_R_INLET}, 0.0]
[boundaries.profile]
kind = "radial"
centre = [0.0, 0.0]

[[boundaries]]
name = "outlet"
kind = "pressure_outlet"
pressure = 0.0
''')
    return path


def impeller_section(example: Path, client: McpClient, surface_size: float):
    print(f"[impeller] 6/4-blade MRF (Re_omega={RE_OMEGA:.0f}, "
          f"surface_size={surface_size})")
    WORK.mkdir(parents=True, exist_ok=True)
    runs = {}
    for blades in (6, 4):
        mesh_path = WORK / f"impeller{blades}.msh"
        mesh = client.call_tool("generate_mesh", {
            "template": "impeller",
            "output_path": str(mesh_path),
            "parameters": {"blades": blades, "surface_size": surface_size,
                           "inner_radius": R_EYE, "outer_radius": R_OUTER,
                           "blade_tip_radius": R_TIP,
                           "rotor_radius": R_INTERFACE,
                           # Phase 8 default is backward-curved
                           # (beta2=40); Phase 5 regression pins the
                           # radial straight blade explicitly.
                           "blade_outlet_angle_deg": 90.0,
                           "backward_curved": False},
        })
        check("_error" not in mesh,
              f"generate_mesh impeller{blades}: {mesh.get('_error')}")
        zones = {z["name"]: z["cells"] for z in mesh["cell_zones"]}
        check(set(zones) == {"rotor", "stator"} and all(zones.values()),
              f"impeller{blades} zones {zones}")
        case_path = impeller_case_toml(blades, mesh_path.name)
        field_out = WORK / f"impeller{blades}_field.json"
        data = run_json([str(example), "impeller", "--case", str(case_path),
                         "--field-out", str(field_out)])
        data["blades"] = blades
        data["mesh"] = {"cells": mesh["cells"], "zones": zones,
                        "patches": [p["name"] for p in mesh["patches"]],
                        "max_non_orthogonality_deg":
                            mesh["max_non_orthogonality_deg"]}
        runs[str(blades)] = data
        print(f"  {blades} blades: cells={data['cells']} iter="
              f"{data['iterations']} Q={data['flow_rate_in']:.4f} "
              f"dP_total={data['delta_p_total']:.4f} "
              f"Tz_on_fluid={data['torque_on_fluid']:.4f} "
              f"P={data['shaft_power']:.4f} eta={data['efficiency']:.3f} "
              f"backflow={data['backflow']['backflow_fraction']:.2f}")
        check(data["converged"], f"impeller{blades} converged")
        check(data["mass_balance"]["relative_imbalance"] < 1e-6,
              f"impeller{blades} mass relative imbalance "
              f"{data['mass_balance']['relative_imbalance']:.2e}")
        check(abs(data["flow_rate_out"] - data["flow_rate_in"])
              / data["flow_rate_in"] < 1e-4,
              f"impeller{blades} Q_in={data['flow_rate_in']:.5f} "
              f"Q_out={data['flow_rate_out']:.5f}")
        check(data["blade_pressure_side_mean_p"]
              > data["blade_suction_side_mean_p"],
              f"impeller{blades} pressure side "
              f"{data['blade_pressure_side_mean_p']:.3f} > suction side "
              f"{data['blade_suction_side_mean_p']:.3f}")
        check(0.0 < data["efficiency"] < 1.0,
              f"impeller{blades} efficiency {data['efficiency']:.3f} in (0,1)")
        check(data["delta_p_total"] > 0 and data["torque_on_fluid"] > 0,
              f"impeller{blades} positive head and shaft torque")
    check(runs["6"]["delta_p_total"] > runs["4"]["delta_p_total"],
          "trend: 6 blades give higher total-pressure rise than 4")

    # Figure from the 6-blade field.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    field = json.loads((WORK / "impeller6_field.json").read_text())
    centres = np.array(field["centres"])
    speed = np.hypot(field["u"], field["v"])
    pressure = np.array(field["p"])
    tri = Triangulation(centres[:, 0], centres[:, 1])
    # Mask Delaunay triangles spanning the hub-eye hole.
    tri_centres = centres[tri.triangles].mean(axis=1)
    tri.set_mask(np.hypot(tri_centres[:, 0], tri_centres[:, 1]) < R_EYE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, values, title, cmap in [
            (axes[0], speed, "|u| (absolute)", "viridis"),
            (axes[1], pressure, "pressure", "RdBu_r")]:
        lo, hi = np.percentile(values, [1, 99])
        art = ax.tripcolor(tri, values, shading="gouraud", cmap=cmap,
                           vmin=lo, vmax=hi)
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.plot(R_INTERFACE * np.cos(theta), R_INTERFACE * np.sin(theta),
                "w--", lw=1)
        ax.set_aspect("equal")
        ax.set_title(title)
        fig.colorbar(art, ax=ax, shrink=0.85)
    for side, marker in [("pressure", "o"), ("suction", "s")]:
        pts = [(b["r"], b["p"]) for b in field["blade_faces"]
               if b["side"] == side]
        axes[2].scatter([p[0] for p in pts], [p[1] for p in pts],
                        s=8, marker=marker, label=f"{side} side")
    axes[2].set_xlabel("blade radius r")
    axes[2].set_ylabel("static pressure")
    axes[2].set_title("Blade surface pressure (6 blades)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.suptitle(f"Centrifugal impeller MRF: omega={OMEGA}, "
                 f"Re_omega={RE_OMEGA:.0f}, eta={runs['6']['efficiency']:.3f} "
                 f"(dashed: rotor/stator interface)")
    fig.tight_layout()
    fig_path = ROOT / "figures" / "phase5_impeller.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return {
        "operating_point": {
            "rho": RHO, "mu": MU, "omega": OMEGA,
            "re_omega_definition": "rho*omega*R_tip^2/mu",
            "re_omega": RE_OMEGA,
            "geometry": {"eye_radius": R_EYE, "blade_tip_radius": R_TIP,
                         "rotor_interface_radius": R_INTERFACE,
                         "outer_radius": R_OUTER, "blade_thickness": 0.03,
                         "blade_shape": "radial straight"},
            "inlet": f"hub eye radial inflow u_r=+{U_R_INLET} (outward into "
                     "the passages), u_theta=0",
            "outlet": "outer circle pressure outlet p=0 (inletOutlet)",
            "definitions": {
                "delta_p_total": "mass-weighted total pressure "
                                 "(p + rho|u|^2/2) outlet minus inlet",
                "torque_on_fluid": "-torque_fluid_on_blades (wall_torque "
                                   "with -mu*omega curvature correction)",
                "shaft_power": "omega * torque_on_fluid",
                "efficiency": "Q_in * delta_p_total / shaft_power",
            },
        },
        "runs": runs,
        "figure": str(fig_path.relative_to(ROOT)),
    }


def mcp_section(client: McpClient):
    print("[mcp] impeller MRF stdio JSON-RPC E2E (coarse mesh)")
    result = {}
    mesh = client.call_tool("generate_mesh", {
        "template": "impeller",
        "parameters": {"blades": 6, "surface_size": 0.045},
    })
    check("_error" not in mesh, f"generate_mesh impeller: {mesh.get('_error')}")
    zones = {z["name"]: z["cells"] for z in mesh["cell_zones"]}
    check(set(zones) == {"rotor", "stator"},
          f"generate_mesh zones {zones}")
    result["mesh"] = {"mesh_id": mesh["mesh_id"], "cells": mesh["cells"],
                      "zones": zones}
    inspected = client.call_tool("inspect_mesh", {"mesh_id": mesh["mesh_id"]})
    check("_error" not in inspected, "inspect_mesh ok")
    izones = {z["name"]: z["cells"] for z in inspected["cell_zones"]}
    check(izones == zones, f"inspect_mesh zones {izones}")
    result["inspect_zones"] = izones

    case = client.call_tool("create_or_update_case", {
        "mesh_id": mesh["mesh_id"],
        "case": {
            "name": "impeller-mrf-e2e",
            "solver": "steady",
            "density": RHO,
            "dynamic_viscosity": MU,
            "inlet_velocity": [0.0, 0.0],
            "initial_velocity": [0.0, 0.0],
            "reference_velocity": OMEGA * R_TIP,
            "reference_length": 2 * R_TIP,
            "max_iterations": 3000,
            "residual_tolerance": 1e-5,
            "mrf": {"zone_name": "rotor", "omega": OMEGA,
                    "centre": [0.0, 0.0],
                    "rotating_wall_patches": ["blades"]},
            "boundaries": [
                {"name": "inlet", "kind": "inlet",
                 "velocity": [U_R_INLET, 0.0],
                 "profile": {"kind": "radial", "centre": [0.0, 0.0]}},
                {"name": "outlet", "kind": "pressure_outlet",
                 "pressure": 0.0},
            ],
        },
    })
    check("_error" not in case, f"create MRF case: {case.get('_error')}")
    case_id = case["case_id"]
    started = time.time()
    start = client.call_tool(
        "start_simulation", {"case_id": case_id, "timeout_seconds": 600},
        meta={"progressToken": "phase5-impeller"})
    check(start.get("state") == "running", f"start -> running: {start}")
    status, polls, max_query = poll_case(
        client, case_id, {"completed", "failed", "cancelled"}, timeout=600)
    elapsed = time.time() - started
    client.drain_notifications(0.5)
    progress = client.progress_notifications()
    check(status["state"] == "completed",
          f"MRF case completed: {status.get('error')}")
    check(len(progress) >= 3, f"progress notifications: {len(progress)}")
    print(f"  solve elapsed={elapsed:.1f}s polls={polls} "
          f"max_status_query={max_query:.3f}s")
    result.update({"case_id": case_id, "elapsed_seconds": elapsed,
                   "progress_notifications": len(progress),
                   "summary": status.get("summary")})

    torque = client.call_tool("query_wall_torque",
                              {"case_id": case_id, "patch": "blades"})
    check("_error" not in torque, f"query_wall_torque: {torque.get('_error')}")
    check(math.isfinite(torque["torque_z"]) and torque["torque_z"] < 0,
          f"fluid-on-blades torque {torque['torque_z']:.4f} < 0 "
          f"(omega>0, fluid resists)")
    result["wall_torque"] = torque

    forces = client.call_tool("query_wall_forces", {"case_id": case_id})
    check("_error" not in forces and "blades" in forces["wall_forces"],
          "query_wall_forces includes blades")
    result["wall_forces"] = forces["wall_forces"]

    rendered = client.call_tool("render_case_result",
                                {"case_id": case_id, "kind": "velocity"})
    check("_error" not in rendered, f"render velocity: {rendered.get('_error')}")
    path = Path(rendered["output_path"])
    check(path.is_file() and rendered["file_bytes"] > 0,
          f"render PNG non-empty: {path} {rendered['file_bytes']} B")
    width, height = png_dimensions(path)
    result["render"] = {"path": str(path), "file_bytes": rendered["file_bytes"],
                        "width": width, "height": height}

    exported = client.call_tool("export_case_result",
                                {"case_id": case_id, "format": "vtu"})
    check("_error" not in exported, f"export vtu: {exported.get('_error')}")
    vtu_path = Path(exported["output_path"])
    check(vtu_path.is_file() and exported["file_bytes"] > 0,
          f"export VTU non-empty: {vtu_path} {exported['file_bytes']} B")
    result["export_vtu"] = {"path": str(vtu_path),
                            "file_bytes": exported["file_bytes"],
                            "cells": exported["cells"]}
    result["stdout_lines"] = client.stdout_lines
    print(f"  stdout JSON-RPC lines asserted: {client.stdout_lines}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--only", choices=["couette", "impeller", "mcp"])
    parser.add_argument("--surface-size", type=float, default=0.022)
    args = parser.parse_args()

    if not args.no_build:
        print("building release example + cfd-mcp...")
        subprocess.run([cargo_path(), "build", "--release", "-p", "cfd-cli",
                        "--example", "phase5_validation"],
                       cwd=ROOT, check=True)
        subprocess.run([cargo_path(), "build", "--release", "-p", "cfd-mcp"],
                       cwd=ROOT, check=True)
    example = ROOT / "target" / "release" / "examples" / "phase5_validation"
    binary = ROOT / "target" / "release" / "cfd-mcp"

    results = {"phase": 5, "version": "0.7.0"}
    started = time.time()
    if args.only in (None, "couette"):
        results["couette"] = couette_section(example)
    if args.only in (None, "impeller", "mcp"):
        cases_dir = ROOT / "cases" / "phase5-mcp-e2e"
        if cases_dir.exists():
            shutil.rmtree(cases_dir)
        cases_dir.mkdir(parents=True)
        client = McpClient(binary, {"OPENFLOW_CASES_DIR": str(cases_dir)},
                           "phase5")
        try:
            info = client.initialize()
            check(info["serverInfo"]["version"] == workspace_version(),
                  f"server version {info['serverInfo']['version']}")
            if args.only in (None, "impeller"):
                results["impeller"] = impeller_section(
                    example, client, args.surface_size)
            if args.only in (None, "mcp"):
                results["mcp_e2e"] = mcp_section(client)
        finally:
            client.close()
    results["elapsed_seconds"] = time.time() - started
    if args.only is None:
        out = ROOT / "validation" / "phase5.json"
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"wrote {out} in {results['elapsed_seconds']:.1f}s")
    print("Phase 5 acceptance: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
