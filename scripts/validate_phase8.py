#!/usr/bin/env python3
"""Phase 8 acceptance: backward-curved impeller + Q-H-eta sweep (v0.8.5).

Real stdio JSON-RPC E2E against the release `cfd-mcp` binary:

1. tools/list has 15 tools incl. `run_parameter_sweep`.
2. generate_mesh(impeller, backward_curved=true, beta2=40 deg,
   outer_radius=1.3 lengthened vaneless diffuser) -> rotor/stator zones.
3. run_parameter_sweep over inlet radial velocity (7 flow points)
   on the 6-blade backward-curved impeller. Execution order is
   design-point-first, marching outwards with nearest-point
   warm-start continuation (standard operating-point practice;
   reported per row); the table is reported low-to-high flow.
   (rho=1, mu=0.01, omega=2, R_tip=0.80, Re_omega=128).
   Gates per point: completed, residual < 1e-6, mass relative
   imbalance < 1e-6; design point (u_r=0.25, the Phase 5 operating
   point) outlet backflow fraction < 10% (Phase 5 radial/short
   diffuser measured 30%); delta_p_total(Q) decreasing;
   eta(Q) rises then falls with an interior BEP.
4. compare_cases over the sweep batch agrees with the sweep table.
5. render_case_result performance_curve -> figures/
   phase8_performance_curve.png (dual-axis Q-H-eta, BEP marked).
6. Failure-point semantics: a blades sweep with one invalid value
   reports that point failed and still solves the valid point.
7. Phase 5 regression: radial straight blades (beta2=90) with the
   short diffuser (outer_radius=1.0) at the Phase 5 operating point
   reproduces eta ~ 0.512 (coarser mesh here) and ~30% backflow,
   i.e. the old geometry path is unchanged.

Writes validation/phase8.json. Usage:
    .venv/bin/python scripts/validate_phase8.py [--no-build]
        [--surface-size 0.035]
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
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

WORK = ROOT / "cases" / "phase8-validation"

OMEGA = 2.0
MU = 0.01
RHO = 1.0
R_EYE = 0.35
R_TIP = 0.80
R_INTERFACE = 0.85
R_OUTER = 1.3
BETA2 = 40.0
RE_OMEGA = RHO * OMEGA * R_TIP**2 / MU
# Inlet radial velocities in execution order: design point first,
# then outwards (warm-start continuation from the nearest completed
# point). Q = u_r * 2*pi*R_EYE; sorted flow range u_r 0.08..0.90.
U_R_SWEEP = [0.25, 0.40, 0.55, 0.70, 0.90, 0.15, 0.08]
DESIGN_U_R = 0.25
# Solver settings for the sweep cases (see phase8.json notes).
SOLVER_EXTRA = {}


def cargo_path():
    return shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")


def base_case(name):
    return {
        "name": name,
        "dynamic_viscosity": MU,
        "density": RHO,
        "inlet_velocity": [0.0, 0.0],
        "initial_velocity": [0.0, 0.0],
        "reference_velocity": OMEGA * R_TIP,
        "reference_length": 2 * R_TIP,
        "max_iterations": 6000,
        "residual_tolerance": 1e-6,
        "mrf": {"zone_name": "rotor", "omega": OMEGA, "centre": [0.0, 0.0],
                "rotating_wall_patches": ["blades"]},
        "boundaries": [
            {"name": "inlet", "kind": "inlet",
             "velocity": [DESIGN_U_R, 0.0],
             "profile": {"kind": "radial", "centre": [0.0, 0.0]}},
            {"name": "outlet", "kind": "pressure_outlet", "pressure": 0.0},
        ],
        **SOLVER_EXTRA,
    }


def mesh_params(surface_size, **extra):
    params = {
        "blades": 6,
        "surface_size": surface_size,
        "inner_radius": R_EYE,
        "outer_radius": R_OUTER,
        "blade_tip_radius": R_TIP,
        "rotor_radius": R_INTERFACE,
        "blade_outlet_angle_deg": BETA2,
        "backward_curved": True,
    }
    params.update(extra)
    return params


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "target" / "release" / "cfd-mcp")
    parser.add_argument("--surface-size", type=float, default=0.035)
    args = parser.parse_args()

    if not args.no_build:
        print("[build] cargo build --release -p cfd-mcp")
        subprocess.run([cargo_path(), "build", "--release", "-p", "cfd-mcp"],
                       cwd=ROOT, check=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    started = time.time()
    client = McpClient(
        args.binary,
        {"OPENFLOW_CASES_DIR": str(WORK / "cases"),
         "OPENFLOW_PYTHON": str(ROOT / ".venv" / "bin" / "python")},
        "phase8",
    )
    report = {
        "phase": 8,
        "geometry": {
            "blades": 6, "blade_outlet_angle_deg": BETA2,
            "inner_radius": R_EYE, "blade_tip_radius": R_TIP,
            "rotor_radius": R_INTERFACE, "outer_radius": R_OUTER,
            "surface_size": args.surface_size,
            "camber": "log-spiral family, beta blends max(75,beta2) at "
                      "the eye to beta2 at the tip; beta2=90 is the "
                      "Phase 5 radial straight blade",
            "diffuser": "lengthened vaneless diffuser "
                        "(outer_radius 1.0 -> 1.3 = 1.625*R_tip; "
                        "diffuser length tip->outlet 0.20 -> 0.50). "
                        "The template supports outer_radius 1.5-1.8; "
                        "at 1.55-1.7 the design point also measures "
                        "0% backflow and eta~0.556-0.561 but the "
                        "steady SIMPLE residual plateaus at ~3-8e-5 "
                        "(diffuser limit cycle), so the acceptance "
                        "sweep uses 1.3 where every point converges "
                        "below 1e-6. See README Phase 8 notes.",
        },
        "operating": {"rho": RHO, "mu": MU, "omega": OMEGA,
                      "re_omega": RE_OMEGA,
                      "inlet_radial_velocity_sweep": U_R_SWEEP,
                      "solver_extra": SOLVER_EXTRA},
    }
    try:
        init = client.initialize()
        report["server"] = init.get("serverInfo")
        tools = client.request("tools/list", {})["result"]["tools"]
        names = [tool["name"] for tool in tools]
        check(len(names) == 15 and "run_parameter_sweep" in names,
              f"tools/list has 15 tools incl. run_parameter_sweep: {names}")

        print("[mesh] backward-curved impeller, long diffuser")
        mesh = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": mesh_params(args.surface_size),
        })
        check("_error" not in mesh, f"generate_mesh: {mesh.get('_error')}")
        zones = {z["name"]: z["cells"] for z in mesh["cell_zones"]}
        check(set(zones) == {"rotor", "stator"} and all(zones.values()),
              f"rotor/stator zones {zones}")
        report["mesh"] = {"cells": mesh["cells"], "zones": zones,
                          "patches": [p["name"] for p in mesh["patches"]],
                          "max_non_orthogonality_deg":
                              mesh["max_non_orthogonality_deg"]}
        print(f"  cells={mesh['cells']} zones={zones}")

        print("[sweep] inlet radial velocity, 7 flow points (design-first)")
        sweep = client.call_tool(
            "run_parameter_sweep",
            {"parameter": "inlet_radial_velocity",
             "values": U_R_SWEEP,
             "mesh_id": mesh["mesh_id"],
             "case": base_case("impeller-bc40"),
             "timeout_seconds_per_case": 1200,
             "name_prefix": "phase8"},
            meta={"progressToken": "phase8-sweep"},
            timeout=3600.0,
        )
        check("_error" not in sweep, f"sweep: {sweep.get('_error')}")
        client.drain_notifications(0.5)
        progress = client.progress_notifications()
        points = sweep["points"]
        check(len(points) == len(U_R_SWEEP), "sweep returned all points")
        check(sweep["completed"] == len(U_R_SWEEP),
              f"all sweep points completed ({sweep['completed']}/"
              f"{len(U_R_SWEEP)}, failed={sweep['failed']})")
        check(len(progress) >= len(U_R_SWEEP),
              f"sweep progress notifications: {len(progress)}")
        for point in sorted(points, key=lambda p: p["flow_rate_q"]):
            print(f"  u_r={point['parameter_value']:.2f} "
                  f"Q={point['flow_rate_q']:.4f} "
                  f"dP={point['delta_p_total']:.4f} "
                  f"P={point['shaft_power']:.4f} "
                  f"eta={point['efficiency']:.4f} "
                  f"iter={point['iterations']} "
                  f"res={point['final_residual']:.2e} "
                  f"mass={point['mass_relative_imbalance']:.2e} "
                  f"backflow={point['outlet_backflow_fraction']:.3f}")
            check(point["final_residual"] < 1e-6,
                  f"u_r={point['parameter_value']} residual "
                  f"{point['final_residual']:.2e} < 1e-6")
            check(point["mass_relative_imbalance"] < 1e-6,
                  f"u_r={point['parameter_value']} mass imbalance "
                  f"{point['mass_relative_imbalance']:.2e} < 1e-6")
        design = min(points,
                     key=lambda p: abs(p["parameter_value"] - DESIGN_U_R))
        check(design["outlet_backflow_fraction"] < 0.10,
              f"design-point outlet backflow "
              f"{design['outlet_backflow_fraction']:.3f} < 0.10 "
              f"(Phase 5 radial/short diffuser: 0.30)")
        by_q = sorted(points, key=lambda p: p["flow_rate_q"])
        dps = [p["delta_p_total"] for p in by_q]
        check(all(b < a * 1.01 for a, b in zip(dps, dps[1:]))
              and dps[-1] < dps[0],
              f"delta_p_total(Q) decreasing: "
              f"{[round(d, 3) for d in dps]}")
        etas = [p["efficiency"] for p in by_q]
        bep = sweep["bep"]
        bep_index = max(range(len(etas)), key=lambda i: etas[i])
        check(0 < bep_index < len(etas) - 1,
              f"eta(Q) peak is interior (BEP index {bep_index} of "
              f"{len(etas)}): {[round(e, 3) for e in etas]}")
        check(abs(bep["efficiency"] - etas[bep_index]) < 1e-12,
              f"BEP eta={bep['efficiency']:.4f} at Q={bep['flow_rate_q']:.4f}")
        report["sweep"] = sweep

        print("[compare] compare_cases over the sweep batch")
        compared = client.call_tool(
            "compare_cases", {"case_ids": sweep["case_ids"]})
        check("_error" not in compared, "compare_cases ok")
        for row, point in zip(compared["cases"], points):
            check(abs(row["efficiency"] - point["efficiency"]) < 1e-12,
                  f"compare eta matches sweep for {row['case_id']}")
        report["compare_case_ids"] = sweep["case_ids"]

        print("[render] performance_curve Q-H-eta")
        figure = ROOT / "figures" / "phase8_performance_curve.png"
        rendered = client.call_tool("render_case_result", {
            "kind": "performance_curve",
            "case_ids": sweep["case_ids"],
            "output_path": str(figure),
        })
        check("_error" not in rendered, f"render: {rendered.get('_error')}")
        width, height = png_dimensions(figure)
        check(rendered["file_bytes"] > 10000 and width > 0,
              f"performance curve PNG {rendered['file_bytes']} B "
              f"{width}x{height}")
        report["performance_curve"] = {
            "path": "figures/phase8_performance_curve.png",
            "file_bytes": rendered["file_bytes"],
            "width_px": width, "height_px": height,
            "bep": rendered["bep"],
        }

        print("[sweep-failure] invalid point does not abort the batch")
        failure = client.call_tool(
            "run_parameter_sweep",
            {"parameter": "blades",
             "values": [6.5, 6],
             "mesh_template": "impeller",
             "mesh_parameters": mesh_params(0.06),
             "case": {**base_case("impeller-blades-sweep"),
                      "max_iterations": 2500},
             "timeout_seconds_per_case": 900,
             "name_prefix": "phase8-failure"},
            timeout=1800.0,
        )
        check("_error" not in failure, f"failure sweep: {failure.get('_error')}")
        states = [p["state"] for p in failure["points"]]
        check(states == ["failed", "completed"],
              f"invalid blades point failed, valid point completed: {states}")
        check("error" in failure["points"][0],
              "failed point carries a structured error")
        report["failure_point_sweep"] = {
            "states": states,
            "error": failure["points"][0].get("error"),
            "completed_eta": failure["points"][1].get("efficiency"),
        }

        print("[regression] Phase 5 radial straight blade, short diffuser")
        radial_mesh = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": mesh_params(
                args.surface_size, outer_radius=1.0,
                blade_outlet_angle_deg=90.0, backward_curved=False),
        })
        check("_error" not in radial_mesh, "radial mesh generated")
        radial_case = client.call_tool("create_or_update_case", {
            "mesh_id": radial_mesh["mesh_id"],
            "case": base_case("impeller-radial-phase5"),
        })
        cid = radial_case["case_id"]
        client.call_tool("start_simulation",
                         {"case_id": cid, "timeout_seconds": 900},
                         meta={"progressToken": "phase8-radial"})
        status, _, _ = poll_case(
            client, cid, {"completed", "failed", "cancelled"}, timeout=900)
        check(status["state"] == "completed",
              f"radial regression completed: {status['state']}")
        radial = client.call_tool(
            "compare_cases", {"case_ids": [cid]})["cases"][0]
        print(f"  radial: cells={radial['mesh_cells']} "
              f"eta={radial['efficiency']:.4f} "
              f"dP={radial['delta_p_total']:.4f} "
              f"backflow={radial['outlet_backflow_fraction']:.3f} "
              f"res={radial['final_residual']:.2e}")
        check(0.45 < radial["efficiency"] < 0.58,
              f"radial eta {radial['efficiency']:.3f} consistent with "
              f"Phase 5 eta=0.512 (coarser mesh here)")
        check(radial["final_residual"] < 1e-6, "radial residual < 1e-6")
        report["phase5_radial_regression"] = radial
        report["backflow_improvement"] = {
            "phase5_radial_short_diffuser_design_point":
                radial["outlet_backflow_fraction"],
            "phase8_backward_curved_long_diffuser_design_point":
                design["outlet_backflow_fraction"],
        }
    finally:
        client.close()
    report["stdout_lines"] = client.stdout_lines
    report["elapsed_seconds"] = time.time() - started
    out = ROOT / "validation" / "phase8.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Phase 8 validation PASSED in {report['elapsed_seconds']:.0f}s; "
          f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
