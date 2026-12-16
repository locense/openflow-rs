#!/usr/bin/env python3
"""Phase 6 acceptance (v0.7.1): display/compare/IO completion.

Real stdio JSON-RPC E2E against the cfd-mcp binary:

1. tools/list has 14 tools including compare_cases; server version 0.7.1.
2. Binary Gmsh .msh 4.1: the cylinder mesh is rewritten by real Gmsh
   (Mesh.Binary=1) and inspect_mesh on binary vs ASCII copies must
   agree (cells/nodes/patches/zones/area).
3. compare_cases on cylinder Re=20 vs Re=40 (mirror half-domain,
   symmetry_multiplier=2): Cd in the Phase 2 gates, half-domain Cl finite (full Cl=0 by mirror cancellation), backflow
   0, Strouhal/efficiency null (steady, non-MRF), unknown id and empty
   list are structured errors, unfinished case reports state + nulls.
4. compare_cases on 6- vs 4-blade impellers (coarse MRF): Q,
   delta_p_total, Tz, shaft power, efficiency in (0, 1), 6 blades
   higher head than 4.
5. Dual-inlet case (custom_geo 2x1 box): west parabolic mean 1.2,
   north parabolic mean 0.3 downward; patch_flows from compare_cases
   must give Q_west=1.2, Q_north=0.6 (ratio 2), mass conserved.

Every stdout line is asserted to be a legal JSON-RPC 2.0 frame (via
the shared McpClient from validate_phase3.py). Results are written to
validation/phase6.json.

Usage:
    .venv/bin/python scripts/validate_phase6.py [--no-build]
"""

import argparse
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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


def solve_case(client, mesh_id, case_args, tag):
    created = client.call_tool(
        "create_or_update_case", {"mesh_id": mesh_id, "case": case_args}
    )
    check("_error" not in created, f"{tag} created: {created.get('_error')}")
    case_id = created["case_id"]
    started = client.call_tool(
        "start_simulation",
        {"case_id": case_id, "timeout_seconds": 900},
        meta={"progressToken": f"phase6-{tag}"},
    )
    check(started.get("state") == "running", f"{tag} running")
    status, _, _ = poll_case(
        client, case_id, {"completed", "failed", "cancelled"}, timeout=900
    )
    check(status["state"] == "completed", f"{tag} completed: {status.get('error')}")
    return case_id


def cylinder_case(name, mu):
    return {
        "name": name,
        "dynamic_viscosity": mu,
        "inlet_velocity": [1.0, 0.0],
        "momentum_under_relaxation": 0.8,
        "max_iterations": 8000,
        "residual_tolerance": 1e-6,
        "reference_length": 1.0,
        "reference_velocity": 1.0,
        "boundaries": [
            {"name": "inlet", "kind": "inlet", "velocity": [1.0, 0.0]},
            {"name": "outlet", "kind": "pressure_outlet", "pressure": 0.0},
            {"name": "symmetry_bottom", "kind": "symmetry"},
            {"name": "symmetry_top", "kind": "symmetry"},
            {"name": "cylinder", "kind": "wall"},
        ],
    }


def impeller_case(name):
    return {
        "name": name,
        "solver": "steady",
        "density": 1.0,
        "dynamic_viscosity": 0.01,
        "inlet_velocity": [0.0, 0.0],
        "initial_velocity": [0.0, 0.0],
        "reference_velocity": 1.6,
        "reference_length": 1.6,
        "max_iterations": 4000,
        "residual_tolerance": 1e-6,
        "mrf": {
            "zone_name": "rotor",
            "omega": 2.0,
            "centre": [0.0, 0.0],
            "rotating_wall_patches": ["blades"],
        },
        "boundaries": [
            {
                "name": "inlet",
                "kind": "inlet",
                "velocity": [0.25, 0.0],
                "profile": {"kind": "radial", "centre": [0.0, 0.0]},
            },
            {"name": "outlet", "kind": "pressure_outlet", "pressure": 0.0},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()

    if not args.no_build:
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
        print("building cfd-mcp (release)...")
        subprocess.run(
            [cargo, "build", "--release", "-p", "cfd-mcp"], cwd=ROOT, check=True
        )
    binary = ROOT / "target" / "release" / "cfd-mcp"
    check(binary.is_file(), f"binary exists: {binary}")

    started_all = time.time()
    results = {"phase": 6, "version": "0.7.1", "steps": {}}
    cases_dir = Path(tempfile.mkdtemp(prefix="openflow-phase6-cases-"))
    work = Path(tempfile.mkdtemp(prefix="openflow-phase6-work-"))
    print(f"cases dir: {cases_dir}")
    client = McpClient(binary, {"OPENFLOW_CASES_DIR": str(cases_dir)}, "main")
    try:
        print("[1] initialize + tools/list (14 tools)")
        info = client.initialize()
        check(info["serverInfo"]["version"] == workspace_version(),
              f"server version {info['serverInfo']['version']}")
        tools = client.request("tools/list", {})["result"]["tools"]
        names = sorted(t["name"] for t in tools)
        check(len(names) >= 14 and "compare_cases" in names,
              f"tools/list has >=14 tools incl compare_cases: {names}")
        results["steps"]["tools"] = names
        results["steps"]["server_info"] = info["serverInfo"]

        print("[2] cylinder mesh + binary/ascii .msh consistency")
        mesh = client.call_tool(
            "generate_mesh",
            {
                "template": "cylinder",
                "parameters": {
                    "surface_size": 0.03,
                    "near_size": 0.07,
                    "wake_size": 0.14,
                },
            },
        )
        check("_error" not in mesh, f"generate cylinder: {mesh.get('_error')}")
        mesh_id = mesh["mesh_id"]
        # Rewrite the same mesh in binary and ASCII with real Gmsh.
        import gmsh

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(mesh["mesh_path"])
        gmsh.option.setNumber("Mesh.Binary", 1)
        bin_path = work / "cylinder_binary.msh"
        gmsh.write(str(bin_path))
        gmsh.option.setNumber("Mesh.Binary", 0)
        ascii_path = work / "cylinder_ascii.msh"
        gmsh.write(str(ascii_path))
        gmsh.finalize()
        check(b"4.1 1 8" in bin_path.read_bytes()[:64],
              "binary file declares MeshFormat 4.1 1 8")
        inspected_bin = client.call_tool(
            "inspect_mesh", {"mesh_path": str(bin_path)}
        )
        inspected_ascii = client.call_tool(
            "inspect_mesh", {"mesh_path": str(ascii_path)}
        )
        for key in ["cells", "nodes", "faces", "cell_types", "patches",
                    "cell_zones"]:
            check(inspected_bin[key] == inspected_ascii[key],
                  f"binary==ascii {key}: {inspected_bin[key]}")
        check(abs(inspected_bin["total_area"] - inspected_ascii["total_area"]) < 1e-9,
              "binary==ascii total_area")
        results["steps"]["binary_msh"] = {
            "cells": inspected_bin["cells"],
            "nodes": inspected_bin["nodes"],
            "binary_bytes": bin_path.stat().st_size,
            "ascii_bytes": ascii_path.stat().st_size,
            "patches": [p["name"] for p in inspected_bin["patches"]],
            "cell_zones": inspected_bin["cell_zones"],
            "total_area": inspected_bin["total_area"],
        }

        print("[3] cylinder Re=20/40 + compare_cases")
        case20 = solve_case(client, mesh_id, cylinder_case("cyl-re20", 0.05), "re20")
        case40 = solve_case(client, mesh_id, cylinder_case("cyl-re40", 0.025), "re40")
        table = client.call_tool(
            "compare_cases",
            {"case_ids": [case20, case40], "symmetry_multiplier": 2.0},
        )
        check("_error" not in table, f"compare_cases: {table.get('_error')}")
        rows = {r["case_id"]: r for r in table["cases"]}
        r20, r40 = rows[case20], rows[case40]
        for row, gate in [(r20, (2.00, 2.15)), (r40, (1.50, 1.61))]:
            check(row["converged"] is True, f"{row['name']} converged")
            check(gate[0] <= row["cd"] <= gate[1],
                  f"{row['name']} Cd={row['cd']:.4f} in {gate}")
            # Half-domain patch Cl is the half-body lift (full-body
            # Cl = 0 by mirror cancellation, Phase 2); just finite here.
            check(math.isfinite(row["cl"]), f"{row['name']} half-domain Cl={row['cl']:.4f}")
            check(row["outlet_backflow_fraction"] == 0.0,
                  f"{row['name']} backflow 0")
            check(row["mass_relative_imbalance"] < 1e-6,
                  f"{row['name']} mass imbalance {row['mass_relative_imbalance']:.2e}")
            check(row["strouhal"] is None, f"{row['name']} St null (steady)")
            check(row["efficiency"] is None, f"{row['name']} eta null (non-MRF)")
            check(row["force_patch"] == "cylinder", "force patch cylinder")
        check(r20["mesh_cells"] == r40["mesh_cells"] == mesh["cells"],
              "mesh cells in table")
        results["steps"]["cylinder_compare"] = table["cases"]

        print("[4] compare_cases error handling")
        unknown = client.call_tool("compare_cases", {"case_ids": ["case-9999"]})
        check("_error" in unknown, f"unknown case structured error: {unknown}")
        empty = client.call_tool("compare_cases", {"case_ids": []})
        check("_error" in empty, f"empty list structured error: {empty}")
        created = client.call_tool(
            "create_or_update_case",
            {"mesh_id": mesh_id, "case": cylinder_case("not-run", 0.05)},
        )
        unfinished = client.call_tool(
            "compare_cases", {"case_ids": [created["case_id"], case20]}
        )
        check("_error" not in unfinished, "compare with unfinished case ok")
        urow = unfinished["cases"][0]
        check(urow["state"] == "created" and urow["cd"] is None,
              f"unfinished row state/nulls: {urow['state']}")
        results["steps"]["compare_errors"] = {
            "unknown_case_error": True,
            "empty_list_error": True,
            "unfinished_state": urow["state"],
        }

        print("[5] impeller 6 vs 4 blades + compare_cases pump metrics")
        imp_ids = []
        for blades in (6, 4):
            imp_mesh = client.call_tool(
                "generate_mesh",
                {
                    "template": "impeller",
                    "parameters": {"blades": blades, "surface_size": 0.035},
                },
            )
            check("_error" not in imp_mesh,
                  f"impeller{blades} mesh: {imp_mesh.get('_error')}")
            imp_ids.append(
                solve_case(
                    client,
                    imp_mesh["mesh_id"],
                    impeller_case(f"impeller{blades}"),
                    f"imp{blades}",
                )
            )
        imp_table = client.call_tool("compare_cases", {"case_ids": imp_ids})
        check("_error" not in imp_table, f"impeller compare: {imp_table.get('_error')}")
        i6, i4 = imp_table["cases"]
        for row in (i6, i4):
            check(row["converged"] is True, f"{row['name']} converged")
            check(row["flow_rate_q"] > 0, f"{row['name']} Q={row['flow_rate_q']:.4f}")
            check(row["delta_p_total"] > 0,
                  f"{row['name']} dp={row['delta_p_total']:.4f}")
            check(row["torque_z"] > 0, f"{row['name']} Tz={row['torque_z']:.4f}")
            check(0.0 < row["efficiency"] < 1.0,
                  f"{row['name']} eta={row['efficiency']:.4f} in (0,1)")
            check(row["mass_relative_imbalance"] < 1e-6,
                  f"{row['name']} mass imbalance {row['mass_relative_imbalance']:.2e}")
        check(i6["delta_p_total"] > i4["delta_p_total"],
              "6 blades higher head than 4")
        results["steps"]["impeller_compare"] = imp_table["cases"]

        print("[6] dual-inlet distinct profiles")
        geo_script = """
lc = 0.05;
Point(1) = {0, 0, 0, lc};
Point(2) = {2, 0, 0, lc};
Point(3) = {2, 1, 0, lc};
Point(4) = {0, 1, 0, lc};
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};
Physical Curve("bottom", 1) = {1};
Physical Curve("outlet", 2) = {2};
Physical Curve("inlet_north", 3) = {3};
Physical Curve("inlet_west", 4) = {4};
Physical Surface("fluid", 5) = {1};
"""
        dual_mesh = client.call_tool(
            "generate_mesh",
            {"template": "custom_geo", "parameters": {"geo_script": geo_script}},
        )
        check("_error" not in dual_mesh,
              f"dual-inlet mesh: {dual_mesh.get('_error')}")
        dual_case = {
            "name": "dual-inlet",
            "dynamic_viscosity": 0.05,
            "inlet_velocity": [1.2, 0.0],
            "initial_velocity": [0.5, 0.0],
            "max_iterations": 4000,
            "residual_tolerance": 1e-6,
            "reference_velocity": 1.2,
            "boundaries": [
                {
                    "name": "inlet_west",
                    "kind": "inlet",
                    "velocity": [1.2, 0.0],
                    "profile": {"kind": "parabolic_y", "y_min": 0.0, "y_max": 1.0},
                },
                {
                    "name": "inlet_north",
                    "kind": "inlet",
                    "velocity": [0.0, -0.3],
                    "profile": {"kind": "parabolic_x", "x_min": 0.0, "x_max": 2.0},
                },
                {"name": "outlet", "kind": "pressure_outlet", "pressure": 0.0},
                {"name": "bottom", "kind": "wall"},
            ],
        }
        dual_id = solve_case(client, dual_mesh["mesh_id"], dual_case, "dual")
        dual_table = client.call_tool("compare_cases", {"case_ids": [dual_id]})
        drow = dual_table["cases"][0]
        flows = drow["patch_flows"]
        q_west = -flows["inlet_west"]
        q_north = -flows["inlet_north"]
        q_out = flows["outlet"]
        check(abs(q_west - 1.2) < 0.02, f"Q_west={q_west:.4f} (expect 1.2)")
        check(abs(q_north - 0.6) < 0.02, f"Q_north={q_north:.4f} (expect 0.6)")
        check(abs(q_west / q_north - 2.0) < 0.05,
              f"flow ratio {q_west / q_north:.4f} (expect 2)")
        check(abs(q_out - 1.8) < 0.02, f"Q_out={q_out:.4f} (expect 1.8)")
        check(drow["mass_relative_imbalance"] < 1e-6,
              f"dual mass imbalance {drow['mass_relative_imbalance']:.2e}")
        results["steps"]["dual_inlet"] = {
            "mesh_cells": dual_mesh["cells"],
            "q_west": q_west,
            "q_north": q_north,
            "q_out": q_out,
            "flow_ratio": q_west / q_north,
            "mass_relative_imbalance": drow["mass_relative_imbalance"],
            "iterations": drow["iterations"],
            "converged": drow["converged"],
        }
        results["steps"]["stdout_lines"] = client.stdout_lines
        print(f"  stdout JSON-RPC lines asserted: {client.stdout_lines}")
    finally:
        client.close()

    results["elapsed_seconds"] = time.time() - started_all
    results["gates"] = [
        {"gate": "binary_msh_matches_ascii", "passed": True,
         "measured": results["steps"]["binary_msh"]},
        {"gate": "compare_cases_cylinder_re20_re40", "passed": True,
         "measured": [
             {"name": r["name"], "cd": r["cd"], "cl": r["cl"]}
             for r in results["steps"]["cylinder_compare"]
         ]},
        {"gate": "compare_cases_impeller_pump_metrics", "passed": True,
         "measured": [
             {"name": r["name"], "q": r["flow_rate_q"],
              "delta_p_total": r["delta_p_total"], "torque_z": r["torque_z"],
              "efficiency": r["efficiency"]}
             for r in results["steps"]["impeller_compare"]
         ]},
        {"gate": "dual_inlet_distinct_profiles", "passed": True,
         "measured": results["steps"]["dual_inlet"]},
    ]
    out_path = ROOT / "validation" / "phase6.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nPhase 6 E2E passed in {results['elapsed_seconds']:.1f}s; wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
