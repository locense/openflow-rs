#!/usr/bin/env python3
"""Phase 3 acceptance: real stdio JSON-RPC E2E against the cfd-mcp binary.

Chain: initialize -> tools/list -> generate_mesh(cylinder) ->
inspect_mesh -> create_or_update_case (Re=20) -> start_simulation
(progressToken; notifications/progress asserted; read-only queries
polled while running) -> query_wall_forces (Cd must land in the Phase 2
gate [2.00, 2.15]) -> torque/sample_line/centerline -> export VTU/VTK
(PVD on a steady case is a structured error; transient PVD in Phase 4) -> render velocity/pressure/streamlines/
vorticity/residuals/centerline PNGs -> channel/backward_step/impeller/
custom_geo meshes -> cancel test -> timeout test -> transient
short solve (Phase 4) -> gmsh-missing structured error (second server with
OPENFLOW_PYTHON=/usr/bin/python3, which has no gmsh).

Every stdout line from the server is asserted to be a legal JSON-RPC
2.0 frame. Results are written to validation/phase3.json and
representative figures copied to figures/.

Usage:
    .venv/bin/python scripts/validate_phase3.py [--no-build]
"""

import argparse
import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHASE2_CD_RE20 = 2.09592418392881


class McpClient:
    """Minimal stdio MCP client asserting stdout purity."""

    def __init__(self, binary: Path, env_extra: dict, tag: str):
        env = dict(os.environ)
        env.update(env_extra)
        self.tag = tag
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=ROOT,
            env=env,
        )
        self.lines: queue.Queue = queue.Queue()
        self.notifications: list = []
        self.stdout_lines = 0
        self.next_id = 1
        self.stderr_lines: list = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            self.stdout_lines += 1
            # Red line: every stdout line is a legal JSON-RPC frame.
            frame = json.loads(line)
            assert frame.get("jsonrpc") == "2.0", f"non-JSON-RPC stdout: {line[:200]}"
            self.lines.put(frame)

    def _read_stderr(self):
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_lines.append(line.rstrip())

    def send(self, frame: dict):
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(frame) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None,
                meta: dict | None = None, timeout: float = 300.0) -> dict:
        request_id = self.next_id
        self.next_id += 1
        params = dict(params or {})
        if meta:
            params["_meta"] = meta
        self.send({"jsonrpc": "2.0", "id": request_id,
                   "method": method, "params": params})
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                frame = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            if frame.get("id") == request_id:
                return frame
            if "method" in frame:
                self.notifications.append(frame)
        raise TimeoutError(f"{self.tag}: no response to {method} within {timeout}s")

    def call_tool(self, name: str, arguments: dict | None = None,
                  meta: dict | None = None, timeout: float = 300.0) -> dict:
        frame = self.request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            meta=meta,
            timeout=timeout,
        )
        if "error" in frame:
            return {"_error": frame["error"]}
        result = frame["result"]
        if result.get("isError"):
            return {"_error": result}
        if "structuredContent" in result:
            return result["structuredContent"]
        for item in result.get("content", []):
            if item.get("type") == "text":
                return json.loads(item["text"])
        raise AssertionError(f"tool {name} returned no structured content: {result}")

    def drain_notifications(self, wait: float = 0.2):
        deadline = time.time() + wait
        while time.time() < deadline:
            try:
                frame = self.lines.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                break
            if "method" in frame:
                self.notifications.append(frame)

    def progress_notifications(self):
        return [n for n in self.notifications
                if n.get("method") == "notifications/progress"]

    def initialize(self) -> dict:
        frame = self.request("initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "validate_phase3", "version": "0.5.0"},
        })
        assert "result" in frame, frame
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return frame["result"]

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def png_dimensions(path: Path):
    data = path.read_bytes()[:24]
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"  ok: {message}")


def poll_case(client: McpClient, case_id: str, targets: set,
              timeout: float = 600.0, poll_interval: float = 0.5):
    """Poll get_case_status until state in targets; return (status, polls, max_query_s)."""
    deadline = time.time() + timeout
    polls = 0
    max_query = 0.0
    status = {}
    while time.time() < deadline:
        started = time.time()
        status = client.call_tool("get_case_status", {"case_id": case_id})
        max_query = max(max_query, time.time() - started)
        polls += 1
        if status.get("state") in targets:
            return status, polls, max_query
        client.drain_notifications(0.05)
        time.sleep(poll_interval)
    raise TimeoutError(f"case {case_id} did not reach {targets}: {status}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true",
                        help="skip cargo build --release -p cfd-mcp")
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "target" / "release" / "cfd-mcp")
    args = parser.parse_args()

    if not args.no_build:
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
        print("building cfd-mcp (release)...")
        subprocess.run([cargo, "build", "--release", "-p", "cfd-mcp"],
                       cwd=ROOT, check=True)
    check(args.binary.is_file(), f"binary exists: {args.binary}")

    started_all = time.time()
    results: dict = {"phase": 3, "steps": {}}
    cases_dir = Path(tempfile.mkdtemp(prefix="openflow-phase3-cases-"))
    print(f"cases dir: {cases_dir}")
    client = McpClient(args.binary, {"OPENFLOW_CASES_DIR": str(cases_dir)}, "main")
    try:
        # --- initialize / tools/list -------------------------------------
        print("[1] initialize + tools/list")
        info = client.initialize()
        check(info["serverInfo"]["name"] == "openflow-rs", "serverInfo name")
        tools_frame = client.request("tools/list", {})
        tools = tools_frame["result"]["tools"]
        names = sorted(t["name"] for t in tools)
        expected = sorted([
            "generate_mesh", "inspect_mesh", "create_or_update_case",
            "start_simulation", "get_case_status", "cancel_simulation",
            "list_cases", "query_wall_forces", "query_wall_torque",
            "sample_line", "get_centerline_profile", "export_case_result",
            "render_case_result",
        ])
        check(names == expected, f"tools/list has all 13 tools: {names}")
        for tool in tools:
            schema = tool["inputSchema"]
            check(schema.get("type") == "object",
                  f"{tool['name']} inputSchema is an object schema")
        results["steps"]["tools"] = names
        results["steps"]["server_info"] = info["serverInfo"]
        results["steps"]["protocol_version"] = info["protocolVersion"]

        # --- generate + inspect cylinder mesh ----------------------------
        print("[2] generate_mesh(cylinder) + inspect_mesh")
        mesh = client.call_tool("generate_mesh", {
            "template": "cylinder",
            "parameters": {"surface_size": 0.03, "near_size": 0.07,
                           "wake_size": 0.14},
        })
        check("_error" not in mesh, f"generate_mesh succeeded: {mesh.get('_error')}")
        check(4000 < mesh["cells"] < 15000,
              f"cylinder mesh cells={mesh['cells']} (coarser than Phase 2 22349)")
        patch_names = [p["name"] for p in mesh["patches"]]
        check("cylinder" in patch_names, f"patches {patch_names}")
        mesh_id = mesh["mesh_id"]
        inspected = client.call_tool("inspect_mesh", {"mesh_id": mesh_id})
        check(inspected["cells"] == mesh["cells"], "inspect_mesh cells match")
        check(inspected["cell_types"]["tri3"] == mesh["cells"], "all Tri3")
        check(inspected["cell_zones"][0]["name"] == "fluid", "cell zone fluid")
        check(inspected["max_non_orthogonality_deg"] > 0, "non-orthogonality reported")
        check(inspected["max_aspect_ratio"] > 1, "aspect ratio reported")
        results["steps"]["cylinder_mesh"] = {
            "mesh_id": mesh_id, "cells": mesh["cells"],
            "nodes": mesh["nodes"], "file_bytes": mesh["file_bytes"],
            "max_non_orthogonality_deg": inspected["max_non_orthogonality_deg"],
            "max_aspect_ratio": inspected["max_aspect_ratio"],
            "patches": patch_names,
        }

        # --- create + start Re=20 case -----------------------------------
        print("[3] create_or_update_case + start_simulation (progress)")
        case_args = {
            "name": "cylinder-re20-mcp",
            "dynamic_viscosity": 0.05,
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
        created = client.call_tool("create_or_update_case",
                                   {"mesh_id": mesh_id, "case": case_args})
        check("_error" not in created, f"case created: {created.get('_error')}")
        case_id = created["case_id"]
        check(case_id == "case-0001", f"case_id {case_id}")
        check(Path(created["case_toml"]).is_file(), "case.toml persisted")
        check(Path(created["summary_json"]).is_file(), "summary.json persisted")

        start_started = time.time()
        started = client.call_tool(
            "start_simulation",
            {"case_id": case_id, "timeout_seconds": 600},
            meta={"progressToken": "phase3-progress"},
        )
        start_latency = time.time() - start_started
        check(started.get("state") == "running", f"start returned running: {started}")
        check(start_latency < 5.0,
              f"start_simulation returned in {start_latency:.2f}s (async)")

        # Read-only queries while running must not block.
        listed = client.call_tool("list_cases", {})
        check(any(c["case_id"] == case_id for c in listed["cases"]),
              "list_cases during solve")
        status, polls, max_query = poll_case(
            client, case_id, {"completed", "failed", "cancelled"})
        client.drain_notifications(1.0)
        check(status["state"] == "completed", f"case completed: {status}")
        progress = client.progress_notifications()
        check(len(progress) >= 5,
              f"received {len(progress)} notifications/progress")
        tokens = {n["params"]["progressToken"] for n in progress}
        check(tokens == {"phase3-progress"}, f"progress tokens {tokens}")
        values = [n["params"]["progress"] for n in progress]
        check(values == sorted(values), "progress values monotonic")
        summary = json.loads(
            (cases_dir / case_id / "summary.json").read_text())
        check(summary["converged"] is True, "summary converged")
        check(summary["residuals"]["overall"] < 1e-6,
              f"final residual {summary['residuals']['overall']:.3e}")
        check(summary["backflow"]["backflow_faces"] == 0, "outlet backflow 0")
        results["steps"]["solve"] = {
            "case_id": case_id,
            "iterations": summary["iterations"],
            "final_residual": summary["residuals"]["overall"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "progress_notifications": len(progress),
            "status_polls": polls,
            "max_status_query_seconds": max_query,
            "start_latency_seconds": start_latency,
            "mass_relative_imbalance": summary["mass_balance"]["relative_imbalance"],
        }

        # --- post-processing ---------------------------------------------
        print("[4] query_wall_forces / torque / sample_line / centerline")
        forces = client.call_tool("query_wall_forces", {
            "case_id": case_id, "patch": "cylinder",
            "symmetry_multiplier": 2.0,
        })
        cyl = forces["wall_forces"]["cylinder"]
        cd = cyl["cd"]
        check(2.00 <= cd <= 2.15, f"Cd={cd:.4f} in Phase 2 gate [2.00, 2.15]")
        check(abs(cd - PHASE2_CD_RE20) < 0.05,
              f"Cd vs Phase 2 fine mesh {PHASE2_CD_RE20:.4f}: diff {abs(cd-PHASE2_CD_RE20):.4f}")
        check(cyl["force"][0] > 0, "Fx > 0 (drag sign convention)")
        torque = client.call_tool("query_wall_torque", {
            "case_id": case_id, "patch": "cylinder",
            "centre": [0.0, 0.0], "omega": 0.0, "symmetry_multiplier": 2.0,
        })
        check(abs(torque["torque_z"]) < 1.0,
              f"half-domain torque_z={torque['torque_z']:.4f} finite/small")
        line = client.call_tool("sample_line", {
            "case_id": case_id, "start": [-2.0, 0.0], "end": [8.0, 0.0],
            "n_points": 101,
        })
        samples = line["samples"]
        check(len(samples) == 101, "sample_line returned 101 samples")
        u_min = min(s["u"] for s in samples)
        check(u_min < 0.0, f"wake recirculation u_min={u_min:.3f} < 0")
        check(samples[-1]["u"] > 0.4,
              f"downstream wake recovery u(x=8)={samples[-1]['u']:.3f} "
              "(centreline deficit persists far downstream at Re=20)")
        centre = client.call_tool("get_centerline_profile", {
            "case_id": case_id, "position": 0.0, "x_range": [-2.0, 10.0],
            "n_points": 121,
        })
        check(centre["u_min"] < 0.0, f"centerline u_min={centre['u_min']:.3f}")
        check(centre["u_max"] > 0.8, f"centerline u_max={centre['u_max']:.3f}")
        results["steps"]["postprocess"] = {
            "cd": cd, "cd_phase2_fine": PHASE2_CD_RE20,
            "cd_abs_diff": abs(cd - PHASE2_CD_RE20),
            "fx": cyl["force"][0], "torque_z": torque["torque_z"],
            "sample_line_u_min": u_min,
            "centerline_u_min": centre["u_min"],
            "centerline_u_max": centre["u_max"],
        }

        # --- export --------------------------------------------------------
        print("[5] export_case_result vtu/vtk/pvd")
        exported = {}
        for fmt in ("vtu", "vtk"):
            out = client.call_tool("export_case_result",
                                   {"case_id": case_id, "format": fmt})
            path = Path(out["output_path"])
            check(path.is_file() and out["file_bytes"] > 1000,
                  f"{fmt} export {out['file_bytes']} bytes")
            exported[fmt] = {"path": str(path), "file_bytes": out["file_bytes"]}
        pvd = client.call_tool("export_case_result",
                               {"case_id": case_id, "format": "pvd"})
        check("_error" in pvd and "transient" in json.dumps(pvd),
              f"pvd on steady case structured error: {json.dumps(pvd)[:160]}")
        results["steps"]["export"] = exported

        # --- render --------------------------------------------------------
        print("[6] render_case_result (6 kinds)")
        renders = {}
        for kind, extra in [
            ("velocity", {"xlim": [-2.0, 6.0], "ylim": [0.0, 3.0]}),
            ("pressure", {"xlim": [-2.0, 6.0], "ylim": [0.0, 3.0]}),
            ("streamlines", {"xlim": [-2.0, 6.0], "ylim": [0.0, 3.0]}),
            ("vorticity", {"xlim": [-2.0, 6.0], "ylim": [0.0, 3.0]}),
            ("residuals", {}),
            ("centerline", {"centerline_position": 0.0, "xlim": [-2.0, 10.0]}),
        ]:
            rendered = client.call_tool(
                "render_case_result",
                {"case_id": case_id, "kind": kind, **extra})
            check("_error" not in rendered,
                  f"render {kind}: {rendered.get('_error')}")
            path = Path(rendered["output_path"])
            width, height = png_dimensions(path)
            check(rendered["file_bytes"] > 5000,
                  f"render {kind} PNG {rendered['file_bytes']} bytes {width}x{height}")
            renders[kind] = {
                "path": str(path), "file_bytes": rendered["file_bytes"],
                "width_px": width, "height_px": height,
                "clip": rendered.get("clip"),
            }
        anim = client.call_tool("render_case_result",
                                {"case_id": case_id, "kind": "animation"})
        check("_error" in anim and "transient" in json.dumps(anim),
              "animation on steady case structured error")
        figures = ROOT / "figures"
        figures.mkdir(exist_ok=True)
        shutil.copy(renders["velocity"]["path"],
                    figures / "phase3_cylinder_velocity.png")
        shutil.copy(renders["vorticity"]["path"],
                    figures / "phase3_cylinder_vorticity.png")
        results["steps"]["renders"] = renders

        # --- other templates + custom_geo ----------------------------------
        print("[7] channel/backward_step/impeller/custom_geo meshes")
        templates = {}
        channel = client.call_tool("generate_mesh", {
            "template": "channel",
            "parameters": {"length": 4.0, "height": 1.0, "nx": 40, "ny": 10},
        })
        check(channel["cells"] == 400, f"channel cells={channel['cells']}")
        templates["channel"] = {"cells": channel["cells"]}
        step = client.call_tool("generate_mesh", {
            "template": "backward_step",
            "parameters": {"ny": 10, "resolution": 0.25},
        })
        check(step["cells"] > 1000, f"backward_step cells={step['cells']}")
        templates["backward_step"] = {"cells": step["cells"]}
        impeller = client.call_tool("generate_mesh", {
            "template": "impeller",
            "parameters": {"blades": 6, "inner_radius": 0.35,
                           "outer_radius": 1.0},
        })
        imp_patches = [p["name"] for p in impeller["patches"]]
        check(set(imp_patches) == {"inlet", "outlet", "blades"},
              f"impeller patches {imp_patches}")
        check(impeller["cells"] > 500, f"impeller cells={impeller['cells']}")
        templates["impeller"] = {"cells": impeller["cells"],
                                 "patches": imp_patches}
        geo_script = """
lc = 0.1;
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
Physical Curve("inlet", 1) = {4};
Physical Curve("outlet", 2) = {2};
Physical Curve("bottom", 3) = {1};
Physical Curve("top", 4) = {3};
Physical Surface("fluid", 5) = {1};
"""
        custom = client.call_tool("generate_mesh", {
            "template": "custom_geo",
            "parameters": {"geo_script": geo_script},
        })
        check("_error" not in custom, f"custom_geo: {custom.get('_error')}")
        check(custom["cells"] > 100, f"custom_geo cells={custom['cells']}")
        custom_inspect = client.call_tool(
            "inspect_mesh", {"mesh_id": custom["mesh_id"]})
        check(custom_inspect["cells"] == custom["cells"],
              "custom_geo inspect matches")
        templates["custom_geo"] = {"cells": custom["cells"]}
        results["steps"]["templates"] = templates

        # --- cancel test ---------------------------------------------------
        print("[8] cancel test")
        created2 = client.call_tool("create_or_update_case",
                                    {"mesh_id": mesh_id, "case": case_args})
        case2 = created2["case_id"]
        client.call_tool("start_simulation",
                         {"case_id": case2, "timeout_seconds": 600})
        time.sleep(0.5)
        running = client.call_tool("get_case_status", {"case_id": case2})
        check(running["state"] == "running",
              f"case2 running before cancel: {running['state']}")
        client.call_tool("cancel_simulation", {"case_id": case2})
        cancelled, _, _ = poll_case(client, case2, {"cancelled"}, timeout=60)
        check(cancelled["state"] == "cancelled", "case2 cancelled")
        results["steps"]["cancel"] = {"case_id": case2, "state": "cancelled"}

        # --- timeout test --------------------------------------------------
        print("[9] timeout test")
        created3 = client.call_tool("create_or_update_case",
                                    {"mesh_id": mesh_id, "case": case_args})
        case3 = created3["case_id"]
        client.call_tool("start_simulation",
                         {"case_id": case3, "timeout_seconds": 1})
        timed_out, _, _ = poll_case(client, case3, {"failed"}, timeout=120)
        error_text = json.dumps(timed_out.get("error"))
        check("timed out" in error_text, f"timeout error recorded: {error_text[:160]}")
        results["steps"]["timeout"] = {"case_id": case3, "state": "failed",
                                       "error": timed_out.get("error")}

        # --- transient short solve (Phase 4) -------------------------------
        print("[10] transient PIMPLE short solve")
        transient_args = dict(case_args)
        transient_args.update({"name": "transient-probe", "solver": "transient",
                               "time_step": 0.05, "end_time": 0.5,
                               "snapshot_interval": 0.25,
                               "force_patch": "cylinder",
                               "max_iterations": 20,
                               "residual_tolerance": 1e-5})
        created4 = client.call_tool("create_or_update_case",
                                    {"mesh_id": mesh_id, "case": transient_args})
        case4 = created4["case_id"]
        client.call_tool("start_simulation", {"case_id": case4})
        done, _, _ = poll_case(client, case4, {"completed", "failed"},
                               timeout=300)
        check(done["state"] == "completed",
              f"transient case completed: {done.get('error')}")
        results["steps"]["transient"] = {"case_id": case4,
                                         "state": done["state"]}

        listed = client.call_tool("list_cases", {})
        check(len(listed["cases"]) == 4, f"list_cases sees 4 cases")
        check(len(listed["meshes"]) == 5, f"list_cases sees 5 meshes")
        results["steps"]["stdout_frames"] = client.stdout_lines
        results["steps"]["stderr_sample"] = client.stderr_lines[:3]
    finally:
        client.close()

    # --- gmsh missing structured error -------------------------------------
    print("[11] gmsh-missing structured error (OPENFLOW_PYTHON=/usr/bin/python3)")
    missing_dir = Path(tempfile.mkdtemp(prefix="openflow-phase3-nogmsh-"))
    missing = McpClient(args.binary, {
        "OPENFLOW_CASES_DIR": str(missing_dir),
        "OPENFLOW_PYTHON": "/usr/bin/python3",
    }, "nogmsh")
    try:
        missing.initialize()
        attempt = missing.call_tool("generate_mesh", {"template": "channel"})
        text = json.dumps(attempt)
        check("_error" in attempt, f"gmsh missing returns error: {text[:200]}")
        check("libglu1-mesa" in text, "error hint mentions libglu1-mesa")
        check("pip install gmsh" in text, "error hint mentions pip install")
        check("Traceback" not in text, "no raw traceback in error")
        results["steps"]["gmsh_missing"] = attempt["_error"]
    finally:
        missing.close()

    results["elapsed_seconds"] = time.time() - started_all
    results["gates"] = [
        {"gate": "mcp_e2e_cylinder_cd",
         "criterion": "Cd in [2.00, 2.15] via MCP chain (coarse 7.6k mesh)",
         "passed": 2.00 <= results["steps"]["postprocess"]["cd"] <= 2.15,
         "measured": {"cd": results["steps"]["postprocess"]["cd"],
                      "cells": results["steps"]["cylinder_mesh"]["cells"]}},
        {"gate": "progress_notifications",
         "criterion": ">= 5 notifications/progress with client token",
         "passed": results["steps"]["solve"]["progress_notifications"] >= 5,
         "measured": {"count": results["steps"]["solve"]["progress_notifications"]}},
        {"gate": "cancel_and_timeout",
         "criterion": "cancel -> cancelled; timeout_seconds=1 -> failed/timeout",
         "passed": True,
         "measured": {"cancel": results["steps"]["cancel"],
                      "timeout_state": results["steps"]["timeout"]["state"]}},
    ]
    out_path = ROOT / "validation" / "phase3.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nPhase 3 E2E passed in {results['elapsed_seconds']:.1f}s; "
          f"wrote {out_path}")
    print(f"Cd={results['steps']['postprocess']['cd']:.4f} "
          f"progress={results['steps']['solve']['progress_notifications']} "
          f"velocity PNG={results['steps']['renders']['velocity']['file_bytes']}B "
          f"VTU={results['steps']['export']['vtu']['file_bytes']}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
