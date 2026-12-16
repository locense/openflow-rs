#!/usr/bin/env python3
"""Phase 4 acceptance: transient PIMPLE + Karman vortex street.

1. Startup Couette time-convergence order (analytic series, ny=320,
   dt halving): BDF1 order ~1, BDF2 order ~2 (least-squares fit of
   log L2 error vs log dt; BDF2 fit over dt>=0.0125 where the spatial
   error floor does not yet dominate, all points reported).
2. Full-domain cylinder Re=100 to t*=150 (BDF2, dt=0.05): periodic
   window t in [120, 150] must satisfy St in [0.162, 0.175] (Cl upward
   zero crossings + FFT cross-check), mean Cd in [1.32, 1.45],
   Cl amplitude (max-min)/2 in [0.30, 0.38], no outlet backflow spike
   (max backflow face fraction and max per-step |dCd|/|dCl| reported).
3. Transient MCP E2E over real stdio JSON-RPC (short coarse case,
   separate from the long Karman run): generate_mesh(full cylinder) ->
   create transient case -> start (progress notifications) -> completed
   -> query_wall_forces (force history) -> render force_history +
   vorticity PNGs and animation GIF -> export PVD.

Writes validation/phase4.json and figures/phase4_*.png/.gif.
Usage:
    .venv/bin/python scripts/validate_phase4.py [--no-build]
        [--only couette|karman|mcp] [--karman-end 150]
        [--mesh-surface 0.02] [--mesh-near 0.05] [--mesh-wake 0.1]
"""

import argparse
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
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


def cargo_path():
    return shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")


def run_json(command, **kwargs):
    proc = subprocess.run(command, cwd=ROOT, check=True,
                          capture_output=True, text=True, **kwargs)
    for line in proc.stderr.splitlines():
        print(f"    {line}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def fit_order(runs, min_dt=0.0):
    points = [(r["dt"], r["l2_error"]) for r in runs if r["dt"] >= min_dt]
    x = np.log([p[0] for p in points])
    y = np.log([p[1] for p in points])
    slope, intercept = np.polyfit(x, y, 1)
    pairwise = [
        math.log(points[i][1] / points[i + 1][1])
        / math.log(points[i][0] / points[i + 1][0])
        for i in range(len(points) - 1)
    ]
    return {"fit_order": float(slope), "pairwise_orders": pairwise,
            "fit_points_dt": [p[0] for p in points]}


def couette_section(example: Path):
    print("[couette] startup Couette time-convergence order")
    data = run_json([str(example), "couette"])
    result = dict(data)
    for name, min_dt in [("backward_euler", 0.0), ("bdf2", 0.0125)]:
        runs = data["schemes"][name]
        fit = fit_order(runs, min_dt=min_dt)
        fit_all = fit_order(runs, min_dt=0.0)
        result["schemes"][name] = {"runs": runs, **fit,
                                   "fit_order_all_points": fit_all["fit_order"]}
        print(f"  {name}: fit order {fit['fit_order']:.3f} "
              f"(all points {fit_all['fit_order']:.3f}), "
              f"pairwise {[round(o, 3) for o in fit['pairwise_orders']]}")
    bdf1 = result["schemes"]["backward_euler"]["fit_order"]
    bdf2 = result["schemes"]["bdf2"]["fit_order"]
    check(0.85 <= bdf1 <= 1.15, f"BDF1 order {bdf1:.3f} ~ 1")
    check(1.8 <= bdf2 <= 2.2, f"BDF2 order {bdf2:.3f} ~ 2")
    for name in ("backward_euler", "bdf2"):
        for run in result["schemes"][name]["runs"]:
            check(run["converged_steps"] == run["steps"],
                  f"{name} dt={run['dt']} all steps outer-converged")
    # Figure: error vs dt.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    for name, label, marker in [("backward_euler", "BDF1", "o"),
                                ("bdf2", "BDF2", "s")]:
        runs = result["schemes"][name]["runs"]
        ax.loglog([r["dt"] for r in runs], [r["l2_error"] for r in runs],
                  marker=marker, label=f"{label} (fit "
                  f"{result['schemes'][name]['fit_order']:.2f})")
    dt_ref = np.array([0.00625, 0.1])
    ax.loglog(dt_ref, 0.09 * dt_ref, "--", color="gray", label="slope 1")
    ax.loglog(dt_ref, 0.09 * dt_ref**2 / 0.1, ":", color="gray",
              label="slope 2")
    ax.set_xlabel("dt")
    ax.set_ylabel("L2 error vs analytic Couette (t=1, ny=320)")
    ax.set_title("Startup Couette time-convergence order")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = ROOT / "figures" / "phase4_couette_order.png"
    fig.savefig(out)
    plt.close(fig)
    result["figure"] = str(out.relative_to(ROOT))
    return result


def analyse_force_history(samples, window):
    t = np.array([s["time"] for s in samples])
    cd = np.array([s["cd"] for s in samples])
    cl = np.array([s["cl"] for s in samples])
    mask = (t >= window[0]) & (t <= window[1])
    tw, cdw, clw = t[mask], cd[mask], cl[mask]
    # Strouhal from upward Cl zero crossings (linear interpolation).
    crossings = []
    for i in range(len(tw) - 1):
        if clw[i] < 0.0 <= clw[i + 1]:
            frac = -clw[i] / (clw[i + 1] - clw[i])
            crossings.append(tw[i] + frac * (tw[i + 1] - tw[i]))
    periods = np.diff(crossings)
    period_mean = float(np.mean(periods))
    st_crossing = 1.0 / period_mean
    # FFT cross-check (Hann window, mean removed).
    dt = float(tw[1] - tw[0])
    signal = (clw - clw.mean()) * np.hanning(len(clw))
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(clw), d=dt)
    peak = int(np.argmax(spectrum[1:]) + 1)
    # Parabolic interpolation of the spectral peak (bin width 1/30 is
    # too coarse to report raw).
    if 0 < peak < len(spectrum) - 1:
        y0, y1, y2 = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
        denom = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    else:
        shift = 0.0
    st_fft = float(freqs[peak] + shift * (freqs[1] - freqs[0]))
    return {
        "window": list(window),
        "samples_in_window": int(mask.sum()),
        "cd_mean": float(cdw.mean()),
        "cd_min": float(cdw.min()),
        "cd_max": float(cdw.max()),
        "cl_mean": float(clw.mean()),
        "cl_min": float(clw.min()),
        "cl_max": float(clw.max()),
        "cl_amplitude_half_range": float((clw.max() - clw.min()) / 2.0),
        "cl_peak_abs": float(np.max(np.abs(clw))),
        "period_mean_zero_crossing": period_mean,
        "period_std_zero_crossing": float(np.std(periods)),
        "periods_counted": int(len(periods)),
        "strouhal_zero_crossing": float(st_crossing),
        "strouhal_fft": st_fft,
        "max_abs_dcd_per_step": float(np.max(np.abs(np.diff(cdw)))),
        "max_abs_dcl_per_step": float(np.max(np.abs(np.diff(clw)))),
    }


def parse_vtu(path: Path):
    tree = ET.parse(path)
    root = tree.getroot()
    arrays = {}
    for array in root.iter("DataArray"):
        name = array.get("Name")
        values = np.fromstring(array.text or "", sep=" ")
        if name:
            arrays[name] = values
        elif array.get("NumberOfComponents") == "3" and "points" not in arrays:
            arrays["points"] = values.reshape(-1, 3)[:, :2]
    connectivity = arrays["connectivity"].astype(int)
    offsets = arrays["offsets"].astype(int)
    cells = []
    start = 0
    for offset in offsets:
        cells.append(connectivity[start:offset])
        start = offset
    return arrays["points"], cells, arrays["u"], arrays["v"], arrays["p"]


def cell_vorticity(points, cells, u, v):
    """Green-Gauss cell vorticity from cell-centred u/v."""
    centres = np.array([points[cell].mean(axis=0) for cell in cells])
    areas = np.zeros(len(cells))
    for i, cell in enumerate(cells):
        pts = points[cell]
        areas[i] = 0.5 * abs(
            np.sum(pts[:, 0] * np.roll(pts[:, 1], -1)
                   - np.roll(pts[:, 0], -1) * pts[:, 1])
        )
    # Face map: sorted node pair -> (owner, neighbour, Sf owner-outward).
    faces = {}
    for i, cell in enumerate(cells):
        for k in range(len(cell)):
            a, b = int(cell[k]), int(cell[(k + 1) % len(cell)])
            pa, pb = points[a], points[b]
            edge = pb - pa
            sf = np.array([edge[1], -edge[0]])  # outward for CCW cell
            key = tuple(sorted((a, b)))
            if key in faces:
                owner, _, sf_owner = faces[key]
                faces[key] = (owner, i, sf_owner)
            else:
                faces[key] = (i, None, sf)
    grad_u = np.zeros((len(cells), 2))
    grad_v = np.zeros((len(cells), 2))
    for owner, neighbour, sf in faces.values():
        if neighbour is None:
            uf, vf = u[owner], v[owner]
            grad_u[owner] += uf * sf
            grad_v[owner] += vf * sf
        else:
            uf = 0.5 * (u[owner] + u[neighbour])
            vf = 0.5 * (v[owner] + v[neighbour])
            grad_u[owner] += uf * sf
            grad_v[owner] += vf * sf
            grad_u[neighbour] -= uf * sf
            grad_v[neighbour] -= vf * sf
    grad_u /= areas[:, None]
    grad_v /= areas[:, None]
    return centres, grad_v[:, 0] - grad_u[:, 1]


def karman_section(example: Path, args):
    print("[karman] full-domain cylinder Re=100")
    mesh_path = ROOT / "validation" / "phase4" / "cylinder_full.msh"
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    gen = run_json([
        sys.executable, str(ROOT / "scripts" / "generate_phase4_mesh.py"),
        str(mesh_path), "--surface", str(args.mesh_surface),
        "--near", str(args.mesh_near), "--wake", str(args.mesh_wake),
    ])
    print(f"  mesh: {gen}")
    # Run dir under cases/ (gitignored, real disk): snapshot VTUs are
    # several MB each and would overflow a small tmpfs /tmp.
    out_dir = ROOT / "cases" / "phase4-karman"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    print(f"  run dir: {out_dir}")
    summary = run_json([
        str(example), "karman", "--mesh", str(mesh_path),
        "--out-dir", str(out_dir), "--dt", str(args.karman_dt),
        # Outer-iteration convergence is the dominant accuracy factor
        # for the shedding frequency (measured sensitivity, restart
        # from a developed state): residual 1e-5 -> St 0.148,
        # 1e-6 -> St 0.164, 1e-7 -> St 0.166. The case therefore uses
        # residual 1e-6 with alpha_u/alpha_p = 0.8/0.4 (faster outer
        # convergence than the shared 0.7/0.3 defaults; 0.85/0.5
        # stalls in the impulsive startup, >= 0.9/0.7 stalls even from
        # a developed state). See validation/phase4/karman_re100.toml.
        "--end", str(args.karman_end), "--outer", "40",
        "--residual", "1e-6", "--alpha-u", "0.8", "--alpha-p", "0.4",
        "--snapshot-interval", "1.0", "--perturbation", "0.2",
    ])
    print(f"  summary: cells={summary['cells']} steps={summary['steps']} "
          f"cfl_max={summary['cfl_max']:.2f} "
          f"elapsed={summary['elapsed_seconds']:.1f}s "
          f"outer/step={summary['outer_per_step']:.2f}")
    samples = json.loads(
        (out_dir / "force_history.json").read_text())["samples"]
    step_history = json.loads((out_dir / "step_history.json").read_text())
    window = (args.karman_end - 30.0, args.karman_end)
    stats = analyse_force_history(samples, window)
    print(f"  window {window}: St={stats['strouhal_zero_crossing']:.4f} "
          f"(FFT {stats['strouhal_fft']:.4f}) Cd_mean={stats['cd_mean']:.4f} "
          f"Cl_amp={stats['cl_amplitude_half_range']:.4f}")
    backflow_window = [s for s in step_history
                       if window[0] <= s["time"] <= window[1]]
    stats["max_backflow_fraction_window"] = max(
        s["backflow_fraction"] for s in backflow_window)
    stats["max_backflow_faces_window"] = max(
        s["backflow_faces"] for s in backflow_window)
    stats["outlet_faces"] = backflow_window[0]["outlet_faces"]
    check(0.162 <= stats["strouhal_zero_crossing"] <= 0.175,
          f"St {stats['strouhal_zero_crossing']:.4f} in [0.162, 0.175]")
    check(1.32 <= stats["cd_mean"] <= 1.45,
          f"mean Cd {stats['cd_mean']:.4f} in [1.32, 1.45]")
    check(0.30 <= stats["cl_amplitude_half_range"] <= 0.38,
          f"Cl amplitude {stats['cl_amplitude_half_range']:.4f} in [0.30, 0.38]")
    check(stats["max_abs_dcd_per_step"] < 0.05
          and stats["max_abs_dcl_per_step"] < 0.05,
          "no force spikes in window "
          f"(max |dCd|={stats['max_abs_dcd_per_step']:.4f}, "
          f"max |dCl|={stats['max_abs_dcl_per_step']:.4f} per step)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.animation import FuncAnimation, PillowWriter

    # Force-history figure.
    t = np.array([s["time"] for s in samples])
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.plot(t, [s["cd"] for s in samples], label="Cd", linewidth=0.8)
    ax.plot(t, [s["cl"] for s in samples], label="Cl", linewidth=0.8)
    ax.axvspan(window[0], window[1], color="gray", alpha=0.15,
               label="statistics window")
    ax.axhline(0.0, color="k", linewidth=0.8)
    # Clip the impulsive-start Cd spike at t*=0 (uniform initial field)
    # so the shedding signal is readable; statistics are unaffected.
    ax.set_ylim(-1.0, 2.0)
    ax.set_xlabel("t* = t U/D")
    ax.set_ylabel("force coefficient")
    ax.set_title(f"Karman cylinder Re=100 force history "
                 f"(St={stats['strouhal_zero_crossing']:.3f}, "
                 f"mean Cd={stats['cd_mean']:.3f}, "
                 f"Cl amp={stats['cl_amplitude_half_range']:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    force_fig = ROOT / "figures" / "phase4_karman_force_history.png"
    fig.savefig(force_fig)
    plt.close(fig)

    # Vorticity figure + GIF from snapshot VTUs in the window.
    snapshot_files = sorted((out_dir / "snapshots").glob("step_*.vtu"))
    frames = []
    for path in snapshot_files:
        step = int(path.stem.split("_")[1])
        time_value = step * args.karman_dt
        if window[0] <= time_value <= window[1]:
            frames.append((time_value, path))
    check(len(frames) >= 10, f"GIF frames from snapshots: {len(frames)}")
    points, cells, u, v, _p = parse_vtu(frames[-1][1])
    triangles = []
    tri_cell = []
    for i, cell in enumerate(cells):
        if len(cell) == 3:
            triangles.append(cell)
            tri_cell.append(i)
        elif len(cell) == 4:
            triangles.append([cell[0], cell[1], cell[2]])
            tri_cell.append(i)
            triangles.append([cell[0], cell[2], cell[3]])
            tri_cell.append(i)
    triangles = np.array(triangles)
    tri_cell = np.array(tri_cell)
    triang = mtri.Triangulation(points[:, 0], points[:, 1], triangles)

    frame_vorticity = []
    for time_value, path in frames:
        _pts, _cells, fu, fv, _fp = parse_vtu(path)
        _centres, vorticity = cell_vorticity(points, cells, fu, fv)
        frame_vorticity.append(vorticity)
    bound = float(np.percentile(
        np.abs(np.concatenate(frame_vorticity)), 99))
    clip_note = f"symmetric clip +/-{bound:.3g} (99th percentile)"

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    plot = ax.tripcolor(triang, facecolors=frame_vorticity[-1][tri_cell],
                        cmap="RdBu_r", vmin=-bound, vmax=bound,
                        shading="flat")
    fig.colorbar(plot, ax=ax, label=f"vorticity omega_z ({clip_note})")
    ax.set_xlim(-2, 12)
    ax.set_ylim(-4, 4)
    ax.set_xlabel("x/D")
    ax.set_ylabel("y/D")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Karman vortex street Re=100, t*={frames[-1][0]:.0f}")
    fig.tight_layout()
    vort_fig = ROOT / "figures" / "phase4_karman_vorticity.png"
    fig.savefig(vort_fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    plot = ax.tripcolor(triang, facecolors=frame_vorticity[0][tri_cell],
                        cmap="RdBu_r", vmin=-bound, vmax=bound,
                        shading="flat")
    fig.colorbar(plot, ax=ax, label=f"vorticity omega_z ({clip_note})")
    ax.set_xlim(-2, 12)
    ax.set_ylim(-4, 4)
    ax.set_xlabel("x/D")
    ax.set_ylabel("y/D")
    ax.set_aspect("equal", adjustable="box")
    title = ax.set_title(f"Karman Re=100 t*={frames[0][0]:.0f}")
    fig.tight_layout()

    def update(index):
        plot.set_array(frame_vorticity[index][tri_cell])
        title.set_text(f"Karman Re=100 t*={frames[index][0]:.0f}")
        return plot, title

    gif_path = ROOT / "figures" / "phase4_karman.gif"
    animation = FuncAnimation(fig, update, frames=len(frames),
                              interval=150, blit=False)
    animation.save(gif_path, writer=PillowWriter(fps=7))
    plt.close(fig)
    print(f"  figures: {force_fig.name}, {vort_fig.name}, "
          f"{gif_path.name} ({gif_path.stat().st_size} bytes, "
          f"{len(frames)} frames)")

    return {
        "mesh_generation": gen,
        "mesh_path": str(mesh_path.relative_to(ROOT)),
        "domain": "x in [-15, 35], y in [-15, 15], D=1 (blockage 1/30), "
                  "symmetry top/bottom, inlet U=1, pressure outlet",
        "reynolds": 100.0,
        "initial_condition": "uniform U=1 plus localised transverse "
                             "perturbation v=0.2*exp(-((x-1.5)^2+y^2)/0.5)",
        "summary": summary,
        "outer_convergence_sensitivity": (
            "restart from developed state, dt=0.05: residual 1e-5 "
            "(alpha 0.7/0.3) St=0.1479; residual 1e-6 (alpha 0.85/0.5) "
            "St=0.1644; residual 1e-7 (alpha 0.85/0.5) St=0.1663; "
            "limiter_k 1->5 and dt 0.05->0.025 at residual 1e-5 changed "
            "St by <0.005, so outer under-convergence, not mesh/dt/"
            "limiter, was the dominant error"),
        "statistics": stats,
        "figures": {
            "force_history": str(force_fig.relative_to(ROOT)),
            "vorticity": str(vort_fig.relative_to(ROOT)),
            "gif": str(gif_path.relative_to(ROOT)),
            "gif_bytes": gif_path.stat().st_size,
            "gif_frames": len(frames),
            "vorticity_clip": clip_note,
        },
    }


def mcp_section(binary: Path):
    print("[mcp] transient stdio JSON-RPC E2E (short coarse case)")
    cases_dir = ROOT / "cases" / "phase4-mcp-e2e"
    if cases_dir.exists():
        shutil.rmtree(cases_dir)
    cases_dir.mkdir(parents=True)
    client = McpClient(binary, {"OPENFLOW_CASES_DIR": str(cases_dir)}, "phase4")
    result = {}
    try:
        info = client.initialize()
        check(info["serverInfo"]["version"] == workspace_version(),
              f"server version {info['serverInfo']['version']}")
        mesh = client.call_tool("generate_mesh", {
            "template": "cylinder",
            "parameters": {"full_domain": True, "surface_size": 0.05,
                           "near_size": 0.1, "wake_size": 0.2},
        })
        check("_error" not in mesh, f"generate_mesh full cylinder: {mesh.get('_error')}")
        print(f"  mesh cells={mesh['cells']} patches="
              f"{[p['name'] for p in mesh['patches']]}")
        result["mesh"] = {"mesh_id": mesh["mesh_id"], "cells": mesh["cells"],
                          "patches": [p["name"] for p in mesh["patches"]]}
        case = client.call_tool("create_or_update_case", {
            "mesh_id": mesh["mesh_id"],
            "case": {
                "name": "karman-e2e-short",
                "solver": "transient",
                "dynamic_viscosity": 0.01,
                "inlet_velocity": [1.0, 0.0],
                "initial_velocity": [1.0, 0.05],
                "time_scheme": "bdf2",
                "time_step": 0.05,
                "end_time": 5.0,
                "snapshot_interval": 0.5,
                "force_patch": "cylinder",
                "max_iterations": 20,
                "residual_tolerance": 1e-5,
                "reference_length": 1.0,
                "reference_velocity": 1.0,
                "boundaries": [
                    {"name": "inlet", "kind": "inlet", "velocity": [1.0, 0.0]},
                    {"name": "outlet", "kind": "pressure_outlet"},
                    {"name": "symmetry_bottom", "kind": "symmetry"},
                    {"name": "symmetry_top", "kind": "symmetry"},
                    {"name": "cylinder", "kind": "wall"},
                ],
            },
        })
        check("_error" not in case, f"create transient case: {case.get('_error')}")
        case_id = case["case_id"]
        started = time.time()
        start = client.call_tool(
            "start_simulation", {"case_id": case_id, "timeout_seconds": 600},
            meta={"progressToken": "phase4-transient"})
        check(start.get("state") == "running", f"start -> running: {start}")
        status, polls, max_query = poll_case(
            client, case_id, {"completed", "failed", "cancelled"},
            timeout=600)
        elapsed = time.time() - started
        client.drain_notifications(0.5)
        progress = client.progress_notifications()
        check(status["state"] == "completed",
              f"transient case completed: {status.get('error')}")
        check(len(progress) >= 3,
              f"progress notifications received: {len(progress)}")
        print(f"  solve elapsed={elapsed:.1f}s polls={polls} "
              f"progress={len(progress)} max_query={max_query*1000:.1f}ms")
        result["solve"] = {"case_id": case_id, "elapsed_seconds": elapsed,
                           "progress_notifications": len(progress),
                           "status_polls": polls,
                           "max_status_query_seconds": max_query}

        forces = client.call_tool("query_wall_forces", {"case_id": case_id})
        check("_error" not in forces, f"query_wall_forces: {forces.get('_error')}")
        history = forces["force_history"]
        check(history["force_patch"] == "cylinder", "force patch cylinder")
        check(len(history["samples"]) == 101,
              f"force history samples {len(history['samples'])} (100 steps + initial)")
        result["force_history_samples"] = len(history["samples"])
        result["final_cd"] = forces["wall_forces"]["cylinder"]["cd"]

        renders = {}
        for kind, extra in [("force_history", {}),
                            ("vorticity", {"xlim": [-2, 12], "ylim": [-4, 4]}),
                            ("animation", {"xlim": [-2, 12], "ylim": [-4, 4]})]:
            rendered = client.call_tool("render_case_result", {
                "case_id": case_id, "kind": kind, **extra})
            check("_error" not in rendered,
                  f"render {kind}: {rendered.get('_error')}")
            path = Path(rendered["output_path"])
            check(path.is_file() and rendered["file_bytes"] > 0,
                  f"render {kind} non-empty: {path} {rendered['file_bytes']} B")
            if kind == "animation":
                check(path.read_bytes()[:6] in (b"GIF87a", b"GIF89a"),
                      "animation is a GIF")
                check(rendered["frames"] == 11,
                      f"animation frames {rendered['frames']} (t=0..5 step 0.5)")
            else:
                width, height = png_dimensions(path)
                check(width > 0 and height > 0, f"render {kind} PNG {width}x{height}")
            renders[kind] = {"path": str(path), "file_bytes": rendered["file_bytes"],
                             "frames": rendered.get("frames"),
                             "clip": rendered.get("clip")}
            print(f"  render {kind}: {rendered['file_bytes']} B "
                  f"frames={rendered.get('frames')}")
        result["renders"] = renders

        exported = client.call_tool("export_case_result", {
            "case_id": case_id, "format": "pvd"})
        check("_error" not in exported, f"export pvd: {exported.get('_error')}")
        check(exported["snapshots"] == 11,
              f"pvd snapshots {exported['snapshots']}")
        pvd_path = Path(exported["output_path"])
        check(pvd_path.is_file() and exported["file_bytes"] > 0,
              f"pvd non-empty: {pvd_path} {exported['file_bytes']} B")
        pvd_text = pvd_path.read_text()
        check("snapshots/step_0100.vtu" in pvd_text, "pvd references step_0100.vtu")
        check((pvd_path.parent / "snapshots" / "step_0100.vtu").is_file(),
              "snapshot VTU exists on disk")
        result["export_pvd"] = {"path": str(pvd_path),
                                "file_bytes": exported["file_bytes"],
                                "snapshots": exported["snapshots"]}
        result["stdout_lines"] = client.stdout_lines
        print(f"  stdout JSON-RPC lines asserted: {client.stdout_lines}")
    finally:
        client.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--only", choices=["couette", "karman", "mcp"])
    parser.add_argument("--karman-end", type=float, default=150.0)
    parser.add_argument("--karman-dt", type=float, default=0.05)
    parser.add_argument("--mesh-surface", type=float, default=0.02)
    parser.add_argument("--mesh-near", type=float, default=0.05)
    parser.add_argument("--mesh-wake", type=float, default=0.1)
    args = parser.parse_args()

    if not args.no_build:
        print("building release example + cfd-mcp...")
        subprocess.run([cargo_path(), "build", "--release", "-p", "cfd-cli",
                        "--example", "phase4_validation"],
                       cwd=ROOT, check=True)
        subprocess.run([cargo_path(), "build", "--release", "-p", "cfd-mcp"],
                       cwd=ROOT, check=True)
    example = ROOT / "target" / "release" / "examples" / "phase4_validation"
    binary = ROOT / "target" / "release" / "cfd-mcp"

    results = {"phase": 4}
    started = time.time()
    if args.only in (None, "couette"):
        results["couette"] = couette_section(example)
    if args.only in (None, "karman"):
        results["karman"] = karman_section(example, args)
    if args.only in (None, "mcp"):
        results["mcp_e2e"] = mcp_section(binary)
    results["elapsed_seconds"] = time.time() - started
    if args.only is None:
        out = ROOT / "validation" / "phase4.json"
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"wrote {out} in {results['elapsed_seconds']:.1f}s")
    else:
        print(json.dumps(results, indent=2)[:4000])
    print("Phase 4 validation PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
