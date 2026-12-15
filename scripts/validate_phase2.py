#!/usr/bin/env python3
"""Phase 2 quantitative validation for openflow-rs.

Regenerates the Gmsh meshes (``scripts/generate_phase2_meshes.py``), drives
the Rust example ``phase2_validation`` (release build, exact CLI solve
path), checks the gates below, writes ``validation/phase2.json`` and
representative figures under ``figures/``.

Gates (definitions matter — see the JSON ``definitions`` block):

- Backward-facing step, 1:2 expansion, ``Re_D = U_mean * 2h / nu = 100``
  (``Re_h = 50``), parabolic inlet: reattachment ``xr/h in [2.85, 3.2]``
  (Erturk 2008: 2.922 at Re_D = 100), outlet backflow faces = 0,
  residual < 1e-6.
- Cylinder half-domain, ``Re_D = 20``: ``Cd in [2.00, 2.15]``,
  ``Lw/D in [0.90, 0.95]`` (Dennis & Chang: Cd 2.05, Lw/D 0.94).
- Cylinder half-domain, ``Re_D = 40``: ``Cd in [1.50, 1.61]``,
  ``Cl = 0`` (exact by mirror symmetry), ``Lw/D in [2.20, 2.35]``
  (Dennis & Chang: Cd 1.52, Lw/D 2.35; Fornberg: Cd 1.50).

``Lw`` is measured from the rear stagnation point (``x = D/2``) to the
centreline ``u = 0`` crossing. Half-domain drag is doubled; the
half-domain ``Fy`` cancels with its mirror image.

Usage (from the repository root)::

    .venv/bin/python scripts/validate_phase2.py [--skip-mesh-gen]
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolve_python() -> str:
    """OPENFLOW_PYTHON -> .venv/bin/python -> python3 (project convention)."""
    env = os.environ.get("OPENFLOW_PYTHON")
    if env:
        return env
    venv = ROOT / ".venv" / "bin" / "python"
    if venv.exists():
        return str(venv)
    return "python3"


def run(cmd, **kwargs):
    print("+", " ".join(str(c) for c in cmd), file=sys.stderr)
    return subprocess.run(cmd, check=True, cwd=ROOT, **kwargs)


def gate(name, criterion, passed, measured):
    return {
        "gate": name,
        "criterion": criterion,
        "passed": bool(passed),
        "measured": measured,
    }


def strip_field(case: dict) -> dict:
    return {k: v for k, v in case.items() if k != "field"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-mesh-gen", action="store_true")
    parser.add_argument(
        "--raw-json",
        type=Path,
        default=None,
        help="reuse a previously captured phase2_validation stdout JSON",
    )
    args = parser.parse_args()

    if not args.skip_mesh_gen and args.raw_json is None:
        run([resolve_python(), "scripts/generate_phase2_meshes.py"])

    if args.raw_json is not None:
        raw = json.loads(args.raw_json.read_text())
    else:
        env = dict(os.environ)
        cargo_bin = str(Path.home() / ".cargo" / "bin")
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
        run(
            ["cargo", "build", "--release", "-p", "cfd-cli",
             "--example", "phase2_validation"],
            env=env,
        )
        proc = run(
            ["./target/release/examples/phase2_validation"],
            capture_output=True,
            text=True,
        )
        raw = json.loads(proc.stdout)

    bfs = raw["backward_step"]
    cyl20 = raw["cylinder_re20"]
    cyl40 = raw["cylinder_re40"]

    gates = [
        gate(
            "backward_step_re100",
            "xr/h in [2.85, 3.2] (tau_w sign change), outlet backflow "
            "faces = 0, converged with residual < 1e-6",
            bfs["converged"]
            and bfs["final_residual"] < 1e-6
            and bfs["backflow_faces"] == 0
            and bfs["xr_over_h_tau"] is not None
            and 2.85 <= bfs["xr_over_h_tau"] <= 3.2,
            {
                "xr_over_h_tau": bfs["xr_over_h_tau"],
                "xr_over_h_near_wall_u": bfs["xr_over_h_near_wall_u"],
                "backflow_faces": bfs["backflow_faces"],
                "outlet_faces": bfs["outlet_faces"],
                "iterations": bfs["iterations"],
                "final_residual": bfs["final_residual"],
                "mass_relative_imbalance": bfs["mass_relative_imbalance"],
                "cells": bfs["cells"],
            },
        ),
        gate(
            "cylinder_re20",
            "Cd in [2.00, 2.15], Lw/D in [0.90, 0.95], converged "
            "residual < 1e-6, outlet backflow faces = 0",
            cyl20["converged"]
            and cyl20["final_residual"] < 1e-6
            and cyl20["backflow_faces"] == 0
            and 2.00 <= cyl20["cd"] <= 2.15
            and cyl20["lw_over_d"] is not None
            and 0.90 <= cyl20["lw_over_d"] <= 0.95,
            {
                "cd": cyl20["cd"],
                "cd_pressure": cyl20["cd_pressure"],
                "cd_viscous": cyl20["cd_viscous"],
                "cl": cyl20["cl"],
                "lw_over_d": cyl20["lw_over_d"],
                "iterations": cyl20["iterations"],
                "final_residual": cyl20["final_residual"],
                "mass_relative_imbalance": cyl20["mass_relative_imbalance"],
                "cells": cyl20["cells"],
            },
        ),
        gate(
            "cylinder_re40",
            "Cd in [1.50, 1.61], Cl = 0 (mirror symmetry), "
            "Lw/D in [2.20, 2.35], converged residual < 1e-6, "
            "outlet backflow faces = 0",
            cyl40["converged"]
            and cyl40["final_residual"] < 1e-6
            and cyl40["backflow_faces"] == 0
            and 1.50 <= cyl40["cd"] <= 1.61
            and abs(cyl40["cl"]) < 1e-12
            and cyl40["lw_over_d"] is not None
            and 2.20 <= cyl40["lw_over_d"] <= 2.35,
            {
                "cd": cyl40["cd"],
                "cd_pressure": cyl40["cd_pressure"],
                "cd_viscous": cyl40["cd_viscous"],
                "cl": cyl40["cl"],
                "half_domain_fy_coefficient": cyl40["half_domain_fy_coefficient"],
                "lw_over_d": cyl40["lw_over_d"],
                "iterations": cyl40["iterations"],
                "final_residual": cyl40["final_residual"],
                "mass_relative_imbalance": cyl40["mass_relative_imbalance"],
                "cells": cyl40["cells"],
            },
        ),
    ]

    summary = {
        "phase": 2,
        "date": "2026-12-15",
        "definitions": {
            "backward_step": "1:2 sudden expansion, step height h = 1 = "
            "inlet height, downstream height 2h, inlet 4h upstream, outlet "
            "30h downstream; Re_D = U_mean*2h/nu = 100 (U_mean = 1, "
            "mu = 0.02, Re_h = 50); fully developed parabolic inlet "
            "(mean 1, peak 1.5); xr from bottom-wall tau_w sign change "
            "(wall-normal finite difference), cross-checked by near-wall "
            "owner-cell u sign change. Reference: Erturk (2008) "
            "xr/h = 2.922 at Re_D = 100 (ER = 2).",
            "cylinder": "mirror half-domain, D = 1, U = 1, x in [-15, 35], "
            "y in [0, 15], symmetry on y = 0 and far-field top, "
            "full-domain blockage D/30; Re_D = 20 (mu = 0.05) / 40 "
            "(mu = 0.025); Cd = 2*Fx_half/(0.5*rho*U^2*D), Cl = 0 exactly "
            "by mirror symmetry (half-domain Fy coefficient reported); "
            "Lw from rear stagnation point x = D/2 to centreline u = 0 "
            "crossing (weighted local-linear reconstruction). References: "
            "Dennis & Chang Cd = 2.05/1.52, Lw/D = 0.94/2.35 at "
            "Re = 20/40; Fornberg Cd = 2.00/1.50.",
            "mesh_files": "validation/phase2/*.msh generated by "
            "scripts/generate_phase2_meshes.py (Gmsh Python API); case "
            "files validation/phase2/*.toml solved through the CLI path.",
        },
        "gates": gates,
        "cases": {
            "backward_step": strip_field(bfs),
            "cylinder_re20": strip_field(cyl20),
            "cylinder_re40": strip_field(cyl40),
        },
        "all_gates_passed": all(g["passed"] for g in gates),
    }

    out_path = ROOT / "validation" / "phase2.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out_path}", file=sys.stderr)

    make_figures(raw)
    for g in gates:
        print(f"{g['gate']}: {'PASS' if g['passed'] else 'FAIL'} {g['measured']}")
    return 0 if summary["all_gates_passed"] else 1


def make_figures(raw: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PolyCollection

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)

    def speed_collection(field, cmap="viridis"):
        nodes = np.array(field["nodes"])
        cells = field["cells"]
        u = np.array(field["u"])
        v = np.array(field["v"])
        speed = np.hypot(u, v)
        polys = [nodes[cell] for cell in cells]
        coll = PolyCollection(polys, cmap=cmap, linewidths=0)
        coll.set_array(speed)
        return coll, speed

    # --- Backward-facing step ---
    bfs = raw["backward_step"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    coll, _ = speed_collection(bfs["field"])
    coll.set_clim(0.0, 1.5)
    axes[0].add_collection(coll)
    centres = np.array(bfs["field"]["centres"])
    u = np.array(bfs["field"]["u"])
    v = np.array(bfs["field"]["v"])
    stride = 37
    axes[0].quiver(
        centres[::stride, 0], centres[::stride, 1],
        u[::stride], v[::stride], scale=28, width=0.0016, color="white",
        alpha=0.65,
    )
    axes[0].set_xlim(-4, 14)
    axes[0].set_ylim(0, 2)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x/h")
    axes[0].set_ylabel("y/h")
    axes[0].set_title(
        "Backward-facing step Re_D=100: speed |u| "
        f"(xr/h = {bfs['xr_over_h_tau']:.3f} from tau_w sign change)"
    )
    fig.colorbar(coll, ax=axes[0], shrink=0.9)
    prof = bfs["bottom_tau_profile"]
    axes[1].plot(prof["x"], prof["tau_x"], lw=1.2)
    axes[1].axhline(0.0, color="k", lw=0.8)
    if bfs["xr_over_h_tau"] is not None:
        axes[1].axvline(bfs["xr_over_h_tau"], color="r", ls="--", lw=1.0,
                        label=f"xr/h = {bfs['xr_over_h_tau']:.3f}")
        axes[1].legend()
    axes[1].set_xlim(0, 10)
    axes[1].set_xlabel("x/h")
    axes[1].set_ylabel(r"bottom-wall $\tau_{w,x}$")
    axes[1].grid(alpha=0.3)
    fig.savefig(figures / "phase2_backward_step.png", dpi=160)
    plt.close(fig)

    # --- Cylinder Re=40 field + centreline (Re=20/40) ---
    cyl40 = raw["cylinder_re40"]
    cyl20 = raw["cylinder_re20"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    coll, _ = speed_collection(cyl40["field"])
    coll.set_clim(0.0, 1.3)
    axes[0].add_collection(coll)
    theta = np.linspace(0, math.pi, 100)
    axes[0].fill(0.5 * np.cos(theta), 0.5 * np.sin(theta), color="white",
                 ec="k", lw=1.0)
    centres = np.array(cyl40["field"]["centres"])
    u = np.array(cyl40["field"]["u"])
    v = np.array(cyl40["field"]["v"])
    mask = (
        (centres[:, 0] > -2.5) & (centres[:, 0] < 7)
        & (centres[:, 1] < 3)
    )
    idx = np.where(mask)[0][::29]
    axes[0].quiver(
        centres[idx, 0], centres[idx, 1], u[idx], v[idx],
        scale=26, width=0.0018, color="white", alpha=0.65,
    )
    axes[0].set_xlim(-2.5, 7)
    axes[0].set_ylim(0, 3)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x/D")
    axes[0].set_ylabel("y/D")
    axes[0].set_title(
        "Cylinder half-domain Re_D=40: speed |u| "
        f"(Cd = {cyl40['cd']:.3f}, Lw/D = {cyl40['lw_over_d']:.3f})"
    )
    fig.colorbar(coll, ax=axes[0], shrink=0.9)
    for case, label in [(cyl20, "Re=20"), (cyl40, "Re=40")]:
        prof = case["centreline_profile"]
        axes[1].plot(prof["x"], prof["u"], lw=1.2,
                     label=f"{label} (Lw/D = {case['lw_over_d']:.3f})")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_xlim(0.5, 5)
    axes[1].set_xlabel("x/D (rear stagnation point at x/D = 0.5)")
    axes[1].set_ylabel("centreline u/U")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.savefig(figures / "phase2_cylinder.png", dpi=160)
    plt.close(fig)
    print(f"wrote figures to {figures}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
