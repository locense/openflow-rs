#!/usr/bin/env python3
"""Generate the Phase 2 validation meshes with Gmsh (Python API).

Meshes (written to ``validation/phase2/`` by default):

- ``backward_step.msh`` — 1:2 sudden expansion, step height ``h = 1``
  (inlet height ``h``, downstream height ``2h``), inlet 4h upstream of the
  step, outlet 30h downstream. Structured Quad4 blocks (transfinite +
  recombine), clustered at the walls, the shear layer (``y = h``) and the
  step. Physical curves: ``inlet``, ``outlet``, ``bottom``, ``top``,
  ``step``; physical surface ``fluid``.
- ``cylinder_half.msh`` — mirror half-domain for a cylinder of diameter
  ``D = 1`` centred at the origin: ``x in [-15, 35]``, ``y in [0, 15]``
  (full-domain blockage ``D / 30``). Tri3 with size fields refining the
  cylinder surface and the wake. Physical curves: ``inlet``, ``outlet``,
  ``symmetry_bottom``, ``symmetry_top``, ``cylinder``; surface ``fluid``.

Interpreter resolution (project convention): ``OPENFLOW_PYTHON`` ->
``.venv/bin/python`` -> ``python3``. Run e.g.::

    .venv/bin/python scripts/generate_phase2_meshes.py

If ``gmsh`` cannot be imported (commonly a missing ``libGLU.so.1`` from
the Ubuntu package ``libglu1-mesa``) a structured error with the fix is
printed instead of a raw traceback.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def import_gmsh():
    try:
        import gmsh
    except Exception as err:  # noqa: BLE001 - report structurally, no stack
        print(
            json.dumps(
                {
                    "error": "gmsh_import_failed",
                    "detail": str(err),
                    "hint": "install gmsh+matplotlib into .venv "
                    "(.venv/bin/python -m pip install gmsh matplotlib); "
                    "if libGLU.so.1 is missing install the system package "
                    "libglu1-mesa (needs administrator approval)",
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    return gmsh


def backward_step(gmsh, out_path: Path, ny_half: int) -> dict:
    """Transfinite Quad4 blocks for the 1:2 backward-facing step."""
    gmsh.model.add("backward_step")
    geo = gmsh.model.geo

    # Block corners: x stations [-4, 0, 8, 30], y stations [0, 1, 2]
    # (upstream block only spans y in [1, 2]).
    xs = [-4.0, 0.0, 8.0, 30.0]
    ys = [0.0, 1.0, 2.0]
    point = {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if i == 0 and j == 0:
                continue  # inside the step solid
            point[(i, j)] = geo.addPoint(x, y, 0.0)

    # Horizontal lines per (x-block, y-station); vertical lines per
    # (x-station, y-block).
    hline = {}
    for i in range(3):
        for j in range(3):
            if i == 0 and j == 0:
                continue
            hline[(i, j)] = geo.addLine(point[(i, j)], point[(i + 1, j)])
    vline = {}
    for i in range(4):
        for j in range(2):
            if i == 0 and j == 0:
                continue
            vline[(i, j)] = geo.addLine(point[(i, j)], point[(i, j + 1)])

    # Surfaces: upstream upper block + downstream lower/upper blocks.
    surfaces = []
    blocks = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]  # (x-block, y-block)
    for i, j in blocks:
        loop = geo.addCurveLoop(
            [hline[(i, j)], vline[(i + 1, j)], -hline[(i, j + 1)], -vline[(i, j)]]
        )
        surfaces.append(geo.addPlaneSurface([loop]))
    geo.synchronize()

    # Transfinite divisions. Progression coef = successive spacing ratio;
    # Bump coef < 1 clusters both ends (walls + shear layer).
    nx = [64, 160, 60]  # cells per x-block
    progression = [0.98, 1.008, 1.03]  # cluster at step, then stretch out
    for i in range(3):
        for j in range(3):
            if (i, j) in hline:
                geo.mesh.setTransfiniteCurve(
                    hline[(i, j)], nx[i] + 1, "Progression", progression[i]
                )
    for (i, j), line in vline.items():
        geo.mesh.setTransfiniteCurve(line, ny_half + 1, "Bump", 0.55)
    for surface in surfaces:
        geo.mesh.setTransfiniteSurface(surface)
        geo.mesh.setRecombine(2, surface)
    geo.synchronize()

    gmsh.model.addPhysicalGroup(1, [vline[(0, 1)]], name="inlet")
    gmsh.model.addPhysicalGroup(1, [vline[(3, 0)], vline[(3, 1)]], name="outlet")
    gmsh.model.addPhysicalGroup(1, [hline[(1, 0)], hline[(2, 0)]], name="bottom")
    gmsh.model.addPhysicalGroup(
        1, [hline[(0, 2)], hline[(1, 2)], hline[(2, 2)]], name="top"
    )
    gmsh.model.addPhysicalGroup(1, [vline[(1, 0)]], name="step")
    gmsh.model.addPhysicalGroup(1, [hline[(0, 1)]], name="upstream_bottom")
    gmsh.model.addPhysicalGroup(2, surfaces, name="fluid")

    gmsh.model.mesh.generate(2)
    gmsh.write(str(out_path))
    return mesh_stats(gmsh)


def cylinder_half(gmsh, out_path: Path, surface_size: float,
                  near_size: float = 0.035, wake_size: float = 0.07) -> dict:
    """Tri3 half-domain mesh around a unit cylinder (mirror symmetry)."""
    gmsh.model.add("cylinder_half")
    geo = gmsh.model.geo

    x_in, x_out, y_top, radius = -15.0, 35.0, 15.0, 0.5
    p_in_bot = geo.addPoint(x_in, 0.0, 0.0)
    p_cyl_left = geo.addPoint(-radius, 0.0, 0.0)
    p_cyl_top = geo.addPoint(0.0, radius, 0.0)
    p_cyl_right = geo.addPoint(radius, 0.0, 0.0)
    p_out_bot = geo.addPoint(x_out, 0.0, 0.0)
    p_out_top = geo.addPoint(x_out, y_top, 0.0)
    p_in_top = geo.addPoint(x_in, y_top, 0.0)
    centre = geo.addPoint(0.0, 0.0, 0.0)

    sym_left = geo.addLine(p_in_bot, p_cyl_left)
    arc_left = geo.addCircleArc(p_cyl_left, centre, p_cyl_top)
    arc_right = geo.addCircleArc(p_cyl_top, centre, p_cyl_right)
    sym_right = geo.addLine(p_cyl_right, p_out_bot)
    outlet = geo.addLine(p_out_bot, p_out_top)
    top = geo.addLine(p_out_top, p_in_top)
    inlet = geo.addLine(p_in_top, p_in_bot)

    loop = geo.addCurveLoop(
        [sym_left, arc_left, arc_right, sym_right, outlet, top, inlet]
    )
    surface = geo.addPlaneSurface([loop])
    geo.synchronize()

    gmsh.model.addPhysicalGroup(1, [inlet], name="inlet")
    gmsh.model.addPhysicalGroup(1, [outlet], name="outlet")
    gmsh.model.addPhysicalGroup(1, [sym_left, sym_right], name="symmetry_bottom")
    gmsh.model.addPhysicalGroup(1, [top], name="symmetry_top")
    gmsh.model.addPhysicalGroup(1, [arc_left, arc_right], name="cylinder")
    gmsh.model.addPhysicalGroup(2, [surface], name="fluid")

    # Size fields: distance-to-cylinder threshold + wake/near boxes.
    field = gmsh.model.mesh.field
    dist = field.add("Distance")
    field.setNumbers(dist, "CurvesList", [arc_left, arc_right])
    field.setNumber(dist, "Sampling", 400)
    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", dist)
    field.setNumber(threshold, "SizeMin", surface_size)
    field.setNumber(threshold, "SizeMax", 1.0)
    field.setNumber(threshold, "DistMin", 0.03)
    field.setNumber(threshold, "DistMax", 4.0)

    wake = field.add("Box")
    field.setNumber(wake, "VIn", wake_size)
    field.setNumber(wake, "VOut", 0.9)
    field.setNumber(wake, "XMin", -1.0)
    field.setNumber(wake, "XMax", 9.0)
    field.setNumber(wake, "YMin", 0.0)
    field.setNumber(wake, "YMax", 2.0)
    field.setNumber(wake, "Thickness", 1.5)

    near = field.add("Box")
    field.setNumber(near, "VIn", near_size)
    field.setNumber(near, "VOut", 0.9)
    field.setNumber(near, "XMin", -1.6)
    field.setNumber(near, "XMax", 2.2)
    field.setNumber(near, "YMin", 0.0)
    field.setNumber(near, "YMax", 1.6)
    field.setNumber(near, "Thickness", 0.8)

    minimum = field.add("Min")
    field.setNumbers(minimum, "FieldsList", [threshold, wake, near])
    field.setAsBackgroundMesh(minimum)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    gmsh.model.mesh.generate(2)
    gmsh.write(str(out_path))
    return mesh_stats(gmsh)


def mesh_stats(gmsh) -> dict:
    stats = {}
    for dim, name in [(1, "line2"), (2, "surface")]:
        types, tags, _ = gmsh.model.mesh.getElements(dim)
        stats[name] = {int(t): len(tag) for t, tag in zip(types, tags)}
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    stats["nodes"] = len(node_tags)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "validation" / "phase2",
        help="directory for .msh files (default validation/phase2)",
    )
    parser.add_argument("--bfs-ny-half", type=int, default=40)
    parser.add_argument("--cylinder-surface-size", type=float, default=0.014)
    parser.add_argument("--cylinder-near-size", type=float, default=0.035)
    parser.add_argument("--cylinder-wake-size", type=float, default=0.07)
    parser.add_argument(
        "--only", choices=["backward_step", "cylinder_half"], default=None
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gmsh = import_gmsh()
    results = {}
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        if args.only in (None, "backward_step"):
            path = args.out_dir / "backward_step.msh"
            results["backward_step"] = backward_step(gmsh, path, args.bfs_ny_half)
            results["backward_step"]["path"] = str(path)
            gmsh.clear()
        if args.only in (None, "cylinder_half"):
            path = args.out_dir / "cylinder_half.msh"
            results["cylinder_half"] = cylinder_half(
                gmsh, path, args.cylinder_surface_size,
                args.cylinder_near_size, args.cylinder_wake_size
            )
            results["cylinder_half"]["path"] = str(path)
    finally:
        gmsh.finalize()
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
