#!/usr/bin/env python3
"""Generate the Phase 4 full-domain cylinder mesh (Karman Re=100).

Geometry identical to the MCP `generate_mesh` cylinder template with
`full_domain=true`: D=1 cylinder at origin, domain x in [-15, 35],
y in [-15, 15] (blockage D/30), symmetry far-field top/bottom, inlet
west, pressure outlet east. Size fields: threshold around the cylinder
(surface -> far), near-body box and wake box.

Usage:
    .venv/bin/python scripts/generate_phase4_mesh.py <out.msh> \
        [--surface 0.014] [--near 0.035] [--wake 0.07]
"""

import argparse
import json

import gmsh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--surface", type=float, default=0.014)
    parser.add_argument("--near", type=float, default=0.035)
    parser.add_argument("--wake", type=float, default=0.07)
    args = parser.parse_args()

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.model.add("cylinder_full")
        geo = gmsh.model.geo
        x_in, x_out, y_top, y_bot, radius = -15.0, 35.0, 15.0, -15.0, 0.5
        centre = geo.addPoint(0.0, 0.0, 0.0)
        p_in_bot = geo.addPoint(x_in, y_bot, 0.0)
        p_out_bot = geo.addPoint(x_out, y_bot, 0.0)
        p_out_top = geo.addPoint(x_out, y_top, 0.0)
        p_in_top = geo.addPoint(x_in, y_top, 0.0)
        p_left = geo.addPoint(-radius, 0.0, 0.0)
        p_top = geo.addPoint(0.0, radius, 0.0)
        p_right = geo.addPoint(radius, 0.0, 0.0)
        p_bot = geo.addPoint(0.0, -radius, 0.0)
        bottom = geo.addLine(p_in_bot, p_out_bot)
        outlet = geo.addLine(p_out_bot, p_out_top)
        top = geo.addLine(p_out_top, p_in_top)
        inlet = geo.addLine(p_in_top, p_in_bot)
        arc_tl = geo.addCircleArc(p_left, centre, p_top)
        arc_tr = geo.addCircleArc(p_top, centre, p_right)
        arc_br = geo.addCircleArc(p_right, centre, p_bot)
        arc_bl = geo.addCircleArc(p_bot, centre, p_left)
        outer = geo.addCurveLoop([bottom, outlet, top, inlet])
        hole = geo.addCurveLoop([arc_tl, arc_tr, arc_br, arc_bl])
        surface = geo.addPlaneSurface([outer, hole])
        geo.synchronize()
        gmsh.model.addPhysicalGroup(1, [inlet], name="inlet")
        gmsh.model.addPhysicalGroup(1, [outlet], name="outlet")
        gmsh.model.addPhysicalGroup(1, [bottom], name="symmetry_bottom")
        gmsh.model.addPhysicalGroup(1, [top], name="symmetry_top")
        gmsh.model.addPhysicalGroup(
            1, [arc_tl, arc_tr, arc_br, arc_bl], name="cylinder"
        )
        gmsh.model.addPhysicalGroup(2, [surface], name="fluid")
        field = gmsh.model.mesh.field
        dist = field.add("Distance")
        field.setNumbers(dist, "CurvesList", [arc_tl, arc_tr, arc_br, arc_bl])
        field.setNumber(dist, "Sampling", 400)
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", dist)
        field.setNumber(threshold, "SizeMin", args.surface)
        field.setNumber(threshold, "SizeMax", 1.0)
        field.setNumber(threshold, "DistMin", 0.03)
        field.setNumber(threshold, "DistMax", 4.0)
        wake = field.add("Box")
        field.setNumber(wake, "VIn", args.wake)
        field.setNumber(wake, "VOut", 0.9)
        field.setNumber(wake, "XMin", -1.0)
        field.setNumber(wake, "XMax", 9.0)
        field.setNumber(wake, "YMin", -2.0)
        field.setNumber(wake, "YMax", 2.0)
        field.setNumber(wake, "Thickness", 1.5)
        near = field.add("Box")
        field.setNumber(near, "VIn", args.near)
        field.setNumber(near, "VOut", 0.9)
        field.setNumber(near, "XMin", -1.6)
        field.setNumber(near, "XMax", 2.2)
        field.setNumber(near, "YMin", -1.6)
        field.setNumber(near, "YMax", 1.6)
        field.setNumber(near, "Thickness", 0.8)
        minimum = field.add("Min")
        field.setNumbers(minimum, "FieldsList", [threshold, wake, near])
        field.setAsBackgroundMesh(minimum)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        gmsh.write(args.out)
        types, tags, _ = gmsh.model.mesh.getElements(2)
        stats = {str(int(t)): len(tag) for t, tag in zip(types, tags)}
        node_tags, _, _ = gmsh.model.mesh.getNodes()
        print(json.dumps({"out": args.out, "surface_elements": stats,
                          "nodes": len(node_tags),
                          "surface_size": args.surface,
                          "near_size": args.near,
                          "wake_size": args.wake}))
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()
