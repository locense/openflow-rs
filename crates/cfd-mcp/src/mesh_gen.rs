//! Mesh generation via a Python Gmsh subprocess.
//!
//! Meshing deliberately uses the Python `gmsh` package (not Rust bindings),
//! with a 180 s timeout and process-termination protection (see
//! [`crate::runner::run_python_script`]). Missing gmsh or `libGLU.so.1`
//! surfaces as a structured error with a remediation hint, never a raw
//! traceback.
//!
//! Templates: `channel` (structured Quad4), `backward_step` (1:2 sudden
//! expansion, Phase 2 geometry), `cylinder` (mirror half-domain by
//! default, Phase 2 geometry; `full_domain=true` gives the full domain
//! y in [-15D, 15D] for transient vortex shedding, Phase 4), `impeller`
//! (2D centrifugal impeller: hub eye inlet, radial blades in a rotating
//! `rotor` zone, stationary `stator` annulus to the outer outlet —
//! co-node MRF interface, Phase 5) and `custom_geo`
//! (user-supplied Gmsh `.geo` script text or path).

use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::{McpConfig, PYTHON_SUBPROCESS_TIMEOUT_SECONDS};
use crate::runner::run_python_script;
use crate::state::mesh_summary_json;
use crate::{McpError, McpResult};

/// Subprocess timeout for mesh generation [s].
pub const MESH_GEN_TIMEOUT_SECONDS: u64 = PYTHON_SUBPROCESS_TIMEOUT_SECONDS;

/// Built-in mesh templates plus user-supplied `.geo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MeshTemplate {
    /// Straight channel.
    Channel,
    /// Backward-facing step (1:2 sudden expansion).
    BackwardStep,
    /// Cylinder in cross-flow (mirror half-domain, or full domain with
    /// `full_domain=true`).
    Cylinder,
    /// 2D centrifugal impeller (rotor/stator MRF zones, Phase 5).
    Impeller,
    /// User-supplied Gmsh `.geo` script.
    CustomGeo,
}

impl MeshTemplate {
    /// Parse a template name as used by the `generate_mesh` tool.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "channel" => Some(Self::Channel),
            "backward_step" => Some(Self::BackwardStep),
            "cylinder" => Some(Self::Cylinder),
            "impeller" => Some(Self::Impeller),
            "custom_geo" => Some(Self::CustomGeo),
            _ => None,
        }
    }

    /// Snake-case template name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Channel => "channel",
            Self::BackwardStep => "backward_step",
            Self::Cylinder => "cylinder",
            Self::Impeller => "impeller",
            Self::CustomGeo => "custom_geo",
        }
    }
}

/// Optional per-template mesh parameters (all have validated defaults).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct MeshParameters {
    /// Channel length (channel template, default 4).
    pub length: Option<f64>,
    /// Channel height (channel template, default 1).
    pub height: Option<f64>,
    /// Cylinder diameter (cylinder template, default 1).
    pub diameter: Option<f64>,
    /// Surface mesh size at the cylinder / impeller characteristic size.
    pub surface_size: Option<f64>,
    /// Near-body mesh size (cylinder template).
    pub near_size: Option<f64>,
    /// Wake mesh size (cylinder template).
    pub wake_size: Option<f64>,
    /// Full-domain cylinder (y in [-15D, 15D], symmetry top/bottom) for
    /// transient vortex shedding; default mirror half-domain.
    pub full_domain: Option<bool>,
    /// Streamwise divisions (channel template, default 80).
    pub nx: Option<u64>,
    /// Cross-stream divisions (channel default 20; backward_step uses
    /// divisions per half-height, default 40).
    pub ny: Option<u64>,
    /// Resolution scale factor for backward_step divisions (default 1).
    pub resolution: Option<f64>,
    /// Blade count (impeller template, default 6).
    pub blades: Option<u64>,
    /// Hub (eye) radius (impeller template, default 0.35).
    pub inner_radius: Option<f64>,
    /// Outer casing radius (impeller template, default 1.0).
    pub outer_radius: Option<f64>,
    /// Blade thickness (impeller template, default 0.03).
    pub blade_thickness: Option<f64>,
    /// Blade tip radius (impeller template, default 0.80).
    pub blade_tip_radius: Option<f64>,
    /// Rotor/stator MRF interface radius (impeller template, default
    /// 0.85; must exceed the blade tip radius).
    pub rotor_radius: Option<f64>,
    /// Gmsh `.geo` script text (custom_geo template).
    pub geo_script: Option<String>,
    /// Path to an existing `.geo` file (custom_geo template).
    pub geo_path: Option<String>,
}

/// Parameters of the `generate_mesh` tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GenerateMeshParams {
    /// Template: channel / backward_step / cylinder / impeller / custom_geo.
    pub template: String,
    /// Explicit output `.msh` path (default: `<cases_dir>/_meshes/<mesh_id>/mesh.msh`).
    #[serde(default)]
    pub output_path: Option<String>,
    /// Per-template parameters.
    #[serde(default)]
    pub parameters: MeshParameters,
}

/// Structured error for an unusable Python gmsh installation (kept for
/// API compatibility; the subprocess helper produces the same shape).
pub fn gmsh_unavailable_error(python: &crate::config::PythonInterpreter, detail: &str) -> McpError {
    crate::runner::python_package_unavailable_error(python, "gmsh", detail)
}

/// Generate a mesh into `output_path` (blocking; run via spawn_blocking).
///
/// Returns the inspection summary of the generated mesh (parsed back
/// through `cfd-io`, so an unparseable mesh is a structured error, not a
/// silent success).
pub fn generate_mesh_blocking(
    config: &McpConfig,
    template: MeshTemplate,
    parameters: &MeshParameters,
    output_path: &Path,
) -> McpResult<Value> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| McpError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    let mut params_json = serde_json::to_value(parameters)
        .map_err(|e| McpError::InvalidConfig(format!("serialise mesh parameters: {e}")))?;
    if template == MeshTemplate::CustomGeo {
        match (&parameters.geo_script, &parameters.geo_path) {
            (Some(script), _) => {
                let geo_path = output_path.with_extension("geo");
                std::fs::write(&geo_path, script).map_err(|source| McpError::Fs {
                    path: geo_path.clone(),
                    source,
                })?;
                params_json["geo_path"] = json!(geo_path.display().to_string());
            }
            (None, Some(_)) => {}
            (None, None) => {
                return Err(McpError::InvalidConfig(
                    "custom_geo template needs parameters.geo_script or parameters.geo_path"
                        .to_owned(),
                ));
            }
        }
    }
    let config_json = json!({
        "template": template.name(),
        "parameters": params_json,
    });
    let args = vec![config_json.to_string(), output_path.display().to_string()];
    let stats = run_python_script(
        &config.python,
        "python gmsh",
        MESH_GEN_SCRIPT,
        &args,
        MESH_GEN_TIMEOUT_SECONDS,
    )?;
    let metadata = std::fs::metadata(output_path).map_err(|source| McpError::Fs {
        path: output_path.to_path_buf(),
        source,
    })?;
    if metadata.len() == 0 {
        return Err(McpError::ExternalToolFailed {
            tool: "python gmsh",
            detail: format!("generated mesh {} is empty", output_path.display()),
        });
    }
    // Validate by parsing through the real reader with default case BCs.
    let import = cfd_io::read_gmsh_msh(output_path, &cfd_core::CaseDefinition::default())?;
    let mut summary = mesh_summary_json(&import);
    summary["template"] = json!(template.name());
    summary["mesh_path"] = json!(output_path.display().to_string());
    summary["file_bytes"] = json!(metadata.len());
    summary["gmsh_stats"] = stats;
    Ok(summary)
}

/// Default output path for a generated mesh.
pub fn default_mesh_path(config: &McpConfig, mesh_id: &str) -> PathBuf {
    config.meshes_dir().join(mesh_id).join("mesh.msh")
}

/// Embedded Gmsh meshing script. Contract (see `runner::run_python_script`):
/// argv[1] = JSON config, argv[2] = output `.msh` path; one JSON object on
/// stdout; structured `{"error": ..., "detail": ...}` on stderr.
const MESH_GEN_SCRIPT: &str = r#"
import json
import math
import sys


def fail(code, detail):
    print(json.dumps({"error": code, "detail": str(detail)[:300]}), file=sys.stderr)
    raise SystemExit(2)


try:
    import gmsh
except Exception as err:
    fail("gmsh_import_failed", err)

CFG = json.loads(sys.argv[1])
OUT = sys.argv[2]
P = CFG.get("parameters") or {}


def param(name, default):
    value = P.get(name)
    return default if value is None else value


def mesh_stats():
    stats = {}
    for dim, name in [(1, "line2"), (2, "surface")]:
        types, tags, _ = gmsh.model.mesh.getElements(dim)
        stats[name] = {str(int(t)): len(tag) for t, tag in zip(types, tags)}
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    stats["nodes"] = len(node_tags)
    return stats


def channel():
    length = float(param("length", 4.0))
    height = float(param("height", 1.0))
    nx = int(param("nx", 80))
    ny = int(param("ny", 20))
    gmsh.model.add("channel")
    geo = gmsh.model.geo
    p1 = geo.addPoint(0, 0, 0)
    p2 = geo.addPoint(length, 0, 0)
    p3 = geo.addPoint(length, height, 0)
    p4 = geo.addPoint(0, height, 0)
    bottom = geo.addLine(p1, p2)
    outlet = geo.addLine(p2, p3)
    top = geo.addLine(p3, p4)
    inlet = geo.addLine(p4, p1)
    loop = geo.addCurveLoop([bottom, outlet, top, inlet])
    surface = geo.addPlaneSurface([loop])
    geo.synchronize()
    geo.mesh.setTransfiniteCurve(bottom, nx + 1)
    geo.mesh.setTransfiniteCurve(top, nx + 1)
    geo.mesh.setTransfiniteCurve(inlet, ny + 1)
    geo.mesh.setTransfiniteCurve(outlet, ny + 1)
    geo.mesh.setTransfiniteSurface(surface)
    geo.mesh.setRecombine(2, surface)
    geo.synchronize()
    gmsh.model.addPhysicalGroup(1, [inlet], name="inlet")
    gmsh.model.addPhysicalGroup(1, [outlet], name="outlet")
    gmsh.model.addPhysicalGroup(1, [bottom], name="bottom")
    gmsh.model.addPhysicalGroup(1, [top], name="top")
    gmsh.model.addPhysicalGroup(2, [surface], name="fluid")


def backward_step():
    ny_half = int(param("ny", 40))
    resolution = float(param("resolution", 1.0))
    gmsh.model.add("backward_step")
    geo = gmsh.model.geo
    xs = [-4.0, 0.0, 8.0, 30.0]
    ys = [0.0, 1.0, 2.0]
    point = {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if i == 0 and j == 0:
                continue
            point[(i, j)] = geo.addPoint(x, y, 0.0)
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
    surfaces = []
    for i, j in [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]:
        loop = geo.addCurveLoop(
            [hline[(i, j)], vline[(i + 1, j)], -hline[(i, j + 1)], -vline[(i, j)]]
        )
        surfaces.append(geo.addPlaneSurface([loop]))
    geo.synchronize()
    nx = [max(8, round(n * resolution)) for n in (64, 160, 60)]
    progression = [0.98, 1.008, 1.03]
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


def cylinder():
    diameter = float(param("diameter", 1.0))
    surface_size = float(param("surface_size", 0.014))
    near_size = float(param("near_size", 0.035))
    wake_size = float(param("wake_size", 0.07))
    full_domain = bool(param("full_domain", False))
    d = diameter
    gmsh.model.add("cylinder")
    geo = gmsh.model.geo
    x_in, x_out, y_top, radius = -15.0 * d, 35.0 * d, 15.0 * d, 0.5 * d
    y_bot = -15.0 * d if full_domain else 0.0
    centre = geo.addPoint(0.0, 0.0, 0.0)
    if full_domain:
        # Full domain for vortex shedding: blockage D/30, symmetry on the
        # far-field top/bottom, cylinder wall is the full circle.
        p_in_bot = geo.addPoint(x_in, y_bot, 0.0)
        p_out_bot = geo.addPoint(x_out, y_bot, 0.0)
        p_out_top = geo.addPoint(x_out, y_top, 0.0)
        p_in_top = geo.addPoint(x_in, y_top, 0.0)
        p_cyl_left = geo.addPoint(-radius, 0.0, 0.0)
        p_cyl_top = geo.addPoint(0.0, radius, 0.0)
        p_cyl_right = geo.addPoint(radius, 0.0, 0.0)
        p_cyl_bot = geo.addPoint(0.0, -radius, 0.0)
        bottom = geo.addLine(p_in_bot, p_out_bot)
        outlet = geo.addLine(p_out_bot, p_out_top)
        top = geo.addLine(p_out_top, p_in_top)
        inlet = geo.addLine(p_in_top, p_in_bot)
        arc_tl = geo.addCircleArc(p_cyl_left, centre, p_cyl_top)
        arc_tr = geo.addCircleArc(p_cyl_top, centre, p_cyl_right)
        arc_br = geo.addCircleArc(p_cyl_right, centre, p_cyl_bot)
        arc_bl = geo.addCircleArc(p_cyl_bot, centre, p_cyl_left)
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
        arcs = [arc_tl, arc_tr, arc_br, arc_bl]
    else:
        p_in_bot = geo.addPoint(x_in, 0.0, 0.0)
        p_cyl_left = geo.addPoint(-radius, 0.0, 0.0)
        p_cyl_top = geo.addPoint(0.0, radius, 0.0)
        p_cyl_right = geo.addPoint(radius, 0.0, 0.0)
        p_out_bot = geo.addPoint(x_out, 0.0, 0.0)
        p_out_top = geo.addPoint(x_out, y_top, 0.0)
        p_in_top = geo.addPoint(x_in, y_top, 0.0)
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
        arcs = [arc_left, arc_right]
    gmsh.model.addPhysicalGroup(2, [surface], name="fluid")
    field = gmsh.model.mesh.field
    dist = field.add("Distance")
    field.setNumbers(dist, "CurvesList", arcs)
    field.setNumber(dist, "Sampling", 400)
    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", dist)
    field.setNumber(threshold, "SizeMin", surface_size)
    field.setNumber(threshold, "SizeMax", 1.0 * d)
    field.setNumber(threshold, "DistMin", 0.03 * d)
    field.setNumber(threshold, "DistMax", 4.0 * d)
    wake = field.add("Box")
    field.setNumber(wake, "VIn", wake_size)
    field.setNumber(wake, "VOut", 0.9 * d)
    field.setNumber(wake, "XMin", -1.0 * d)
    field.setNumber(wake, "XMax", 9.0 * d)
    field.setNumber(wake, "YMin", -2.0 * d if full_domain else 0.0)
    field.setNumber(wake, "YMax", 2.0 * d)
    field.setNumber(wake, "Thickness", 1.5 * d)
    near = field.add("Box")
    field.setNumber(near, "VIn", near_size)
    field.setNumber(near, "VOut", 0.9 * d)
    field.setNumber(near, "XMin", -1.6 * d)
    field.setNumber(near, "XMax", 2.2 * d)
    field.setNumber(near, "YMin", -1.6 * d if full_domain else 0.0)
    field.setNumber(near, "YMax", 1.6 * d)
    field.setNumber(near, "Thickness", 0.8 * d)
    minimum = field.add("Min")
    field.setNumbers(minimum, "FieldsList", [threshold, wake, near])
    field.setAsBackgroundMesh(minimum)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)


def impeller():
    # 2D centrifugal impeller, two co-node MRF zones:
    #   rotor  : annulus inner_radius..rotor_radius with radial blades
    #            (inner_radius..blade_tip_radius), rotating zone
    #   stator : annulus rotor_radius..outer_radius, stationary
    # Patches: inlet (hub eye circle), outlet (outer circle),
    # blades (rotating wall). The rotor/stator interface circle is an
    # internal conformal interface (no physical group).
    blades = int(param("blades", 6))
    ri = float(param("inner_radius", 0.35))
    ro = float(param("outer_radius", 1.0))
    thickness = float(param("blade_thickness", 0.03))
    r_tip = float(param("blade_tip_radius", 0.80))
    r_int = float(param("rotor_radius", 0.85))
    size = float(param("surface_size", 0.03))
    if not (0.0 < ri < r_tip < r_int < ro) or blades < 1 or thickness <= 0.0:
        fail("mesh_generation_failed",
             "impeller needs 0 < inner_radius < blade_tip_radius < "
             "rotor_radius < outer_radius, blades >= 1, blade_thickness > 0")
    gmsh.model.add("impeller")
    occ = gmsh.model.occ
    rotor_disk = occ.addDisk(0, 0, 0, r_int, r_int)
    hub = occ.addDisk(0, 0, 0, ri, ri)
    blade_surfaces = []
    for i in range(blades):
        blade = occ.addRectangle(
            ri - 0.02, -thickness / 2.0, 0, r_tip - (ri - 0.02), thickness
        )
        occ.rotate([(2, blade)], 0, 0, 0, 0, 0, 1, i * 2.0 * math.pi / blades)
        blade_surfaces.append((2, blade))
    rotor, _ = occ.cut([(2, rotor_disk)], [(2, hub)] + blade_surfaces)
    stator_disk = occ.addDisk(0, 0, 0, ro, ro)
    inner = occ.addDisk(0, 0, 0, r_int, r_int)
    stator, _ = occ.cut([(2, stator_disk)], [(2, inner)])
    # Conformal (co-node) rotor/stator interface.
    occ.fragment(rotor, stator)
    occ.synchronize()
    rotor_surfaces, stator_surfaces = [], []
    for dim, tag in gmsh.model.getEntities(2):
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        extent = max(abs(xmin), abs(xmax), abs(ymin), abs(ymax))
        if extent < 0.5 * (r_int + ro):
            rotor_surfaces.append(tag)
        else:
            stator_surfaces.append(tag)
    inlet, outlet, blade_curves, interface = [], [], [], []
    for dim, tag in gmsh.model.getEntities(1):
        lo, hi = gmsh.model.getParametrizationBounds(dim, tag)
        pts = [
            gmsh.model.getValue(dim, tag, [lo[0] + (hi[0] - lo[0]) * k / 8.0])
            for k in range(9)
        ]
        radii = [math.hypot(p[0], p[1]) for p in pts]
        r_mean = sum(radii) / len(radii)
        r_span = max(radii) - min(radii)
        if r_span < 1e-6 and abs(r_mean - ro) < 1e-6:
            outlet.append(tag)
        elif r_span < 1e-6 and abs(r_mean - ri) < 1e-6:
            inlet.append(tag)
        elif r_span < 1e-6 and abs(r_mean - r_int) < 1e-6:
            interface.append(tag)
        else:
            blade_curves.append(tag)
    if (not inlet or not outlet or not blade_curves or not interface
            or not rotor_surfaces or not stator_surfaces):
        fail("mesh_generation_failed",
             "impeller classification failed (inlet/outlet/blades/interface/zones)")
    gmsh.model.addPhysicalGroup(1, inlet, name="inlet")
    gmsh.model.addPhysicalGroup(1, outlet, name="outlet")
    gmsh.model.addPhysicalGroup(1, blade_curves, name="blades")
    gmsh.model.addPhysicalGroup(2, rotor_surfaces, name="rotor")
    gmsh.model.addPhysicalGroup(2, stator_surfaces, name="stator")
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", size * 0.5)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size * 1.25)

def custom_geo():
    geo_path = P.get("geo_path")
    if not geo_path:
        fail("mesh_generation_failed", "custom_geo needs geo_path or geo_script")
    gmsh.open(geo_path)


def main():
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        template = CFG.get("template")
        builders = {
            "channel": channel,
            "backward_step": backward_step,
            "cylinder": cylinder,
            "impeller": impeller,
            "custom_geo": custom_geo,
        }
        if template not in builders:
            fail("mesh_generation_failed", "unknown template: %s" % template)
        builders[template]()
        gmsh.model.mesh.generate(2)
        gmsh.write(OUT)
        print(json.dumps(mesh_stats()))
    except SystemExit:
        raise
    except Exception as err:
        fail("mesh_generation_failed", err)
    finally:
        gmsh.finalize()


main()
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{PythonInterpreter, PythonSource};

    #[test]
    fn template_names_round_trip() {
        assert_eq!(
            MeshTemplate::from_name("backward_step"),
            Some(MeshTemplate::BackwardStep)
        );
        assert_eq!(MeshTemplate::from_name("nope"), None);
        assert_eq!(MeshTemplate::Impeller.name(), "impeller");
    }

    #[test]
    fn gmsh_error_is_structured_with_hint() {
        let python = PythonInterpreter {
            path: PathBuf::from(".venv/bin/python"),
            source: PythonSource::ProjectVenv,
        };
        let err = gmsh_unavailable_error(&python, "libGLU.so.1: cannot open shared object file");
        let text = err.to_string();
        assert!(text.contains("libglu1-mesa"), "{text}");
        assert!(text.contains("libGLU.so.1"), "{text}");
    }

    #[test]
    fn custom_geo_without_script_or_path_is_rejected() {
        let config = McpConfig {
            cases_dir: std::env::temp_dir().join("openflow-rs-meshgen-test"),
            python: PythonInterpreter {
                path: PathBuf::from("python3"),
                source: PythonSource::PathFallback,
            },
        };
        let result = generate_mesh_blocking(
            &config,
            MeshTemplate::CustomGeo,
            &MeshParameters::default(),
            &config.cases_dir.join("mesh.msh"),
        );
        assert!(matches!(result, Err(McpError::InvalidConfig(_))));
    }
}
