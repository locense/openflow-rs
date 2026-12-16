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
//! (2D centrifugal impeller: hub eye inlet, backward-curved blades
//! (Phase 8, `blade_outlet_angle_deg`, default 40 deg; 90 = radial) in a rotating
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
    /// Blade outlet angle beta2 [deg], measured from the tangential
    /// direction (impeller template, Phase 8): 90 = radial straight
    /// blade (Phase 5 geometry), 30-45 = backward-curved (default 40).
    /// The camber angle blends from a near-radial inlet angle to beta2
    /// at the tip (log-spiral family); values outside [10, 90] are
    /// rejected with a structured error.
    pub blade_outlet_angle_deg: Option<f64>,
    /// Backward-curved blades (impeller template, Phase 8): `true`
    /// (default) uses `blade_outlet_angle_deg` (default 40 deg);
    /// `false` forces radial straight blades (beta2 = 90 deg) unless
    /// an explicit angle is given.
    pub backward_curved: Option<bool>,
    /// Blade boundary-layer first-cell height (impeller template,
    /// Phase 10): when set, a Gmsh BoundaryLayer field refines
    /// anisotropically normal to the blade curves so the near-wall
    /// y+ is controllable at high Re. Default off (Phase 5-9 mesh).
    pub boundary_layer_first_height: Option<f64>,
    /// Boundary-layer normal growth ratio (default 1.2, range
    /// [1.0, 1.5]); only used with `boundary_layer_first_height`.
    pub boundary_layer_ratio: Option<f64>,
    /// Boundary-layer layer count (default 12, range [1, 40]); total
    /// thickness is the geometric sum of the layer heights.
    pub boundary_layer_layers: Option<u64>,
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
    if template == MeshTemplate::Impeller {
        validate_impeller_parameters(parameters)?;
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

/// Effective blade outlet angle [deg] for the impeller template:
/// explicit angle wins; `backward_curved=false` means radial (90);
/// otherwise the Phase 8 backward-curved default of 40 degrees.
pub fn effective_blade_outlet_angle_deg(parameters: &MeshParameters) -> f64 {
    if let Some(angle) = parameters.blade_outlet_angle_deg {
        angle
    } else if parameters.backward_curved == Some(false) {
        90.0
    } else {
        40.0
    }
}

/// Structured validation of impeller geometry parameters (Phase 8).
/// The embedded Gmsh script repeats these checks; validating in Rust
/// first gives a precise structured error before any subprocess runs.
pub fn validate_impeller_parameters(parameters: &MeshParameters) -> McpResult<()> {
    let ri = parameters.inner_radius.unwrap_or(0.35);
    let ro = parameters.outer_radius.unwrap_or(1.0);
    let r_tip = parameters.blade_tip_radius.unwrap_or(0.80);
    let r_int = parameters.rotor_radius.unwrap_or(0.85);
    let thickness = parameters.blade_thickness.unwrap_or(0.03);
    let blades = parameters.blades.unwrap_or(6);
    let beta2 = effective_blade_outlet_angle_deg(parameters);
    let invalid = |detail: String| McpError::InvalidConfig(format!("impeller: {detail}"));
    for (name, value) in [
        ("inner_radius", ri),
        ("outer_radius", ro),
        ("blade_tip_radius", r_tip),
        ("rotor_radius", r_int),
        ("blade_thickness", thickness),
        ("blade_outlet_angle_deg", beta2),
    ] {
        if !value.is_finite() {
            return Err(invalid(format!("{name} must be finite, got {value}")));
        }
    }
    if !(0.0 < ri && ri < r_tip && r_tip < r_int && r_int < ro) {
        return Err(invalid(format!(
            "need 0 < inner_radius ({ri}) < blade_tip_radius ({r_tip})              < rotor_radius ({r_int}) < outer_radius ({ro}); for a longer              vaneless diffuser set outer_radius in [1.5, 1.8]"
        )));
    }
    if !(1..=64).contains(&blades) {
        return Err(invalid(format!("blades must be in [1, 64], got {blades}")));
    }
    if thickness <= 0.0 {
        return Err(invalid(format!(
            "blade_thickness must be > 0, got {thickness}"
        )));
    }
    // Blade must fit inside one pitch at the eye (circumferential space).
    let pitch_at_eye = 2.0 * std::f64::consts::PI * ri / blades as f64;
    if thickness >= pitch_at_eye {
        return Err(invalid(format!(
            "blade_thickness {thickness} does not fit the blade pitch              {pitch_at_eye:.3} at the eye radius for {blades} blades"
        )));
    }
    if let Some(first_height) = parameters.boundary_layer_first_height {
        if !(first_height.is_finite() && first_height > 0.0) {
            return Err(invalid(format!(
                "boundary_layer_first_height must be finite and > 0, got {first_height}"
            )));
        }
        let ratio = parameters.boundary_layer_ratio.unwrap_or(1.2);
        if !(ratio.is_finite() && (1.0..=1.5).contains(&ratio)) {
            return Err(invalid(format!(
                "boundary_layer_ratio must be in [1.0, 1.5], got {ratio}"
            )));
        }
        let layers = parameters.boundary_layer_layers.unwrap_or(12);
        if !(1..=40).contains(&layers) {
            return Err(invalid(format!(
                "boundary_layer_layers must be in [1, 40], got {layers}"
            )));
        }
        let thickness_total = if ratio > 1.0 {
            first_height * (ratio.powi(layers as i32) - 1.0) / (ratio - 1.0)
        } else {
            first_height * layers as f64
        };
        // The layer stack must fit inside one blade pitch at the eye
        // (two blade sides share the passage) with margin.
        if 2.0 * thickness_total >= pitch_at_eye - thickness {
            return Err(invalid(format!(
                "boundary layer total thickness {thickness_total:.4} does not fit the blade passage at the eye (pitch {pitch_at_eye:.3}, blade thickness {thickness})"
            )));
        }
    }
    if !(10.0..=90.0).contains(&beta2) {
        return Err(invalid(format!(
            "blade_outlet_angle_deg must be in [10, 90] (90 = radial,              30-45 = backward-curved), got {beta2}"
        )));
    }
    Ok(())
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
    # Blade outlet angle beta2 [deg] from the tangential direction
    # (Phase 8): 90 = radial straight blade (Phase 5), 30-45 =
    # backward-curved (default 40; backward_curved=false forces 90
    # unless an explicit angle is given). A longer vaneless diffuser
    # is obtained with outer_radius in [1.5, 1.8].
    beta2 = P.get("blade_outlet_angle_deg")
    if beta2 is None:
        beta2 = 90.0 if P.get("backward_curved") is False else 40.0
    beta2 = float(beta2)
    if not (0.0 < ri < r_tip < r_int < ro) or blades < 1 or thickness <= 0.0:
        fail("mesh_generation_failed",
             "impeller needs 0 < inner_radius < blade_tip_radius < "
             "rotor_radius < outer_radius, blades >= 1, blade_thickness > 0")
    if not (10.0 <= beta2 <= 90.0):
        fail("mesh_generation_failed",
             "impeller blade_outlet_angle_deg must be in [10, 90], "
             "got %s" % beta2)
    if thickness >= 2.0 * math.pi * ri / blades:
        fail("mesh_generation_failed",
             "impeller blade_thickness does not fit the blade pitch "
             "at the eye radius")
    gmsh.model.add("impeller")
    occ = gmsh.model.occ
    rotor_disk = occ.addDisk(0, 0, 0, r_int, r_int)
    hub = occ.addDisk(0, 0, 0, ri, ri)

    def blade_surface(rotation):
        # Thickened camber line, log-spiral family: the local blade
        # angle beta(r) (from tangential) blends from a near-radial
        # inlet angle beta1 = max(75, beta2) to beta2 at the tip, with
        # r*dtheta/dr = -cot(beta) (backward lean, theta decreasing
        # outwards). beta2 = 90 gives beta == 90 everywhere: the
        # Phase 5 radial straight blade.
        beta1 = max(75.0, beta2)
        n = 25
        r_start = ri - 0.02
        radii = [r_start + (r_tip - r_start) * k / (n - 1) for k in range(n)]
        thetas = [0.0]
        for k in range(1, n):
            r_mid = 0.5 * (radii[k - 1] + radii[k])
            frac = min(1.0, max(0.0, math.log(max(r_mid, ri) / ri)
                                / math.log(r_tip / ri)))
            beta = math.radians(beta1 + (beta2 - beta1) * frac)
            dtheta = -math.log(radii[k] / radii[k - 1]) / math.tan(beta)
            thetas.append(thetas[-1] + dtheta)
        camber = [(r * math.cos(th), r * math.sin(th))
                  for r, th in zip(radii, thetas)]
        side_a, side_b = [], []
        for k in range(n):
            k0, k1 = max(k - 1, 0), min(k + 1, n - 1)
            tx = camber[k1][0] - camber[k0][0]
            ty = camber[k1][1] - camber[k0][1]
            norm = math.hypot(tx, ty)
            nx, ny = -ty / norm, tx / norm
            half = thickness / 2.0
            side_a.append((camber[k][0] + half * nx,
                           camber[k][1] + half * ny))
            side_b.append((camber[k][0] - half * nx,
                           camber[k][1] - half * ny))
        outline = side_a + side_b[::-1]
        cos_r, sin_r = math.cos(rotation), math.sin(rotation)
        point_tags = [
            occ.addPoint(x * cos_r - y * sin_r, x * sin_r + y * cos_r, 0)
            for x, y in outline
        ]
        line_tags = [
            occ.addLine(point_tags[k], point_tags[(k + 1) % len(point_tags)])
            for k in range(len(point_tags))
        ]
        wire = occ.addWire(line_tags, checkClosed=True)
        return occ.addPlaneSurface([wire])

    blade_surfaces = []
    for i in range(blades):
        blade = blade_surface(i * 2.0 * math.pi / blades)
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
    blade_curve_r = {}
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
            blade_curve_r[tag] = r_mean
    if (not inlet or not outlet or not blade_curves or not interface
            or not rotor_surfaces or not stator_surfaces):
        fail("mesh_generation_failed",
             "impeller classification failed (inlet/outlet/blades/interface/zones)")
    gmsh.model.addPhysicalGroup(1, inlet, name="inlet")
    gmsh.model.addPhysicalGroup(1, outlet, name="outlet")
    gmsh.model.addPhysicalGroup(1, blade_curves, name="blades")
    gmsh.model.addPhysicalGroup(2, rotor_surfaces, name="rotor")
    gmsh.model.addPhysicalGroup(2, stator_surfaces, name="stator")
    bl_first = P.get("boundary_layer_first_height")
    if bl_first is not None:
        # Anisotropic blade boundary-layer refinement (Phase 10):
        # Gmsh BoundaryLayer field on the blade curves; first-cell
        # normal height hwall_n, geometric growth ratio, total
        # thickness = geometric sum over the requested layers.
        bl_first = float(bl_first)
        bl_ratio = float(param("boundary_layer_ratio", 1.2))
        bl_layers = int(param("boundary_layer_layers", 12))
        if bl_ratio > 1.0:
            bl_thickness = bl_first * (bl_ratio ** bl_layers - 1.0) / (bl_ratio - 1.0)
        else:
            bl_thickness = bl_first * bl_layers
        field = gmsh.model.mesh.field.add("BoundaryLayer")
        # Exclude the blade-root segments next to the eye circle:
        # the boundary-layer fan at the sharp root/inlet corner
        # produces degenerate cells (measured max non-orthogonality
        # 89 deg / Sf.d <= 0 with them, 74 deg at the rotor/stator
        # interface without). The root strip keeps the background
        # size; its y+ is reported with the rest of the blade.
        bl_curves = [t for t in blade_curves if blade_curve_r[t] > ri + 0.05]
        gmsh.model.mesh.field.setNumbers(field, "CurvesList", bl_curves)
        gmsh.model.mesh.field.setNumber(field, "hwall_n", bl_first)
        gmsh.model.mesh.field.setNumber(field, "hfar", size)
        gmsh.model.mesh.field.setNumber(field, "thickness", bl_thickness)
        gmsh.model.mesh.field.setNumber(field, "ratio", bl_ratio)
        gmsh.model.mesh.field.setNumber(field, "Quads", 1)
        gmsh.model.mesh.field.setNumber(field, "AnisoMax", 1000.0)
        gmsh.model.mesh.field.setAsBoundaryLayer(field)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", bl_first * 0.5)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size * 1.25)
    else:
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
    fn impeller_angle_defaults_and_validation() {
        // Phase 8 default: backward-curved 40 deg; explicit 90 and
        // backward_curved=false both give the radial Phase 5 blade.
        assert_eq!(
            effective_blade_outlet_angle_deg(&MeshParameters::default()),
            40.0
        );
        let radial = MeshParameters {
            backward_curved: Some(false),
            ..MeshParameters::default()
        };
        assert_eq!(effective_blade_outlet_angle_deg(&radial), 90.0);
        let explicit = MeshParameters {
            blade_outlet_angle_deg: Some(90.0),
            backward_curved: Some(true),
            ..MeshParameters::default()
        };
        assert_eq!(effective_blade_outlet_angle_deg(&explicit), 90.0);
        // Valid backward-curved + long diffuser combination.
        let good = MeshParameters {
            blades: Some(6),
            blade_outlet_angle_deg: Some(35.0),
            outer_radius: Some(1.6),
            ..MeshParameters::default()
        };
        assert!(validate_impeller_parameters(&good).is_ok());
        // Illegal angle / radii ordering / thickness vs pitch.
        for bad in [
            MeshParameters {
                blade_outlet_angle_deg: Some(5.0),
                ..MeshParameters::default()
            },
            MeshParameters {
                blade_outlet_angle_deg: Some(120.0),
                ..MeshParameters::default()
            },
            MeshParameters {
                outer_radius: Some(0.8),
                ..MeshParameters::default()
            },
            MeshParameters {
                blades: Some(24),
                blade_thickness: Some(0.2),
                ..MeshParameters::default()
            },
        ] {
            assert!(
                matches!(
                    validate_impeller_parameters(&bad),
                    Err(McpError::InvalidConfig(_))
                ),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn impeller_boundary_layer_validation() {
        // Sensible high-Re blade layer stack is accepted.
        let good = MeshParameters {
            boundary_layer_first_height: Some(0.0016),
            boundary_layer_ratio: Some(1.2),
            boundary_layer_layers: Some(12),
            ..MeshParameters::default()
        };
        assert!(validate_impeller_parameters(&good).is_ok());
        for bad in [
            MeshParameters {
                boundary_layer_first_height: Some(-0.001),
                ..MeshParameters::default()
            },
            MeshParameters {
                boundary_layer_first_height: Some(0.001),
                boundary_layer_ratio: Some(2.0),
                ..MeshParameters::default()
            },
            MeshParameters {
                boundary_layer_first_height: Some(0.001),
                boundary_layer_layers: Some(100),
                ..MeshParameters::default()
            },
            // Stack thicker than the blade passage at the eye.
            MeshParameters {
                boundary_layer_first_height: Some(0.02),
                boundary_layer_ratio: Some(1.3),
                boundary_layer_layers: Some(20),
                ..MeshParameters::default()
            },
        ] {
            assert!(
                matches!(
                    validate_impeller_parameters(&bad),
                    Err(McpError::InvalidConfig(_))
                ),
                "{bad:?}"
            );
        }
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
