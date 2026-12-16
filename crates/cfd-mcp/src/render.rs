//! Headless rendering via matplotlib (Python subprocess, same environment
//! as Gmsh; no `plotters`).
//!
//! Conventions: pressure uses 1%-99% percentile clipping by default;
//! vorticity uses a symmetric `RdBu_r` scale with the clipping stated in
//! the caption; optional `xlim`/`ylim` zoom is supported. Field data is
//! exported from Rust as JSON (cell-centred values + triangulated cells)
//! and plotted with `tripcolor` / `streamplot` in the subprocess.
//! `force_history` (Cd/Cl time series) and `animation` (vorticity GIF
//! over stored snapshots, symmetric `RdBu_r` clipping) need transient
//! data and return a structured error for steady cases.

use std::path::{Path, PathBuf};

use cfd_core::gradient::{pressure_boundary_values, velocity_boundary_values, LsqGradient};
use cfd_core::mesh::UnstructuredMesh;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::{McpConfig, PYTHON_SUBPROCESS_TIMEOUT_SECONDS};
use crate::runner::run_python_script;
use crate::state::CaseRecord;
use crate::{McpError, McpResult};

/// Kinds of renderable output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RenderKind {
    /// Velocity magnitude field.
    Velocity,
    /// Pressure field (1%-99% percentile clipping).
    Pressure,
    /// Streamlines over velocity magnitude.
    Streamlines,
    /// Residual history.
    Residuals,
    /// Centreline profile.
    Centerline,
    /// Vorticity (symmetric RdBu_r clipping).
    Vorticity,
    /// Wall-force time history (transient cases).
    ForceHistory,
    /// Animated vorticity GIF over snapshots (transient cases).
    Animation,
    /// Pump performance curve Q-H-eta over several MRF cases (Phase 8;
    /// needs `case_ids`, not a single case).
    PerformanceCurve,
    /// Eddy-viscosity ratio mu_t/mu field (Phase 9 SST cases).
    Nut,
    /// Wall y+ diagnostic scatter (Phase 9 SST cases).
    Yplus,
}

impl RenderKind {
    /// Parse a render kind name as used by the `render_case_result` tool.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "velocity" => Some(Self::Velocity),
            "pressure" => Some(Self::Pressure),
            "streamlines" => Some(Self::Streamlines),
            "residuals" => Some(Self::Residuals),
            "centerline" => Some(Self::Centerline),
            "vorticity" => Some(Self::Vorticity),
            "force_history" => Some(Self::ForceHistory),
            "animation" => Some(Self::Animation),
            "performance_curve" => Some(Self::PerformanceCurve),
            "nut" => Some(Self::Nut),
            "yplus" => Some(Self::Yplus),
            _ => None,
        }
    }

    /// Snake-case kind name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Velocity => "velocity",
            Self::Pressure => "pressure",
            Self::Streamlines => "streamlines",
            Self::Residuals => "residuals",
            Self::Centerline => "centerline",
            Self::Vorticity => "vorticity",
            Self::ForceHistory => "force_history",
            Self::Animation => "animation",
            Self::PerformanceCurve => "performance_curve",
            Self::Nut => "nut",
            Self::Yplus => "yplus",
        }
    }
}

/// Colour-scale clipping options for a render.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClipOptions {
    /// Lower percentile in `[0, 100]`.
    pub lower_percentile: f64,
    /// Upper percentile in `[0, 100]`, greater than the lower one.
    pub upper_percentile: f64,
}

impl Default for ClipOptions {
    fn default() -> Self {
        Self {
            lower_percentile: 1.0,
            upper_percentile: 99.0,
        }
    }
}

impl ClipOptions {
    /// Validate percentile ordering/range.
    pub fn validate(&self) -> McpResult<()> {
        let valid = (0.0..=100.0).contains(&self.lower_percentile)
            && (0.0..=100.0).contains(&self.upper_percentile)
            && self.lower_percentile < self.upper_percentile;
        if valid {
            Ok(())
        } else {
            Err(McpError::InvalidConfig(format!(
                "clip percentiles must satisfy 0 <= lower < upper <= 100, got {} / {}",
                self.lower_percentile, self.upper_percentile
            )))
        }
    }
}

/// Parameters of the `render_case_result` tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RenderCaseParams {
    /// Case id with a completed result (all kinds except
    /// performance_curve, which uses `case_ids`).
    #[serde(default)]
    pub case_id: Option<String>,
    /// Case ids for performance_curve (Phase 8 pump Q-H-eta curve over
    /// completed MRF cases, e.g. one run_parameter_sweep batch).
    #[serde(default)]
    pub case_ids: Option<Vec<String>>,
    /// velocity / pressure / streamlines / residuals / centerline /
    /// vorticity / force_history / animation / performance_curve /
    /// nut (mu_t/mu, SST) / yplus (wall y+ diagnostic, SST).
    pub kind: String,
    /// Explicit output path (default `<case work_dir>/render_<kind>.png`,
    /// or `.gif` for animation).
    #[serde(default)]
    pub output_path: Option<String>,
    /// Optional x-axis limits `[min, max]` for local zoom.
    #[serde(default)]
    pub xlim: Option<[f64; 2]>,
    /// Optional y-axis limits `[min, max]` for local zoom.
    #[serde(default)]
    pub ylim: Option<[f64; 2]>,
    /// Lower clip percentile (default 1).
    #[serde(default)]
    pub clip_lower_percentile: Option<f64>,
    /// Upper clip percentile (default 99).
    #[serde(default)]
    pub clip_upper_percentile: Option<f64>,
    /// Centreline fixed coordinate (centerline kind; default domain mid).
    #[serde(default)]
    pub centerline_position: Option<f64>,
}

/// Cell-centred gradients of (u, v, p).
type FieldGradients = (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 2]>);

/// Cell-centred field gradients (extended-stencil LSQ) for u, v, p.
fn field_gradients(
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
) -> McpResult<FieldGradients> {
    let lsq = LsqGradient::new(mesh)?;
    let n = mesh.n_cells();
    let mut boundary = vec![0.0; mesh.n_faces()];
    let mut grad_u = vec![[0.0; 2]; n];
    let mut grad_v = vec![[0.0; 2]; n];
    let mut grad_p = vec![[0.0; 2]; n];
    velocity_boundary_values(mesh, 0, u, &mut boundary);
    lsq.compute(u, &boundary, &mut grad_u);
    velocity_boundary_values(mesh, 1, v, &mut boundary);
    lsq.compute(v, &boundary, &mut grad_v);
    pressure_boundary_values(mesh, p, &mut boundary);
    lsq.compute(p, &boundary, &mut grad_p);
    Ok((grad_u, grad_v, grad_p))
}

/// Sample `u`, `v`, `p` at points by nearest-cell LSQ reconstruction
/// (`phi(x) = phi_P + grad_P . (x - x_P)`).
pub fn sample_field(
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    points: &[[f64; 2]],
) -> McpResult<Vec<Value>> {
    let (grad_u, grad_v, grad_p) = field_gradients(mesh, u, v, p)?;
    let centres = mesh.cell_centres();
    let mut samples = Vec::with_capacity(points.len());
    for point in points {
        let mut best = 0_usize;
        let mut best_dist2 = f64::INFINITY;
        for (i, centre) in centres.iter().enumerate() {
            let dx = point[0] - centre[0];
            let dy = point[1] - centre[1];
            let dist2 = dx * dx + dy * dy;
            if dist2 < best_dist2 {
                best_dist2 = dist2;
                best = i;
            }
        }
        let dx = point[0] - centres[best][0];
        let dy = point[1] - centres[best][1];
        let su = u[best] + grad_u[best][0] * dx + grad_u[best][1] * dy;
        let sv = v[best] + grad_v[best][0] * dx + grad_v[best][1] * dy;
        let sp = p[best] + grad_p[best][0] * dx + grad_p[best][1] * dy;
        samples.push(json!({
            "x": point[0],
            "y": point[1],
            "u": su,
            "v": sv,
            "p": sp,
            "velocity_magnitude": (su * su + sv * sv).sqrt(),
            "nearest_cell": best,
            "nearest_cell_distance": best_dist2.sqrt(),
        }));
    }
    Ok(samples)
}

/// Cell vorticity `omega_z = dv/dx - du/dy` from LSQ gradients.
pub fn cell_vorticity(
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
) -> McpResult<Vec<f64>> {
    let (grad_u, grad_v, _) = field_gradients(mesh, u, v, p)?;
    Ok((0..mesh.n_cells())
        .map(|i| grad_v[i][0] - grad_u[i][1])
        .collect())
}

fn validate_limits(name: &str, limits: Option<[f64; 2]>) -> McpResult<()> {
    match limits {
        Some([lo, hi]) if !(lo.is_finite() && hi.is_finite() && hi > lo) => Err(
            McpError::InvalidConfig(format!("{name} must satisfy min < max, got [{lo}, {hi}]")),
        ),
        _ => Ok(()),
    }
}

/// Render a completed case via matplotlib (blocking): PNG, or GIF for
/// the animation kind.
pub fn render_case_blocking(
    config: &McpConfig,
    record: &CaseRecord,
    params: &RenderCaseParams,
) -> McpResult<Value> {
    let kind = RenderKind::from_name(&params.kind).ok_or_else(|| {
        McpError::InvalidConfig(format!(
            "unknown render kind `{}` (velocity/pressure/streamlines/residuals/centerline/vorticity/force_history/animation/performance_curve/nut/yplus)",
            params.kind
        ))
    })?;
    validate_limits("xlim", params.xlim)?;
    validate_limits("ylim", params.ylim)?;
    let clip = ClipOptions {
        lower_percentile: params.clip_lower_percentile.unwrap_or(1.0),
        upper_percentile: params.clip_upper_percentile.unwrap_or(99.0),
    };
    clip.validate()?;

    let data = record.completed_result()?;
    let mesh = &data.import.mesh;
    let result = &data.result;

    let output_path: PathBuf = match &params.output_path {
        Some(path) => PathBuf::from(path),
        None => record.work_dir.join(format!(
            "render_{}.{}",
            kind.name(),
            if kind == RenderKind::Animation {
                "gif"
            } else {
                "png"
            }
        )),
    };
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| McpError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }

    // Triangulate cells (quads split on the 0-2 diagonal) for tripcolor.
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut triangle_cell: Vec<usize> = Vec::new();
    for (i, cell) in mesh.cells().iter().enumerate() {
        match cell.len() {
            3 => {
                triangles.push([cell[0], cell[1], cell[2]]);
                triangle_cell.push(i);
            }
            4 => {
                triangles.push([cell[0], cell[1], cell[2]]);
                triangle_cell.push(i);
                triangles.push([cell[0], cell[2], cell[3]]);
                triangle_cell.push(i);
            }
            other => {
                return Err(McpError::InvalidConfig(format!(
                    "cell with {other} nodes cannot be rendered (Tri3/Quad4 only)"
                )));
            }
        }
    }

    let mut bounds_min = [f64::INFINITY; 2];
    let mut bounds_max = [f64::NEG_INFINITY; 2];
    for node in mesh.nodes() {
        for axis in 0..2 {
            bounds_min[axis] = bounds_min[axis].min(node[axis]);
            bounds_max[axis] = bounds_max[axis].max(node[axis]);
        }
    }

    let mut payload = json!({
        "kind": kind.name(),
        "title": format!("{} — {}", record.definition.name, kind.name()),
        "output_path": output_path.display().to_string(),
        "xlim": params.xlim,
        "ylim": params.ylim,
        "clip_lower_percentile": clip.lower_percentile,
        "clip_upper_percentile": clip.upper_percentile,
        "bounds": {"min": bounds_min, "max": bounds_max},
    });
    match kind {
        RenderKind::ForceHistory => {
            let transient = data.transient.as_ref().ok_or_else(|| {
                McpError::InvalidConfig(
                    "force_history render needs a transient case with recorded force history"
                        .to_owned(),
                )
            })?;
            if transient.force_history.is_empty() {
                return Err(McpError::InvalidConfig(
                    "force_history render: case recorded no force history (no wall patch)"
                        .to_owned(),
                ));
            }
            payload["force_patch"] = json!(transient.force_patch);
            payload["force_history"] = json!(transient
                .force_history
                .iter()
                .map(|sample| json!({
                    "step": sample.step,
                    "time": sample.time,
                    "fx": sample.fx,
                    "fy": sample.fy,
                    "cd": sample.cd,
                    "cl": sample.cl,
                }))
                .collect::<Vec<_>>());
        }
        RenderKind::Animation => {
            let transient = data.transient.as_ref().ok_or_else(|| {
                McpError::InvalidConfig(
                    "animation render needs a transient case with snapshots                      (set snapshot_interval on the case)"
                        .to_owned(),
                )
            })?;
            if transient.snapshots.len() < 2 {
                return Err(McpError::InvalidConfig(format!(
                    "animation render needs at least 2 snapshots, case has {}                      (set a smaller snapshot_interval)",
                    transient.snapshots.len()
                )));
            }
            payload["nodes"] = json!(mesh.nodes());
            payload["triangles"] = json!(triangles);
            payload["triangle_cell"] = json!(triangle_cell);
            let mut frames = Vec::with_capacity(transient.snapshots.len());
            for snapshot in &transient.snapshots {
                frames.push(json!({
                    "step": snapshot.step,
                    "time": snapshot.time,
                    "vorticity": cell_vorticity(mesh, &snapshot.u, &snapshot.v, &snapshot.p)?,
                }));
            }
            payload["frames"] = json!(frames);
        }
        RenderKind::Residuals => {
            payload["residual_xlabel"] = json!(if data.transient.is_some() {
                "time step"
            } else {
                "outer iteration"
            });
            payload["residuals"] = json!(result
                .residual_history
                .iter()
                .map(|r| json!({
                    "iteration": r.iteration,
                    "continuity": r.continuity,
                    "momentum_u": r.momentum_u,
                    "momentum_v": r.momentum_v,
                    "overall": r.overall,
                }))
                .collect::<Vec<_>>());
        }
        RenderKind::Centerline => {
            let y = params
                .centerline_position
                .unwrap_or(0.5 * (bounds_min[1] + bounds_max[1]));
            let (x_lo, x_hi) = match params.xlim {
                Some([lo, hi]) => (lo, hi),
                None => (bounds_min[0], bounds_max[0]),
            };
            let n = 200_usize;
            let points: Vec<[f64; 2]> = (0..n)
                .map(|i| [x_lo + (x_hi - x_lo) * i as f64 / (n - 1) as f64, y])
                .collect();
            payload["centerline"] = json!({
                "position": y,
                "samples": sample_field(mesh, &result.u, &result.v, &result.p, &points)?,
            });
        }
        RenderKind::Yplus => {
            let turbulence = result.turbulence.as_ref().ok_or_else(|| {
                McpError::InvalidConfig(
                    "yplus render needs a k_omega_sst case (laminar case has no y+)".to_owned(),
                )
            })?;
            let mut centres = Vec::new();
            let mut values = Vec::new();
            for (fi, face) in mesh.faces().iter().enumerate() {
                if face.patch.is_some() && turbulence.wall_yplus[fi] > 0.0 {
                    centres.push(face.centre);
                    values.push(turbulence.wall_yplus[fi]);
                }
            }
            payload["wall_centres"] = json!(centres);
            payload["wall_yplus"] = json!(values);
            payload["yplus_stats"] = json!({
                "faces": turbulence.yplus.faces,
                "min": turbulence.yplus.min,
                "mean": turbulence.yplus.mean,
                "max": turbulence.yplus.max,
            });
        }
        _ => {
            payload["nodes"] = json!(mesh.nodes());
            payload["triangles"] = json!(triangles);
            payload["triangle_cell"] = json!(triangle_cell);
            payload["cell_centres"] = json!(mesh.cell_centres());
            payload["u"] = json!(result.u);
            payload["v"] = json!(result.v);
            payload["p"] = json!(result.p);
            if kind == RenderKind::Vorticity {
                payload["vorticity"] =
                    json!(cell_vorticity(mesh, &result.u, &result.v, &result.p)?);
            }
            if kind == RenderKind::Nut {
                let turbulence = result.turbulence.as_ref().ok_or_else(|| {
                    McpError::InvalidConfig(
                        "nut render needs a k_omega_sst case (laminar case has no eddy viscosity)"
                            .to_owned(),
                    )
                })?;
                let ratio = record.definition.density / record.definition.dynamic_viscosity;
                payload["nut_ratio"] =
                    json!(turbulence.nut.iter().map(|n| n * ratio).collect::<Vec<_>>());
                payload["nut_ratio_max"] = json!(turbulence.nut_ratio_max);
                payload["nut_ratio_mean"] = json!(turbulence.nut_ratio_mean);
            }
        }
    }

    let data_path = record
        .work_dir
        .join(format!("render_data_{}.json", kind.name()));
    let payload_text = serde_json::to_string(&payload)
        .map_err(|e| McpError::InvalidConfig(format!("serialise render data: {e}")))?;
    std::fs::write(&data_path, payload_text).map_err(|source| McpError::Fs {
        path: data_path.clone(),
        source,
    })?;

    let stats = run_python_script(
        &config.python,
        "python matplotlib",
        RENDER_SCRIPT,
        &[data_path.display().to_string()],
        PYTHON_SUBPROCESS_TIMEOUT_SECONDS,
    )?;
    let metadata = std::fs::metadata(&output_path).map_err(|source| McpError::Fs {
        path: output_path.clone(),
        source,
    })?;
    if metadata.len() == 0 {
        return Err(McpError::ExternalToolFailed {
            tool: "python matplotlib",
            detail: format!("rendered image {} is empty", output_path.display()),
        });
    }
    Ok(json!({
        "case_id": record.id,
        "kind": kind.name(),
        "output_path": output_path.display().to_string(),
        "file_bytes": metadata.len(),
        "width_px": stats.get("width_px"),
        "height_px": stats.get("height_px"),
        "clip": stats.get("clip"),
        "frames": stats.get("frames"),
        "xlim": params.xlim,
        "ylim": params.ylim,
    }))
}

/// Assemble pump performance points from completed MRF cases
/// (Phase 8): one point per case with flow rate Q, total-pressure
/// rise, shaft power and efficiency (compare_cases conventions),
/// sorted by Q, plus the best-efficiency point (BEP, max eta).
/// Cases without pump metrics are a structured error, never skipped
/// silently.
pub fn performance_points(records: &[CaseRecord]) -> McpResult<(Vec<Value>, Value)> {
    if records.len() < 2 {
        return Err(McpError::InvalidConfig(
            "performance_curve needs at least 2 completed MRF cases in case_ids".to_owned(),
        ));
    }
    let mut points = Vec::with_capacity(records.len());
    for record in records {
        let row = crate::state::compare_row(record, None, 1.0);
        let get = |key: &str| row.get(key).and_then(Value::as_f64);
        let (Some(q), Some(delta_p), Some(power), Some(eta)) = (
            get("flow_rate_q"),
            get("delta_p_total"),
            get("shaft_power"),
            get("efficiency"),
        ) else {
            return Err(McpError::InvalidConfig(format!(
                "performance_curve: case {} (state {}) has no pump metrics                  (needs a completed MRF case with rotating_wall_patches)",
                record.id, record.state
            )));
        };
        points.push(json!({
            "case_id": record.id,
            "name": record.definition.name,
            "flow_rate_q": q,
            "delta_p_total": delta_p,
            "shaft_power": power,
            "efficiency": eta,
            "torque_z": row["torque_z"],
            "final_residual": row["final_residual"],
            "mass_relative_imbalance": row["mass_relative_imbalance"],
            "outlet_backflow_fraction": row["outlet_backflow_fraction"],
        }));
    }
    points.sort_by(|a, b| {
        a["flow_rate_q"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&b["flow_rate_q"].as_f64().unwrap_or(0.0))
    });
    let bep = points
        .iter()
        .max_by(|a, b| {
            a["efficiency"]
                .as_f64()
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&b["efficiency"].as_f64().unwrap_or(f64::NEG_INFINITY))
        })
        .cloned()
        .unwrap_or(Value::Null);
    Ok((points, bep))
}

/// Render the dual-axis pump performance curve (Phase 8):
/// delta_p_total(Q) and shaft power P(Q) on the left axis,
/// efficiency eta(Q) on the right axis, BEP marked. Data comes from
/// real completed cases (compare_cases pump conventions).
pub fn render_performance_curve_blocking(
    config: &McpConfig,
    records: &[CaseRecord],
    params: &RenderCaseParams,
) -> McpResult<Value> {
    let (points, bep) = performance_points(records)?;
    let output_path: PathBuf = match &params.output_path {
        Some(path) => PathBuf::from(path),
        None => records[0].work_dir.join("render_performance_curve.png"),
    };
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| McpError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    let payload = json!({
        "kind": "performance_curve",
        "title": "Pump performance curve Q-H-eta",
        "output_path": output_path.display().to_string(),
        "points": points,
        "bep": bep,
        "xlim": params.xlim,
        "ylim": params.ylim,
    });
    let data_path = records[0]
        .work_dir
        .join("render_data_performance_curve.json");
    if let Some(parent) = data_path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| McpError::Fs {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    std::fs::write(
        &data_path,
        serde_json::to_string(&payload)
            .map_err(|e| McpError::InvalidConfig(format!("serialise render data: {e}")))?,
    )
    .map_err(|source| McpError::Fs {
        path: data_path.clone(),
        source,
    })?;
    let stats = run_python_script(
        &config.python,
        "python matplotlib",
        RENDER_SCRIPT,
        &[data_path.display().to_string()],
        PYTHON_SUBPROCESS_TIMEOUT_SECONDS,
    )?;
    let metadata = std::fs::metadata(&output_path).map_err(|source| McpError::Fs {
        path: output_path.clone(),
        source,
    })?;
    if metadata.len() == 0 {
        return Err(McpError::ExternalToolFailed {
            tool: "python matplotlib",
            detail: format!("rendered image {} is empty", output_path.display()),
        });
    }
    Ok(json!({
        "case_ids": records.iter().map(|r| r.id.clone()).collect::<Vec<_>>(),
        "kind": "performance_curve",
        "output_path": output_path.display().to_string(),
        "file_bytes": metadata.len(),
        "width_px": stats.get("width_px"),
        "height_px": stats.get("height_px"),
        "points": payload["points"],
        "bep": payload["bep"],
    }))
}

/// Default render output path helper (for tests/docs).
pub fn default_render_path(work_dir: &Path, kind: RenderKind) -> PathBuf {
    work_dir.join(format!(
        "render_{}.{}",
        kind.name(),
        if kind == RenderKind::Animation {
            "gif"
        } else {
            "png"
        }
    ))
}

/// Embedded matplotlib script. Contract: argv[1] = render-data JSON path;
/// one JSON object on stdout; structured error JSON on stderr.
const RENDER_SCRIPT: &str = r#"
import json
import sys


def fail(code, detail):
    print(json.dumps({"error": code, "detail": str(detail)[:300]}), file=sys.stderr)
    raise SystemExit(2)


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    import numpy as np
except Exception as err:
    fail("matplotlib_import_failed", err)


def render_animation(data):
    """Vorticity GIF over snapshots: symmetric RdBu_r clip across frames."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    nodes = np.array(data["nodes"], dtype=float)
    triangles = np.array(data["triangles"], dtype=int)
    tri_cell = np.array(data["triangle_cell"], dtype=int)
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    frames = data["frames"]
    hi_pct = float(data["clip_upper_percentile"])
    all_values = np.concatenate(
        [np.abs(np.array(frame["vorticity"], dtype=float)) for frame in frames]
    )
    bound = float(np.percentile(all_values, hi_pct))
    if bound <= 0.0:
        bound = 1.0
    fig, ax = plt.subplots(figsize=(10, 6), dpi=110)
    first = np.array(frames[0]["vorticity"], dtype=float)[tri_cell]
    plot = ax.tripcolor(
        triang, facecolors=first, cmap="RdBu_r", vmin=-bound, vmax=bound,
        shading="flat",
    )
    fig.colorbar(
        plot, ax=ax,
        label="vorticity omega_z (symmetric clip +/-%g, %.0f%% percentile)"
        % (bound, hi_pct),
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    if data.get("xlim"):
        ax.set_xlim(data["xlim"])
    if data.get("ylim"):
        ax.set_ylim(data["ylim"])
    title = ax.set_title(
        "%s t = %g" % (data["title"], frames[0]["time"])
    )
    fig.tight_layout()

    def update(index):
        values = np.array(frames[index]["vorticity"], dtype=float)[tri_cell]
        plot.set_array(values)
        title.set_text("%s t = %g" % (data["title"], frames[index]["time"]))
        return plot, title

    animation = FuncAnimation(
        fig, update, frames=len(frames), interval=120, blit=False
    )
    animation.save(data["output_path"], writer=PillowWriter(fps=8))
    width, height = fig.canvas.get_width_height()
    print(json.dumps({
        "width_px": int(width), "height_px": int(height),
        "frames": len(frames),
        "clip": {"vmin": -bound, "vmax": bound, "symmetric": True,
                 "upper_percentile": hi_pct},
    }))



def main():
    with open(sys.argv[1]) as handle:
        data = json.load(handle)
    kind = data["kind"]
    if kind == "animation":
        render_animation(data)
        return
    if kind == "performance_curve":
        points = data["points"]
        bep = data["bep"]
        q = [pt["flow_rate_q"] for pt in points]
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
        ax.plot(q, [pt["delta_p_total"] for pt in points], "o-",
                color="tab:blue", label="delta_p_total(Q)")
        ax.plot(q, [pt["shaft_power"] for pt in points], "s--",
                color="tab:orange", label="shaft power P(Q)")
        ax.set_xlabel("flow rate Q")
        ax.set_ylabel("delta_p_total / shaft power P")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(q, [pt["efficiency"] for pt in points], "^-",
                 color="tab:green", label="efficiency eta(Q)")
        ax2.set_ylabel("efficiency eta")
        ax2.axvline(bep["flow_rate_q"], color="tab:green",
                    linestyle=":", alpha=0.7)
        ax2.plot([bep["flow_rate_q"]], [bep["efficiency"]], "*",
                 color="tab:green", markersize=18)
        ax2.annotate(
            "BEP Q=%.3f eta=%.3f dP=%.3f" % (
                bep["flow_rate_q"], bep["efficiency"], bep["delta_p_total"]),
            xy=(bep["flow_rate_q"], bep["efficiency"]),
            xytext=(8, -18), textcoords="offset points", fontsize=9)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best")
        ax.set_title(data["title"])
        if data.get("xlim"):
            ax.set_xlim(data["xlim"])
        fig.tight_layout()
        fig.savefig(data["output_path"])
        width, height = fig.canvas.get_width_height()
        print(json.dumps({"width_px": int(width), "height_px": int(height),
                          "clip": None}))
        return
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    clip_info = None
    if kind == "force_history":
        history = data["force_history"]
        times = [sample["time"] for sample in history]
        ax.plot(times, [sample["cd"] for sample in history], label="Cd")
        ax.plot(times, [sample["cl"] for sample in history], label="Cl")
        ax.axhline(0.0, color="k", linewidth=0.8)
        ax.set_xlabel("time")
        ax.set_ylabel("force coefficient")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title("%s (patch %s)" % (data["title"], data.get("force_patch")))
    elif kind == "residuals":
        history = data["residuals"]
        iterations = [r["iteration"] for r in history]
        for key in ("continuity", "momentum_u", "momentum_v", "overall"):
            ax.semilogy(iterations, [max(r[key], 1e-16) for r in history], label=key)
        ax.set_xlabel(data.get("residual_xlabel", "outer iteration"))
        ax.set_ylabel("normalised residual")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    elif kind == "yplus":
        centres = np.array(data["wall_centres"], dtype=float)
        values = np.array(data["wall_yplus"], dtype=float)
        stats = data["yplus_stats"]
        scatter = ax.scatter(centres[:, 0], centres[:, 1], c=values, s=14,
                             cmap="viridis", norm=matplotlib.colors.LogNorm(
                                 vmin=max(values.min(), 1e-3),
                                 vmax=max(values.max(), 1e-2)))
        fig.colorbar(scatter, ax=ax, label="wall y+ (log scale)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("%s (y+ min %.3g mean %.3g max %.3g, %d faces)" % (
            data["title"], stats["min"], stats["mean"], stats["max"],
            stats["faces"]))
    elif kind == "centerline":
        samples = data["centerline"]["samples"]
        ax.plot([s["x"] for s in samples], [s["u"] for s in samples], label="u")
        ax.plot([s["x"] for s in samples], [s["v"] for s in samples], label="v")
        ax.axhline(0.0, color="k", linewidth=0.8)
        ax.set_xlabel("x")
        ax.set_ylabel("velocity")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title("%s (y = %g)" % (data["title"], data["centerline"]["position"]))
    else:
        nodes = np.array(data["nodes"], dtype=float)
        triangles = np.array(data["triangles"], dtype=int)
        tri_cell = np.array(data["triangle_cell"], dtype=int)
        centres = np.array(data["cell_centres"], dtype=float)
        u = np.array(data["u"], dtype=float)
        v = np.array(data["v"], dtype=float)
        p = np.array(data["p"], dtype=float)
        triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
        lo_pct = float(data["clip_lower_percentile"])
        hi_pct = float(data["clip_upper_percentile"])
        if kind == "pressure":
            values = p
            vmin, vmax = np.percentile(values, [lo_pct, hi_pct])
            cmap = "viridis"
            label = "pressure (clipped %.0f%%-%.0f%% percentile)" % (lo_pct, hi_pct)
            clip_info = {"vmin": float(vmin), "vmax": float(vmax),
                         "lower_percentile": lo_pct, "upper_percentile": hi_pct}
        elif kind == "nut":
            values = np.array(data["nut_ratio"], dtype=float)
            vmin = 0.0
            vmax = float(np.percentile(values, hi_pct))
            cmap = "viridis"
            label = ("eddy viscosity ratio mu_t/mu (clipped %.0f%% percentile, "
                     "max %.4g mean %.4g)") % (
                         hi_pct, data["nut_ratio_max"], data["nut_ratio_mean"])
            clip_info = {"vmin": vmin, "vmax": vmax, "upper_percentile": hi_pct}
        elif kind == "vorticity":
            values = np.array(data["vorticity"], dtype=float)
            bound = float(np.percentile(np.abs(values), hi_pct))
            vmin, vmax = -bound, bound
            cmap = "RdBu_r"
            label = "vorticity omega_z (symmetric clip +/-%g, %.0f%% percentile)" % (bound, hi_pct)
            clip_info = {"vmin": vmin, "vmax": vmax, "symmetric": True,
                         "upper_percentile": hi_pct}
        else:
            values = np.hypot(u, v)
            vmin, vmax = float(values.min()), float(np.percentile(values, hi_pct))
            cmap = "viridis"
            label = "velocity magnitude"
            clip_info = {"vmin": vmin, "vmax": vmax, "upper_percentile": hi_pct}
        face_values = values[tri_cell]
        mesh_plot = ax.tripcolor(
            triang, facecolors=face_values, cmap=cmap, vmin=vmin, vmax=vmax,
            shading="flat",
        )
        fig.colorbar(mesh_plot, ax=ax, label=label)
        if kind == "streamlines":
            # Interpolate cell-centred velocity onto a regular grid.
            bounds = data["bounds"]
            x_lo, x_hi = (data["xlim"] or [bounds["min"][0], bounds["max"][0]])
            y_lo, y_hi = (data["ylim"] or [bounds["min"][1], bounds["max"][1]])
            grid_x = np.linspace(x_lo, x_hi, 160)
            grid_y = np.linspace(y_lo, y_hi, 100)
            centre_tri = mtri.Triangulation(centres[:, 0], centres[:, 1])
            interp_u = mtri.LinearTriInterpolator(centre_tri, u)
            interp_v = mtri.LinearTriInterpolator(centre_tri, v)
            mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
            grid_u = np.ma.filled(interp_u(mesh_x, mesh_y), 0.0)
            grid_v = np.ma.filled(interp_v(mesh_x, mesh_y), 0.0)
            ax.streamplot(grid_x, grid_y, grid_u, grid_v,
                          color="white", linewidth=0.6, density=1.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
    if kind not in ("residuals", "centerline", "force_history", "yplus"):
        ax.set_title(data["title"])
    elif kind == "residuals":
        ax.set_title(data["title"])
    if data.get("xlim"):
        ax.set_xlim(data["xlim"])
    if data.get("ylim"):
        ax.set_ylim(data["ylim"])
    fig.tight_layout()
    fig.savefig(data["output_path"])
    width, height = fig.canvas.get_width_height()
    print(json.dumps({"width_px": int(width), "height_px": int(height),
                      "clip": clip_info}))


try:
    main()
except SystemExit:
    raise
except Exception as err:
    fail("render_failed", err)
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_clip_is_1_to_99_percentile() -> McpResult<()> {
        let clip = ClipOptions::default();
        assert_eq!(clip.lower_percentile, 1.0);
        assert_eq!(clip.upper_percentile, 99.0);
        clip.validate()
    }

    #[test]
    fn inverted_clip_is_rejected() {
        let clip = ClipOptions {
            lower_percentile: 99.0,
            upper_percentile: 1.0,
        };
        assert!(clip.validate().is_err());
    }

    #[test]
    fn render_kind_names_round_trip() {
        assert_eq!(
            RenderKind::from_name("vorticity"),
            Some(RenderKind::Vorticity)
        );
        assert_eq!(RenderKind::from_name("bogus"), None);
        assert_eq!(RenderKind::ForceHistory.name(), "force_history");
        assert_eq!(
            RenderKind::from_name("performance_curve"),
            Some(RenderKind::PerformanceCurve)
        );
    }

    #[test]
    fn performance_points_rejects_too_few_cases() {
        assert!(performance_points(&[]).is_err());
    }

    #[test]
    fn sample_field_reconstructs_linear_field() -> McpResult<()> {
        use cfd_core::mesh::{BoundaryCondition, Patch};
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let mesh = UnstructuredMesh::quad_grid(
            16,
            16,
            [
                Patch::new("west", wall),
                Patch::new("east", wall),
                Patch::new("south", wall),
                Patch::new("north", wall),
            ],
            |x, y| [x, y],
        )?;
        // u = 1 + 2x + 3y, v = -x + y, p = 5 - x (exact for LSQ).
        let u: Vec<f64> = mesh
            .cell_centres()
            .iter()
            .map(|c| 1.0 + 2.0 * c[0] + 3.0 * c[1])
            .collect();
        let v: Vec<f64> = mesh.cell_centres().iter().map(|c| -c[0] + c[1]).collect();
        let p: Vec<f64> = mesh.cell_centres().iter().map(|c| 5.0 - c[0]).collect();
        let samples = sample_field(&mesh, &u, &v, &p, &[[0.4, 0.6]])?;
        let sample = &samples[0];
        assert!(
            (sample["u"].as_f64().unwrap_or(0.0) - 3.6).abs() < 1e-9,
            "{sample}"
        );
        assert!(
            (sample["v"].as_f64().unwrap_or(0.0) - 0.2).abs() < 1e-9,
            "{sample}"
        );
        let vorticity = cell_vorticity(&mesh, &u, &v, &p)?;
        // dv/dx - du/dy = -1 - 3 = -4 in the interior.
        let centre = vorticity[8 * 16 + 8];
        assert!((centre + 4.0).abs() < 1e-9, "vorticity {centre}");
        Ok(())
    }
}
