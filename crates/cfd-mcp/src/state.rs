//! Multi-case state machine (one slot per case; no single `last_*` state).
//!
//! Each case gets a unique `case-0001`-style id and its own working
//! directory under the configured cases root (`$OPENFLOW_CASES_DIR` or
//! `./cases/<id>/`), with `case.toml` and `summary.json` persisted there.
//! Generated meshes get `mesh-0001`-style ids under `<cases_dir>/_meshes/`.
//! The manager itself is plain data guarded by a mutex in the server;
//! locks are only held for short state reads/writes so read-only queries
//! never block behind a running solve.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cfd_core::mesh::BoundaryCondition;
use cfd_core::postprocess::{
    mass_balance, wall_force, wall_force_turbulent, wall_torque, wall_torque_turbulent, WallForce,
    WallRotation,
};
use cfd_core::simple::{Residuals, SteadyResult};
use cfd_core::transient::{ForceSample, TimeAverageResult, TransientResult};
use cfd_core::{CaseDefinition, SolveControl};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{McpError, McpResult};

/// Wall force with SST automatic-wall-treatment shear when the
/// result carries turbulence fields, laminar shear otherwise.
pub(crate) fn result_wall_force(
    definition: &CaseDefinition,
    mesh: &cfd_core::UnstructuredMesh,
    result: &SteadyResult,
    patch_name: &str,
) -> Result<WallForce, cfd_core::CoreError> {
    if result.turbulence.is_some() {
        wall_force_turbulent(
            mesh,
            patch_name,
            &result.u,
            &result.v,
            &result.p,
            definition.density,
            definition.dynamic_viscosity,
        )
    } else {
        wall_force(
            mesh,
            patch_name,
            &result.u,
            &result.v,
            &result.p,
            definition.dynamic_viscosity,
        )
    }
}

/// Wall torque counterpart of [`result_wall_force`].
pub(crate) fn result_wall_torque(
    definition: &CaseDefinition,
    mesh: &cfd_core::UnstructuredMesh,
    result: &SteadyResult,
    patch_name: &str,
    rotation: WallRotation,
) -> Result<f64, cfd_core::CoreError> {
    if result.turbulence.is_some() {
        wall_torque_turbulent(
            mesh,
            patch_name,
            &result.u,
            &result.v,
            &result.p,
            definition.density,
            definition.dynamic_viscosity,
            rotation,
        )
    } else {
        wall_torque(
            mesh,
            patch_name,
            &result.u,
            &result.v,
            &result.p,
            definition.dynamic_viscosity,
            rotation,
        )
    }
}

/// Turbulence diagnostics JSON block (Phase 9; `null` laminar).
pub(crate) fn turbulence_json(definition: &CaseDefinition, result: &SteadyResult) -> Value {
    match &result.turbulence {
        Some(t) => json!({
            "model": "k_omega_sst",
            "turbulence_intensity": definition.turbulence_intensity,
            "turbulent_viscosity_ratio": definition.turbulent_viscosity_ratio,
            "k_residual": t.k_residual,
            "omega_residual": t.omega_residual,
            "yplus": {
                "faces": t.yplus.faces,
                "min": t.yplus.min,
                "mean": t.yplus.mean,
                "max": t.yplus.max,
            },
            "nut_ratio_max": t.nut_ratio_max,
            "nut_ratio_mean": t.nut_ratio_mean,
        }),
        None => Value::Null,
    }
}

/// Lifecycle state of one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CaseState {
    /// Created, not yet started.
    Created,
    /// Solve running in the background.
    Running,
    /// Solve finished successfully.
    Completed,
    /// Solve failed.
    Failed,
    /// Solve was cancelled.
    Cancelled,
}

impl fmt::Display for CaseState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Created => "created",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        };
        f.write_str(name)
    }
}

impl CaseState {
    /// Whether `self -> next` is a legal transition. Terminal states may be
    /// reset to `Created` by `create_or_update_case` (re-run with new
    /// parameters); a running case cannot be reset or restarted.
    pub fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Created, Self::Running | Self::Cancelled)
                | (
                    Self::Running,
                    Self::Completed | Self::Failed | Self::Cancelled
                )
                | (
                    Self::Completed | Self::Failed | Self::Cancelled,
                    Self::Created
                )
        )
    }
}

/// Latest progress snapshot of a running (or finished) solve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProgressSnapshot {
    /// Outer iteration (steady) or time-step index (transient), 1-based.
    pub iteration: u64,
    /// Current normalised residual, when available.
    pub residual: Option<f64>,
    /// Completion fraction in `[0, 1]`, when it can be estimated.
    pub fraction: Option<f64>,
}

/// One stored transient snapshot field (for PVD export / GIF animation).
#[derive(Debug, Clone)]
pub struct SnapshotData {
    /// Time-step index (0 = initial condition).
    pub step: usize,
    /// Physical time.
    pub time: f64,
    /// Cell-centred x-velocity.
    pub u: Vec<f64>,
    /// Cell-centred y-velocity.
    pub v: Vec<f64>,
    /// Cell-centred pressure.
    pub p: Vec<f64>,
}

/// Transient-specific completed data (force history, snapshots, CFL).
#[derive(Debug, Clone)]
pub struct TransientData {
    /// Time steps performed.
    pub steps: usize,
    /// Fixed time step.
    pub time_step: f64,
    /// Physical end time reached.
    pub end_time: f64,
    /// Time scheme name (`BackwardEuler` / `Bdf2`).
    pub time_scheme: String,
    /// Wall patch of the force history, when recorded.
    pub force_patch: Option<String>,
    /// Per-step wall-force history (initial sample + one per step).
    pub force_history: Vec<ForceSample>,
    /// Stored snapshots (also written to `<work_dir>/snapshots/`).
    pub snapshots: Vec<SnapshotData>,
    /// Maximum cell CFL over all steps.
    pub cfl_max: f64,
    /// Steps whose outer iterations reached the residual target.
    pub converged_steps: usize,
    /// Total PIMPLE outer iterations.
    pub total_outer_iterations: usize,
    /// Largest outlet backflow face fraction at any step end.
    pub max_backflow_fraction: f64,
    /// Whether adaptive time stepping was active (Phase 7).
    pub adaptive_dt: bool,
    /// Smallest step actually taken.
    pub dt_min: f64,
    /// Largest step actually taken.
    pub dt_max: f64,
    /// Per-step dt history.
    pub dt_history: Vec<f64>,
    /// Per-step realised max CFL history.
    pub cfl_history: Vec<f64>,
    /// URANS time-average bundle (Phase 10; `None` unless the case
    /// set `time_average_start`). The shared result container then
    /// holds the mean fields, so compare/render/export report
    /// time-averaged metrics.
    pub time_average: Option<TimeAverageResult>,
}

impl TransientData {
    /// Build from a transient result plus the snapshots collected by the
    /// runner callback.
    pub fn from_result(result: &TransientResult, snapshots: Vec<SnapshotData>) -> Self {
        Self {
            steps: result.steps,
            time_step: result.time_step,
            end_time: result.end_time,
            time_scheme: format!("{:?}", result.time_scheme),
            force_patch: result.force_patch.clone(),
            force_history: result.force_history.clone(),
            snapshots,
            cfl_max: result.cfl_max,
            converged_steps: result.converged_steps,
            total_outer_iterations: result.total_outer_iterations,
            max_backflow_fraction: result.max_backflow_fraction,
            adaptive_dt: result.adaptive_dt,
            dt_min: result.dt_min,
            dt_max: result.dt_max,
            dt_history: result.step_history.iter().map(|s| s.dt).collect(),
            cfl_history: result.step_history.iter().map(|s| s.cfl_max).collect(),
            time_average: result.time_average.clone(),
        }
    }
}

/// Completed solve data kept for post-processing tools. `result` holds
/// the final fields (steady result, or transient final state mapped into
/// the same container so post-processing tools share one path);
/// `transient` carries the time-history data for transient cases.
#[derive(Debug)]
pub struct CaseResultData {
    /// Imported mesh (patches + cell zones) the case was solved on.
    pub import: cfd_io::GmshImport,
    /// Final fields / residuals / diagnostics.
    pub result: SteadyResult,
    /// Transient history data (`None` for steady cases).
    pub transient: Option<TransientData>,
    /// Wall-clock solve time [s].
    pub elapsed_seconds: f64,
}

impl CaseResultData {
    /// Map a transient result into the shared final-field container.
    /// With URANS time averaging (Phase 10) the container holds the
    /// mean fields (and mean k/omega/nut), so every post-processing
    /// tool reports time-averaged metrics; y+ statistics remain the
    /// final-state values.
    pub fn final_fields_from_transient(
        definition: &CaseDefinition,
        mesh: &cfd_core::UnstructuredMesh,
        result: &TransientResult,
    ) -> SteadyResult {
        let (u, v, p, face_flux, backflow, turbulence) = match &result.time_average {
            Some(avg) => {
                let mut backflow = result.backflow;
                backflow.backflow_fraction = avg.backflow_fraction_mean;
                backflow.backflow_faces =
                    (avg.backflow_fraction_mean * backflow.outlet_faces as f64).round() as usize;
                let turbulence = result.turbulence.clone().map(|mut turb| {
                    if let (Some(k), Some(omega), Some(nut)) =
                        (&avg.mean.k, &avg.mean.omega, &avg.mean.nut)
                    {
                        turb.k = k.clone();
                        turb.omega = omega.clone();
                        turb.nut = nut.clone();
                        let nu = definition.dynamic_viscosity / definition.density;
                        turb.nut_ratio_max =
                            turb.nut.iter().map(|value| value / nu).fold(0.0, f64::max);
                        let total_volume: f64 = mesh.cell_volumes().iter().sum();
                        if total_volume > 0.0 {
                            turb.nut_ratio_mean = turb
                                .nut
                                .iter()
                                .zip(mesh.cell_volumes().iter())
                                .map(|(value, vol)| value / nu * vol)
                                .sum::<f64>()
                                / total_volume;
                        }
                    }
                    turb
                });
                (
                    avg.mean.u.clone(),
                    avg.mean.v.clone(),
                    avg.mean.p.clone(),
                    avg.mean.face_flux.clone(),
                    backflow,
                    turbulence,
                )
            }
            None => (
                result.u.clone(),
                result.v.clone(),
                result.p.clone(),
                result.face_flux.clone(),
                result.backflow,
                result.turbulence.clone(),
            ),
        };
        SteadyResult {
            u,
            v,
            p,
            face_flux,
            iterations: result.steps,
            converged: result.converged_steps == result.steps,
            residual_history: result
                .step_history
                .iter()
                .map(|step| Residuals {
                    iteration: step.step,
                    continuity: step.residuals.continuity,
                    momentum_u: step.residuals.momentum_u,
                    momentum_v: step.residuals.momentum_v,
                    overall: step.residuals.overall,
                })
                .collect(),
            pressure_inner_iterations: result.pressure_inner_iterations,
            momentum_inner_iterations: result.momentum_inner_iterations,
            backflow,
            non_orthogonal_correctors_used: result.non_orthogonal_correctors_used,
            threads_used: result.threads_used,
            preconditioner_used: result.preconditioner_used,
            amg_levels: result.amg_levels,
            amg_memory_bytes: result.amg_memory_bytes,
            amg_builds: result.amg_builds,
            amg_build_seconds: result.amg_build_seconds,
            turbulence,
        }
    }
}

/// One generated mesh known to the server.
#[derive(Debug, Clone)]
pub struct MeshRecord {
    /// Unique id, e.g. `mesh-0001`.
    pub id: String,
    /// Template that produced it (`channel`, `cylinder`, `custom_geo`, ...).
    pub template: String,
    /// Path of the `.msh` file.
    pub path: PathBuf,
    /// Parameters the mesh was generated with (as supplied by the client).
    pub parameters: Value,
}

/// One managed case.
#[derive(Debug, Clone)]
pub struct CaseRecord {
    /// Unique id, e.g. `case-0001`.
    pub id: String,
    /// Declarative case definition (shared with the CLI).
    pub definition: CaseDefinition,
    /// Mesh id this case was created from, when applicable.
    pub mesh_id: Option<String>,
    /// Resolved mesh file path.
    pub mesh_path: PathBuf,
    /// Current lifecycle state.
    pub state: CaseState,
    /// Per-case working directory (`<cases_dir>/<id>/`).
    pub work_dir: PathBuf,
    /// Cancellation token of the current/last run.
    pub control: Option<SolveControl>,
    /// Latest progress snapshot.
    pub progress: Option<ProgressSnapshot>,
    /// Structured error of the last failed/cancelled run, when any.
    pub error: Option<Value>,
    /// Completed result data for post-processing, when available.
    pub result: Option<Arc<CaseResultData>>,
}

impl CaseRecord {
    /// JSON status view returned by `get_case_status` / `list_cases`.
    pub fn status_json(&self) -> Value {
        json!({
            "case_id": self.id,
            "name": self.definition.name,
            "state": self.state.to_string(),
            "solver": format!("{:?}", self.definition.solver).to_lowercase(),
            "mesh_id": self.mesh_id,
            "mesh_path": self.mesh_path.display().to_string(),
            "work_dir": self.work_dir.display().to_string(),
            "progress": self.progress.map(|p| json!({
                "iteration": p.iteration,
                "residual": p.residual,
                "fraction": p.fraction,
            })),
            "error": self.error,
            "has_result": self.result.is_some(),
        })
    }

    /// Full summary JSON persisted as `summary.json` and returned on
    /// completion (residuals, wall forces, backflow/mass diagnostics).
    pub fn summary_json(&self) -> Value {
        let mut summary = self.status_json();
        summary["density"] = json!(self.definition.density);
        summary["dynamic_viscosity"] = json!(self.definition.dynamic_viscosity);
        summary["inlet_velocity"] = json!(self.definition.inlet_velocity);
        summary["reference_velocity"] = json!(self.definition.effective_reference_velocity());
        summary["reference_length"] = json!(self.definition.reference_length);
        if let Some(data) = &self.result {
            let mesh = &data.import.mesh;
            let result = &data.result;
            summary["mesh"] = mesh_summary_json(&data.import);
            summary["converged"] = json!(result.converged);
            summary["iterations"] = json!(result.iterations);
            summary["residuals"] = match result.final_residuals() {
                Some(r) => json!({
                    "continuity": r.continuity,
                    "momentum_u": r.momentum_u,
                    "momentum_v": r.momentum_v,
                    "overall": r.overall,
                }),
                None => Value::Null,
            };
            summary["pressure_inner_iterations"] = json!(result.pressure_inner_iterations);
            summary["momentum_inner_iterations"] = json!(result.momentum_inner_iterations);
            summary["non_orthogonal_correctors_used"] =
                json!(result.non_orthogonal_correctors_used);
            summary["performance"] = json!({
                "threads_used": result.threads_used,
                "preconditioner_used": format!("{:?}", result.preconditioner_used).to_lowercase(),
                "amg_levels": result.amg_levels,
                "amg_memory_bytes": result.amg_memory_bytes,
                "amg_builds": result.amg_builds,
                "amg_build_seconds": result.amg_build_seconds,
            });
            summary["backflow"] = json!({
                "outlet_faces": result.backflow.outlet_faces,
                "backflow_faces": result.backflow.backflow_faces,
                "backflow_fraction": result.backflow.backflow_fraction,
                "backflow_area_fraction": result.backflow.backflow_area_fraction,
            });
            let mass = mass_balance(mesh, &result.face_flux);
            summary["mass_balance"] = json!({
                "net_flux": mass.net_flux,
                "gross_flux": mass.gross_flux,
                "relative_imbalance": mass.relative_imbalance,
                "inlet_flow": mass.inlet_flow,
                "outlet_flow": mass.outlet_flow,
            });
            let reference_velocity = self.definition.effective_reference_velocity();
            let mut wall_forces = serde_json::Map::new();
            for patch in mesh.patches() {
                if patch.bc.is_wall() {
                    if let Ok(force) =
                        result_wall_force(&self.definition, mesh, result, &patch.name)
                    {
                        wall_forces.insert(
                            patch.name.clone(),
                            json!({
                                "force": force.force,
                                "pressure_force": force.pressure_force,
                                "viscous_force": force.viscous_force,
                                "cd": force.drag_coefficient(
                                    self.definition.density,
                                    reference_velocity,
                                    self.definition.reference_length),
                                "cl": force.lift_coefficient(
                                    self.definition.density,
                                    reference_velocity,
                                    self.definition.reference_length),
                            }),
                        );
                    }
                }
            }
            summary["wall_forces"] = Value::Object(wall_forces);
            summary["turbulence"] = turbulence_json(&self.definition, result);
            if let Some(transient) = &data.transient {
                let history = &transient.force_history;
                let (cd_mean, cl_min, cl_max) = if history.is_empty() {
                    (None, None, None)
                } else {
                    let n = history.len() as f64;
                    (
                        Some(history.iter().map(|sample| sample.cd).sum::<f64>() / n),
                        Some(
                            history
                                .iter()
                                .map(|sample| sample.cl)
                                .fold(f64::INFINITY, f64::min),
                        ),
                        Some(
                            history
                                .iter()
                                .map(|sample| sample.cl)
                                .fold(f64::NEG_INFINITY, f64::max),
                        ),
                    )
                };
                summary["transient"] = json!({
                    "steps": transient.steps,
                    "time_step": transient.time_step,
                    "end_time": transient.end_time,
                    "time_scheme": transient.time_scheme,
                    "cfl_max": transient.cfl_max,
                    "converged_steps": transient.converged_steps,
                    "total_outer_iterations": transient.total_outer_iterations,
                    "max_backflow_fraction": transient.max_backflow_fraction,
                    "adaptive_dt": transient.adaptive_dt,
                    "dt_min": transient.dt_min,
                    "dt_max": transient.dt_max,
                    "dt_history": transient.dt_history,
                    "cfl_history": transient.cfl_history,
                    "force_patch": transient.force_patch,
                    "force_history_samples": history.len(),
                    "cd_mean": cd_mean,
                    "cl_min": cl_min,
                    "cl_max": cl_max,
                    "time_average": transient.time_average.as_ref().map(|avg| json!({
                        "start": avg.start, "end": avg.end, "midpoint": avg.midpoint,
                        "samples": avg.samples, "weight": avg.weight,
                        "backflow_fraction_mean": avg.backflow_fraction_mean,
                        "first_half_samples": avg.first_half.as_ref().map(|h| h.samples),
                        "second_half_samples": avg.second_half.as_ref().map(|h| h.samples),
                        "note": "result fields/metrics are time-averaged over this window",
                    })),
                    "snapshots": transient.snapshots.iter().map(|snapshot| json!({
                        "step": snapshot.step, "time": snapshot.time,
                    })).collect::<Vec<_>>(),
                });
            }
            summary["elapsed_seconds"] = json!(data.elapsed_seconds);
        }
        summary
    }

    /// Completed result data, or a structured error naming the state.
    pub fn completed_result(&self) -> McpResult<Arc<CaseResultData>> {
        match (&self.result, self.state) {
            (Some(data), CaseState::Completed) => Ok(Arc::clone(data)),
            _ => Err(McpError::ResultNotAvailable(format!(
                "case {} is {} and has no completed result; run start_simulation first",
                self.id, self.state
            ))),
        }
    }
}

/// Boundary-condition kind name for mesh inspection output.
pub fn bc_kind_name(bc: &BoundaryCondition) -> &'static str {
    match bc {
        BoundaryCondition::Wall { .. } => "wall",
        BoundaryCondition::Inlet { .. } => "inlet",
        BoundaryCondition::PressureOutlet { .. } => "pressure_outlet",
        BoundaryCondition::Symmetry => "symmetry",
        BoundaryCondition::RotatingWall { .. } => "rotating_wall",
    }
}

/// Mesh inspection summary JSON (cells, types, patches, zones, quality).
pub fn mesh_summary_json(import: &cfd_io::GmshImport) -> Value {
    let mesh = &import.mesh;
    let (tri, quad, other) = mesh.cell_type_counts();
    let patches: Vec<Value> = mesh
        .patches()
        .iter()
        .enumerate()
        .map(|(i, patch)| {
            json!({
                "name": patch.name,
                "kind": bc_kind_name(&patch.bc),
                "faces": mesh.patch_faces(i).len(),
            })
        })
        .collect();
    let zones: Vec<Value> = import
        .cell_zones
        .iter()
        .map(|zone| json!({"name": zone.name, "cells": zone.cells.len()}))
        .collect();
    let mut bounds_min = [f64::INFINITY; 2];
    let mut bounds_max = [f64::NEG_INFINITY; 2];
    for node in mesh.nodes() {
        for axis in 0..2 {
            bounds_min[axis] = bounds_min[axis].min(node[axis]);
            bounds_max[axis] = bounds_max[axis].max(node[axis]);
        }
    }
    json!({
        "nodes": mesh.n_nodes(),
        "cells": mesh.n_cells(),
        "faces": mesh.n_faces(),
        "cell_types": {"tri3": tri, "quad4": quad, "other": other},
        "patches": patches,
        "cell_zones": zones,
        "total_area": mesh.total_area(),
        "bounds": {"min": bounds_min, "max": bounds_max},
        "max_non_orthogonality_deg": mesh.max_non_orthogonality_deg(),
        "max_aspect_ratio": mesh.max_aspect_ratio(),
    })
}

fn fs_err(path: &Path, source: std::io::Error) -> McpError {
    McpError::Fs {
        path: path.to_path_buf(),
        source,
    }
}

/// Persist `case.toml` + `summary.json` into the case working directory.
pub fn persist_case_files(record: &CaseRecord) -> McpResult<()> {
    std::fs::create_dir_all(&record.work_dir).map_err(|e| fs_err(&record.work_dir, e))?;
    let mut definition = record.definition.clone();
    definition.normalize();
    definition.mesh_path = Some(record.mesh_path.display().to_string());
    let case_toml = toml::to_string_pretty(&definition)
        .map_err(|e| McpError::InvalidConfig(format!("serialise case.toml: {e}")))?;
    let case_path = record.work_dir.join("case.toml");
    std::fs::write(&case_path, case_toml).map_err(|e| fs_err(&case_path, e))?;
    persist_summary(record)
}

/// Persist only `summary.json` (state/progress/result changes).
pub fn persist_summary(record: &CaseRecord) -> McpResult<()> {
    std::fs::create_dir_all(&record.work_dir).map_err(|e| fs_err(&record.work_dir, e))?;
    let summary = serde_json::to_string_pretty(&record.summary_json())
        .map_err(|e| McpError::InvalidConfig(format!("serialise summary.json: {e}")))?;
    let path = record.work_dir.join("summary.json");
    std::fs::write(&path, format!("{summary}\n")).map_err(|e| fs_err(&path, e))
}

/// Registry of all cases and meshes known to the MCP server.
#[derive(Debug)]
pub struct CaseManager {
    cases_dir: PathBuf,
    next_case_number: u64,
    next_mesh_number: u64,
    cases: BTreeMap<String, CaseRecord>,
    meshes: BTreeMap<String, MeshRecord>,
}

impl CaseManager {
    /// Create an empty manager rooted at `cases_dir`.
    pub fn new(cases_dir: PathBuf) -> Self {
        Self {
            cases_dir,
            next_case_number: 1,
            next_mesh_number: 1,
            cases: BTreeMap::new(),
            meshes: BTreeMap::new(),
        }
    }

    /// Cases root directory.
    pub fn cases_dir(&self) -> &Path {
        &self.cases_dir
    }

    /// Allocate the next mesh id (`mesh-0001`, ...) without registering it
    /// yet (registration happens after successful generation).
    pub fn allocate_mesh_id(&mut self) -> String {
        let id = format!("mesh-{:04}", self.next_mesh_number);
        self.next_mesh_number += 1;
        id
    }

    /// Register a generated mesh.
    pub fn register_mesh(&mut self, record: MeshRecord) {
        self.meshes.insert(record.id.clone(), record);
    }

    /// Look up a mesh by id.
    pub fn get_mesh(&self, id: &str) -> McpResult<&MeshRecord> {
        self.meshes
            .get(id)
            .ok_or_else(|| McpError::UnknownMesh(id.to_owned()))
    }

    /// All mesh ids, in creation order.
    pub fn list_mesh_ids(&self) -> Vec<String> {
        self.meshes.keys().cloned().collect()
    }

    /// Register a new case in [`CaseState::Created`], persist its files,
    /// and return its id.
    pub fn create_case(
        &mut self,
        definition: CaseDefinition,
        mesh_id: Option<String>,
        mesh_path: PathBuf,
    ) -> McpResult<String> {
        let id = format!("case-{:04}", self.next_case_number);
        self.next_case_number += 1;
        let record = CaseRecord {
            work_dir: self.cases_dir.join(&id),
            id: id.clone(),
            definition,
            mesh_id,
            mesh_path,
            state: CaseState::Created,
            control: None,
            progress: None,
            error: None,
            result: None,
        };
        persist_case_files(&record)?;
        self.cases.insert(id.clone(), record);
        Ok(id)
    }

    /// Replace a non-running case's definition/mesh and reset it to
    /// [`CaseState::Created`] (previous result/error/progress cleared).
    pub fn update_case(
        &mut self,
        id: &str,
        definition: CaseDefinition,
        mesh_id: Option<String>,
        mesh_path: PathBuf,
    ) -> McpResult<()> {
        let record = self.get_case_mut(id)?;
        if record.state == CaseState::Running {
            return Err(McpError::InvalidTransition {
                from: CaseState::Running,
                to: CaseState::Created,
            });
        }
        record.definition = definition;
        record.mesh_id = mesh_id;
        record.mesh_path = mesh_path;
        record.state = CaseState::Created;
        record.control = None;
        record.progress = None;
        record.error = None;
        record.result = None;
        persist_case_files(record)
    }

    /// Look up a case by id.
    pub fn get_case(&self, id: &str) -> McpResult<&CaseRecord> {
        self.cases
            .get(id)
            .ok_or_else(|| McpError::UnknownCase(id.to_owned()))
    }

    /// Mutable case lookup.
    pub fn get_case_mut(&mut self, id: &str) -> McpResult<&mut CaseRecord> {
        self.cases
            .get_mut(id)
            .ok_or_else(|| McpError::UnknownCase(id.to_owned()))
    }

    /// All case ids, in creation order.
    pub fn list_case_ids(&self) -> Vec<String> {
        self.cases.keys().cloned().collect()
    }

    /// Move a case to `next`, enforcing the state machine.
    pub fn transition(&mut self, id: &str, next: CaseState) -> McpResult<CaseState> {
        let record = self.get_case_mut(id)?;
        if !record.state.can_transition_to(next) {
            return Err(McpError::InvalidTransition {
                from: record.state,
                to: next,
            });
        }
        record.state = next;
        Ok(next)
    }
}

/// Strouhal number from a lift-coefficient history: upward zero
/// crossings of `Cl - mean(Cl)` over the second half of the record
/// (start-up transient discarded), `St = f * L_ref / U_ref`. Returns
/// `None` with fewer than two crossings (no periodic shedding in the
/// record) instead of inventing a value.
pub fn strouhal_from_cl_history(
    history: &[ForceSample],
    reference_length: f64,
    reference_velocity: f64,
) -> Option<f64> {
    if history.len() < 8 || reference_velocity <= 0.0 || reference_length <= 0.0 {
        return None;
    }
    let window = &history[history.len() / 2..];
    let mean = window.iter().map(|s| s.cl).sum::<f64>() / window.len() as f64;
    let mut crossings = Vec::new();
    for pair in window.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (ya, yb) = (a.cl - mean, b.cl - mean);
        if ya < 0.0 && yb >= 0.0 && yb > ya {
            let frac = -ya / (yb - ya);
            crossings.push(a.time + frac * (b.time - a.time));
        }
    }
    if crossings.len() < 2 {
        return None;
    }
    let period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    if period <= 0.0 {
        return None;
    }
    Some(reference_length / (period * reference_velocity))
}

/// Pump metrics from one field set (Phase 5 conventions): Q from
/// the inlet mass flow, mass-weighted total-pressure rise
/// inlet -> outlet, Tz = torque exerted by the rotating walls on
/// the fluid, P = omega * Tz, eta = Q * delta_p_total / P.
/// Non-applicable entries are JSON null.
#[allow(clippy::too_many_arguments)]
fn pump_metrics(
    definition: &CaseDefinition,
    mesh: &cfd_core::UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    face_flux: &[f64],
    turbulent: bool,
) -> Value {
    let mut metrics = json!({
        "flow_rate_q": Value::Null,
        "delta_p_total": Value::Null,
        "torque_z": Value::Null,
        "shaft_power": Value::Null,
        "efficiency": Value::Null,
    });
    let Some(mrf) = &definition.mrf else {
        return metrics;
    };
    let rho = definition.density;
    let mass = mass_balance(mesh, face_flux);
    let q = mass.inlet_flow / rho;
    metrics["flow_rate_q"] = json!(q);
    metrics["mass_relative_imbalance"] = json!(mass.relative_imbalance);
    let total_pressure = |want_inlet: bool| -> Option<f64> {
        let (mut num, mut den) = (0.0, 0.0);
        for (fi, face) in mesh.faces().iter().enumerate() {
            let Some(patch) = face.patch else { continue };
            let is_inlet = matches!(mesh.patches()[patch].bc, BoundaryCondition::Inlet { .. });
            let is_outlet = matches!(
                mesh.patches()[patch].bc,
                BoundaryCondition::PressureOutlet { .. }
            );
            if (want_inlet && !is_inlet) || (!want_inlet && !is_outlet) {
                continue;
            }
            let velocity = if want_inlet {
                match definition.boundary(&mesh.patches()[patch].name) {
                    Some(def) => def.velocity_at(face.centre),
                    None => mesh.patches()[patch]
                        .bc
                        .velocity_at(face.centre)
                        .unwrap_or([0.0, 0.0]),
                }
            } else {
                [u[face.owner], v[face.owner]]
            };
            let pt = p[face.owner] + 0.5 * rho * (velocity[0].powi(2) + velocity[1].powi(2));
            let weight = if want_inlet {
                -face_flux[fi]
            } else {
                face_flux[fi]
            };
            num += weight * pt;
            den += weight;
        }
        if den.abs() > 0.0 {
            Some(num / den)
        } else {
            None
        }
    };
    if let (Some(pt_in), Some(pt_out)) = (total_pressure(true), total_pressure(false)) {
        metrics["delta_p_total"] = json!(pt_out - pt_in);
    }
    let mut torque_on_fluid = 0.0;
    let mut torque_ok = !mrf.rotating_wall_patches.is_empty();
    for name in &mrf.rotating_wall_patches {
        let rotation = WallRotation {
            centre: mrf.centre,
            omega: 0.0,
        };
        let torque = if turbulent {
            wall_torque_turbulent(
                mesh,
                name,
                u,
                v,
                p,
                rho,
                definition.dynamic_viscosity,
                rotation,
            )
        } else {
            wall_torque(mesh, name, u, v, p, definition.dynamic_viscosity, rotation)
        };
        match torque {
            Ok(torque_fluid_on_wall) => torque_on_fluid -= torque_fluid_on_wall,
            Err(_) => torque_ok = false,
        }
    }
    if torque_ok {
        metrics["torque_z"] = json!(torque_on_fluid);
        let power = mrf.omega * torque_on_fluid;
        metrics["shaft_power"] = json!(power);
        if let Some(delta_p) = metrics["delta_p_total"].as_f64() {
            if power != 0.0 {
                metrics["efficiency"] = json!(q * delta_p / power);
            }
        }
    }
    metrics
}

/// One row of a `compare_cases` table. Metrics that do not apply to a
/// case (no result yet, steady case has no Strouhal number, non-MRF
/// case has no pump efficiency, ...) are JSON `null`, never fabricated;
/// `notes` states the convention used for each derived quantity.
pub(crate) fn compare_row(
    record: &CaseRecord,
    force_patch: Option<&str>,
    multiplier: f64,
) -> Value {
    let definition = &record.definition;
    let mut row = json!({
        "case_id": record.id,
        "name": definition.name,
        "state": record.state.to_string(),
        "solver": format!("{:?}", definition.solver).to_lowercase(),
        "mesh_cells": Value::Null,
        "mesh_nodes": Value::Null,
        "converged": Value::Null,
        "iterations": Value::Null,
        "elapsed_seconds": Value::Null,
        "final_residual": Value::Null,
        "cd": Value::Null,
        "cl": Value::Null,
        "force_patch": Value::Null,
        "strouhal": Value::Null,
        "flow_rate_q": Value::Null,
        "delta_p_total": Value::Null,
        "torque_z": Value::Null,
        "shaft_power": Value::Null,
        "efficiency": Value::Null,
        "outlet_backflow_fraction": Value::Null,
        "mass_relative_imbalance": Value::Null,
        "patch_flows": Value::Null,
        "turbulence_model": match definition.turbulence_model { cfd_core::TurbulenceModel::Laminar => "laminar", cfd_core::TurbulenceModel::KOmegaSst => "k_omega_sst", },
        "yplus_min": Value::Null,
        "yplus_mean": Value::Null,
        "yplus_max": Value::Null,
        "nut_ratio_max": Value::Null,
        "nut_ratio_mean": Value::Null,
        "k_residual": Value::Null,
        "omega_residual": Value::Null,
        "time_average_start": Value::Null,
        "time_average_end": Value::Null,
        "time_average_samples": Value::Null,
        "time_average_backflow_fraction": Value::Null,
    });
    let Some(data) = &record.result else {
        return row;
    };
    let mesh = &data.import.mesh;
    let result = &data.result;
    row["mesh_cells"] = json!(mesh.n_cells());
    row["mesh_nodes"] = json!(mesh.n_nodes());
    row["converged"] = json!(result.converged);
    row["iterations"] = json!(result.iterations);
    row["elapsed_seconds"] = json!(data.elapsed_seconds);
    row["final_residual"] = json!(result.final_residuals().map(|r| r.overall));
    row["outlet_backflow_fraction"] = json!(result.backflow.backflow_fraction);
    if let Some(turbulence) = &result.turbulence {
        row["yplus_min"] = json!(turbulence.yplus.min);
        row["yplus_mean"] = json!(turbulence.yplus.mean);
        row["yplus_max"] = json!(turbulence.yplus.max);
        row["nut_ratio_max"] = json!(turbulence.nut_ratio_max);
        row["nut_ratio_mean"] = json!(turbulence.nut_ratio_mean);
        row["k_residual"] = json!(turbulence.k_residual);
        row["omega_residual"] = json!(turbulence.omega_residual);
    }
    let mass = mass_balance(mesh, &result.face_flux);
    row["mass_relative_imbalance"] = json!(mass.relative_imbalance);
    // Signed volumetric flow per boundary patch (positive = leaving).
    let mut patch_flows = serde_json::Map::new();
    for (i, patch) in mesh.patches().iter().enumerate() {
        let flow: f64 = mesh
            .patch_faces(i)
            .iter()
            .map(|&fi| result.face_flux[fi])
            .sum::<f64>()
            / definition.density;
        patch_flows.insert(patch.name.clone(), json!(flow));
    }
    row["patch_flows"] = Value::Object(patch_flows);

    // Primary force patch: explicit argument, else the case force
    // patch, else a conventional body patch, else the first wall.
    let patch_name = force_patch
        .map(str::to_owned)
        .or_else(|| definition.force_patch.clone())
        .or_else(|| {
            ["cylinder", "blades", "body", "wall"]
                .iter()
                .find(|name| mesh.patch_index(name).is_some())
                .map(|name| (*name).to_owned())
        })
        .or_else(|| {
            mesh.patches()
                .iter()
                .find(|patch| patch.bc.is_wall())
                .map(|patch| patch.name.clone())
        });
    if let Some(name) = &patch_name {
        if let Ok(force) = result_wall_force(definition, mesh, result, name) {
            let u_ref = definition.effective_reference_velocity();
            row["force_patch"] = json!(name);
            row["cd"] = json!(
                multiplier
                    * force.drag_coefficient(
                        definition.density,
                        u_ref,
                        definition.reference_length
                    )
            );
            row["cl"] = json!(
                multiplier
                    * force.lift_coefficient(
                        definition.density,
                        u_ref,
                        definition.reference_length
                    )
            );
        }
    }

    if let Some(transient) = &data.transient {
        // Transient Cd/Cl are history means over the second half,
        // matching the Strouhal window; amplitude is (max-min)/2 there.
        let history = &transient.force_history;
        if !history.is_empty() {
            let window = &history[history.len() / 2..];
            let n = window.len() as f64;
            row["cd"] = json!(multiplier * window.iter().map(|s| s.cd).sum::<f64>() / n);
            row["cl"] = json!(multiplier * window.iter().map(|s| s.cl).sum::<f64>() / n);
            let cl_max = window
                .iter()
                .map(|s| s.cl)
                .fold(f64::NEG_INFINITY, f64::max);
            let cl_min = window.iter().map(|s| s.cl).fold(f64::INFINITY, f64::min);
            row["cl_amplitude"] = json!(multiplier * (cl_max - cl_min) / 2.0);
            row["force_patch"] = json!(transient.force_patch);
        }
        row["strouhal"] = json!(strouhal_from_cl_history(
            history,
            definition.reference_length,
            definition.effective_reference_velocity(),
        ));
        row["iterations"] = json!(transient.total_outer_iterations);
        row["time_steps"] = json!(transient.steps);
        if let Some(avg) = &transient.time_average {
            row["time_average_start"] = json!(avg.start);
            row["time_average_end"] = json!(avg.end);
            row["time_average_samples"] = json!(avg.samples);
            row["time_average_backflow_fraction"] = json!(avg.backflow_fraction_mean);
        }
    }

    // Pump metrics, MRF cases only (Phase 5 conventions; with URANS
    // time averaging the result container holds mean fields, so these
    // are time-averaged metrics, Phase 10).
    if definition.mrf.is_some() {
        let metrics = pump_metrics(
            definition,
            mesh,
            &result.u,
            &result.v,
            &result.p,
            &result.face_flux,
            result.turbulence.is_some(),
        );
        for key in [
            "flow_rate_q",
            "delta_p_total",
            "torque_z",
            "shaft_power",
            "efficiency",
        ] {
            row[key] = metrics[key].clone();
        }
        if let Some(avg) = data
            .transient
            .as_ref()
            .and_then(|transient| transient.time_average.as_ref())
        {
            for (key, half) in [
                ("time_average_first_half", &avg.first_half),
                ("time_average_second_half", &avg.second_half),
            ] {
                if let Some(half) = half {
                    row[key] = pump_metrics(
                        definition,
                        mesh,
                        &half.u,
                        &half.v,
                        &half.p,
                        &half.face_flux,
                        result.turbulence.is_some(),
                    );
                }
            }
        }
    }
    row
}

/// Horizontal comparison table for `compare_cases` (Phase 6): one row
/// per case, in the order requested, plus the metric conventions.
/// Unknown ids are rejected by the caller before this is built;
/// unfinished cases appear with their state and null metrics.
pub fn compare_cases_json(
    records: &[CaseRecord],
    force_patch: Option<&str>,
    symmetry_multiplier: f64,
) -> Value {
    json!({
        "cases": records
            .iter()
            .map(|record| compare_row(record, force_patch, symmetry_multiplier))
            .collect::<Vec<_>>(),
        "symmetry_multiplier": symmetry_multiplier,
        "notes": {
            "cd_cl": "primary force patch (force_patch argument, else case force_patch, else cylinder/blades/body/wall, else first wall); transient values are second-half history means with cl_amplitude=(max-min)/2",
            "strouhal": "transient only: upward zero crossings of Cl-mean(Cl) over the second half of the force history, St = f*L_ref/U_ref; null when fewer than 2 crossings",
            "pump_metrics": "MRF cases only: Q = inlet mass flow / rho, delta_p_total = mass-weighted total pressure outlet minus inlet, torque_z = rotating-wall torque on the fluid, shaft_power = omega*torque_z, efficiency = Q*delta_p_total/shaft_power",
            "patch_flows": "signed volumetric flow per boundary patch, positive leaving the domain",
            "null_metrics": "metric does not apply or case has no completed result; state is reported instead of fabricating values",
            "turbulence": "k-omega SST cases only: wall y+ min/mean/max (automatic wall treatment), mu_t/mu max/mean, k/omega residuals; wall forces/torque use wall-function shear",
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn temp_manager(tag: &str) -> (CaseManager, PathBuf) {
        let dir = std::env::temp_dir().join(format!("openflow-rs-state-test-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        (CaseManager::new(dir.clone()), dir)
    }

    #[test]
    fn cases_get_unique_ids_dirs_and_persisted_files() -> TestResult {
        let (mut manager, dir) = temp_manager("ids");
        let first = manager.create_case(CaseDefinition::default(), None, PathBuf::from("a.msh"))?;
        let second = manager.create_case(
            CaseDefinition::default(),
            Some("mesh-0001".to_owned()),
            PathBuf::from("b.msh"),
        )?;
        assert_eq!(first, "case-0001");
        assert_eq!(second, "case-0002");
        assert_eq!(manager.get_case(&first)?.work_dir, dir.join("case-0001"));
        assert_eq!(manager.list_case_ids(), vec![first.clone(), second]);
        let case_toml = std::fs::read_to_string(dir.join("case-0001").join("case.toml"))?;
        assert!(
            case_toml.contains("pressure_inner_tolerance = 0.05"),
            "{case_toml}"
        );
        let summary: Value = serde_json::from_str(&std::fs::read_to_string(
            dir.join("case-0001").join("summary.json"),
        )?)?;
        assert_eq!(summary["state"], "created");
        assert_eq!(summary["case_id"], "case-0001");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn state_machine_rejects_illegal_transitions_and_allows_reset() -> TestResult {
        let (mut manager, dir) = temp_manager("transitions");
        let id = manager.create_case(CaseDefinition::default(), None, PathBuf::from("a.msh"))?;
        assert!(manager.transition(&id, CaseState::Completed).is_err());
        manager.transition(&id, CaseState::Running)?;
        // Running cases cannot be updated/reset.
        assert!(manager
            .update_case(&id, CaseDefinition::default(), None, PathBuf::from("a.msh"))
            .is_err());
        manager.transition(&id, CaseState::Completed)?;
        assert!(manager.transition(&id, CaseState::Running).is_err());
        manager.update_case(&id, CaseDefinition::default(), None, PathBuf::from("a.msh"))?;
        assert_eq!(manager.get_case(&id)?.state, CaseState::Created);
        assert!(manager.get_case("case-9999").is_err());
        assert!(manager.get_mesh("mesh-9999").is_err());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mesh_registry_allocates_unique_ids() {
        let (mut manager, _dir) = temp_manager("meshes");
        let first = manager.allocate_mesh_id();
        let second = manager.allocate_mesh_id();
        assert_eq!(first, "mesh-0001");
        assert_eq!(second, "mesh-0002");
        manager.register_mesh(MeshRecord {
            id: first.clone(),
            template: "cylinder".to_owned(),
            path: PathBuf::from("cylinder.msh"),
            parameters: json!({}),
        });
        assert_eq!(manager.list_mesh_ids(), vec![first]);
    }

    #[test]
    fn strouhal_from_synthetic_cl_history() {
        // Cl = 0.3 sin(2 pi f t), f = 0.165, dt = 0.05, t to 60.
        let history: Vec<ForceSample> = (0..=1200)
            .map(|i| {
                let time = i as f64 * 0.05;
                ForceSample {
                    step: i,
                    time,
                    fx: 0.0,
                    fy: 0.0,
                    cd: 1.35,
                    cl: 0.3 * (2.0 * std::f64::consts::PI * 0.165 * time).sin(),
                }
            })
            .collect();
        let st = strouhal_from_cl_history(&history, 1.0, 1.0).unwrap_or(0.0);
        assert!((st - 0.165).abs() < 0.002, "St {st}");
        // Constant Cl (steady) has no crossings -> null, not fabricated.
        let flat: Vec<ForceSample> = history
            .iter()
            .map(|s| ForceSample { cl: 0.0, ..*s })
            .collect();
        assert!(strouhal_from_cl_history(&flat, 1.0, 1.0).is_none());
        assert!(strouhal_from_cl_history(&[], 1.0, 1.0).is_none());
    }

    #[test]
    fn compare_cases_reports_state_and_nulls_for_unfinished() -> TestResult {
        let (mut manager, dir) = temp_manager("compare");
        let id = manager.create_case(CaseDefinition::default(), None, PathBuf::from("a.msh"))?;
        let record = manager.get_case(&id)?.clone();
        let table = compare_cases_json(&[record], None, 1.0);
        let row = &table["cases"][0];
        assert_eq!(row["case_id"], id);
        assert_eq!(row["state"], "created");
        assert!(row["cd"].is_null());
        assert!(row["strouhal"].is_null());
        assert!(row["efficiency"].is_null());
        assert!(table["notes"]["null_metrics"].is_string());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
