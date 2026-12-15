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
use cfd_core::postprocess::{mass_balance, wall_force};
use cfd_core::simple::{Residuals, SteadyResult};
use cfd_core::transient::{ForceSample, TransientResult};
use cfd_core::{CaseDefinition, SolveControl};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{McpError, McpResult};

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
    pub fn final_fields_from_transient(result: &TransientResult) -> SteadyResult {
        SteadyResult {
            u: result.u.clone(),
            v: result.v.clone(),
            p: result.p.clone(),
            face_flux: result.face_flux.clone(),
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
            backflow: result.backflow,
            non_orthogonal_correctors_used: result.non_orthogonal_correctors_used,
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
                    if let Ok(force) = wall_force(
                        mesh,
                        &patch.name,
                        &result.u,
                        &result.v,
                        &result.p,
                        self.definition.dynamic_viscosity,
                    ) {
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
                    "force_patch": transient.force_patch,
                    "force_history_samples": history.len(),
                    "cd_mean": cd_mean,
                    "cl_min": cl_min,
                    "cl_max": cl_max,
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
}
