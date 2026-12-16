//! The MCP tool surface: 14 tools on the rmcp stdio server (Phase 6
//! adds `compare_cases`).
//!
//! Steady tools (Phase 3), transient PIMPLE (Phase 4: BDF1/BDF2,
//! force history, snapshots/PVD, force-history + animation renders) and
//! MRF rotating-zone cases (Phase 5: multi-region zones, absolute-velocity
//! MRF, impeller template, wall torque) are fully implemented. All tool
//! outputs are structured
//! JSON; errors carry `{error, message, ...}` data
//! (see [`McpError::to_json`]).

use std::path::PathBuf;
use std::sync::Arc;

use cfd_core::postprocess::{wall_force, wall_torque, WallRotation};
use cfd_core::{
    BoundaryKind, BoundaryPatchDefinition, CaseDefinition, InletProfileKind, MrfSettings,
    SolverKind, TimeScheme,
};
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::{RequestMetaObject, ServerCapabilities, ServerConfig};
use rmcp::{tool, tool_handler, tool_router, ErrorData, Peer, RoleServer, ServerHandler};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::McpConfig;
use crate::mesh_gen::{
    default_mesh_path, generate_mesh_blocking, GenerateMeshParams, MeshTemplate,
};
use crate::render::{render_case_blocking, sample_field, RenderCaseParams};
use crate::runner::{
    cancel_case, lock_manager, start_case, SharedCaseManager, DEFAULT_TIMEOUT_SECONDS,
};
use crate::state::{compare_cases_json, mesh_summary_json, CaseManager, CaseRecord, MeshRecord};
use crate::{McpError, McpResult};

/// Static description of one MCP tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ToolDefinition {
    /// Tool name as exposed over MCP.
    pub name: &'static str,
    /// One-line purpose.
    pub description: &'static str,
    /// Phase that delivered the implementation.
    pub phase: &'static str,
}

/// The complete tool surface, in delivery order.
pub const TOOLS: &[ToolDefinition] = &[
    ToolDefinition {
        name: "generate_mesh",
        description: "Generate a mesh from a template (channel/backward_step/cylinder/impeller) or custom .geo",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "inspect_mesh",
        description: "Report cell counts, type distribution, patches, cell zones, max non-orthogonality and aspect ratio",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "create_or_update_case",
        description: "Create or update a steady/transient/MRF case from a mesh id or path",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "start_simulation",
        description: "Start a case asynchronously (timeout, cancellation, progress)",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "get_case_status",
        description: "Query a case state and latest progress without blocking",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "cancel_simulation",
        description: "Cancel a running case through its SolveControl token",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "list_cases",
        description: "List all known cases and their states",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "query_wall_forces",
        description: "Wall force on a patch (fluid-on-wall sign convention, Fx > 0 is drag)",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "query_wall_torque",
        description: "Wall torque incl. cylindrical curvature correction (-mu*omega)",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "sample_line",
        description: "Sample field values along a line segment",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "get_centerline_profile",
        description: "Centreline velocity profile of a case",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "export_case_result",
        description: "Export VTK/VTU/PVD results for a case (PVD = transient snapshot series)",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "compare_cases",
        description: "Compare several cases side by side (mesh, convergence, Cd/Cl/St, Q/delta_p_total/Tz/eta, backflow, mass imbalance)",
        phase: "Phase 6",
    },
    ToolDefinition {
        name: "render_case_result",
        description: "Headless matplotlib render (velocity/pressure/streamlines/residuals/centerline/vorticity/force_history/animation GIF)",
        phase: "Phase 3",
    },
];

/// Look up a tool definition by name.
pub fn tool_definition(name: &str) -> Option<&'static ToolDefinition> {
    TOOLS.iter().find(|tool| tool.name == name)
}

fn to_error_data(err: McpError) -> ErrorData {
    let data = Some(err.to_json());
    match err {
        McpError::InvalidConfig(_)
        | McpError::UnknownCase(_)
        | McpError::UnknownMesh(_)
        | McpError::InvalidTransition { .. } => ErrorData::invalid_params(err.to_string(), data),
        _ => ErrorData::internal_error(err.to_string(), data),
    }
}

type ToolResult = Result<Json<Value>, ErrorData>;

fn ok(value: Value) -> ToolResult {
    Ok(Json(value))
}

/// Inlet profile parameters (mirrors `cfd_core::InletProfileKind`).
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ProfileParams {
    /// uniform / parabolic_y / parabolic_x / radial.
    pub kind: Option<String>,
    /// Centre [x, y] (radial profile).
    pub centre: Option<[f64; 2]>,
    /// Lower bound (parabolic profiles).
    pub y_min: Option<f64>,
    /// Upper bound (parabolic_y).
    pub y_max: Option<f64>,
    /// Lower bound (parabolic_x).
    pub x_min: Option<f64>,
    /// Upper bound (parabolic_x).
    pub x_max: Option<f64>,
}

/// Per-patch boundary assignment parameters.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct BoundaryParams {
    /// Patch (physical curve) name in the mesh.
    pub name: String,
    /// wall / inlet / pressure_outlet / symmetry / rotating_wall
    /// (default wall).
    #[serde(default)]
    pub kind: Option<String>,
    /// Wall velocity or inlet mean velocity [u, v].
    #[serde(default)]
    pub velocity: Option<[f64; 2]>,
    /// Static pressure (pressure outlet only).
    #[serde(default)]
    pub pressure: Option<f64>,
    /// Inlet spatial profile (inlet only).
    #[serde(default)]
    pub profile: Option<ProfileParams>,
    /// Angular velocity [rad/s] (rotating_wall only).
    #[serde(default)]
    pub omega: Option<f64>,
    /// Rotation centre [x, y] (rotating_wall only).
    #[serde(default)]
    pub centre: Option<[f64; 2]>,
}

/// MRF rotating-zone parameters (Phase 5 absolute-velocity MRF).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct MrfParams {
    /// Name of the rotating cell zone.
    pub zone_name: String,
    /// Angular velocity about z [rad/s].
    pub omega: f64,
    /// Rotation centre [x, y].
    #[serde(default)]
    pub centre: Option<[f64; 2]>,
    /// Wall patches rigidly rotating with the zone (e.g. ["blades"]).
    #[serde(default)]
    pub rotating_wall_patches: Option<Vec<String>>,
}

/// Case definition parameters. Every field is optional and falls back to
/// the shared `CaseDefinition` defaults (identical to the CLI), notably
/// `pressure_inner_tolerance = 0.05` and steady `limiter_k = 5.0`.
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CaseParams {
    /// Human-readable case name.
    pub name: Option<String>,
    /// steady / transient (transient PIMPLE, Phase 4).
    pub solver: Option<String>,
    /// Density rho [kg/m^3].
    pub density: Option<f64>,
    /// Dynamic viscosity mu [Pa*s].
    pub dynamic_viscosity: Option<f64>,
    /// Inlet velocity [u, v] [m/s].
    pub inlet_velocity: Option<[f64; 2]>,
    /// Inner pressure PCG relative tolerance (default 0.05).
    pub pressure_inner_tolerance: Option<f64>,
    /// auto (default; ic0 small meshes, amg >= 8k cells) / ic0 / amg / jacobi.
    pub pressure_preconditioner: Option<String>,
    /// Solver worker threads (default auto, capped at 4; 1 = serial).
    pub num_threads: Option<usize>,
    /// Momentum under-relaxation (default 0.7).
    pub momentum_under_relaxation: Option<f64>,
    /// Pressure under-relaxation (default 0.3).
    pub pressure_under_relaxation: Option<f64>,
    /// Venkatakrishnan limiter constant (default auto: 5.0 steady / 1.0 transient).
    pub limiter_k: Option<f64>,
    /// Maximum outer iterations (steady total / transient PIMPLE outer
    /// iterations per step; default 1000).
    pub max_iterations: Option<u64>,
    /// Normalised-residual convergence target (default 1e-6).
    pub residual_tolerance: Option<f64>,
    /// backward_euler / bdf2 (default bdf2; transient only).
    pub time_scheme: Option<String>,
    /// Fixed time step [s] (transient only).
    pub time_step: Option<f64>,
    /// End time [s] (transient only).
    pub end_time: Option<f64>,
    /// Adaptive time stepping towards target_cfl (transient, Phase 7).
    pub adaptive_dt: Option<bool>,
    /// Target maximum cell CFL for adaptive stepping (default 1.0).
    pub target_cfl: Option<f64>,
    /// Minimum adaptive time step [s].
    pub min_dt: Option<f64>,
    /// Maximum adaptive time step [s].
    pub max_dt: Option<f64>,
    /// Maximum per-step dt growth factor (default 1.2).
    pub max_growth_factor: Option<f64>,
    /// Snapshot interval [s] (transient; enables PVD + animation).
    pub snapshot_interval: Option<f64>,
    /// Wall patch for the per-step force history (default first wall).
    pub force_patch: Option<String>,
    /// Initial velocity [u, v] (default inlet velocity).
    pub initial_velocity: Option<[f64; 2]>,
    /// MRF rotating-zone settings (Phase 5).
    pub mrf: Option<MrfParams>,
    /// Per-patch boundary assignments (empty = name-based inference).
    pub boundaries: Option<Vec<BoundaryParams>>,
    /// Reference length for force coefficients (default 1).
    pub reference_length: Option<f64>,
    /// Reference velocity (default: inlet velocity magnitude).
    pub reference_velocity: Option<f64>,
}

impl CaseParams {
    /// Convert to the shared case definition, applying shared defaults.
    pub fn into_definition(self) -> McpResult<CaseDefinition> {
        let mut case = CaseDefinition::default();
        if let Some(name) = self.name {
            case.name = name;
        }
        if let Some(solver) = self.solver.as_deref() {
            case.solver = match solver {
                "steady" => SolverKind::Steady,
                "transient" => SolverKind::Transient,
                other => {
                    return Err(McpError::InvalidConfig(format!(
                        "solver must be steady|transient, got `{other}`"
                    )));
                }
            };
        }
        if let Some(value) = self.density {
            case.density = value;
        }
        if let Some(value) = self.dynamic_viscosity {
            case.dynamic_viscosity = value;
        }
        if let Some(value) = self.inlet_velocity {
            case.inlet_velocity = value;
        }
        if let Some(value) = self.pressure_inner_tolerance {
            case.pressure_inner_tolerance = value;
        }
        if let Some(preconditioner) = self.pressure_preconditioner.as_deref() {
            case.pressure_preconditioner = match preconditioner {
                "auto" => cfd_core::PreconditionerKind::Auto,
                "ic0" => cfd_core::PreconditionerKind::Ic0,
                "amg" => cfd_core::PreconditionerKind::Amg,
                "jacobi" => cfd_core::PreconditionerKind::Jacobi,
                other => {
                    return Err(McpError::InvalidConfig(format!(
                        "pressure_preconditioner must be auto|ic0|amg|jacobi, got `{other}`"
                    )));
                }
            };
        }
        if let Some(value) = self.momentum_under_relaxation {
            case.momentum_under_relaxation = value;
        }
        if let Some(value) = self.pressure_under_relaxation {
            case.pressure_under_relaxation = value;
        }
        if self.limiter_k.is_some() {
            case.limiter_k = self.limiter_k;
        }
        if let Some(value) = self.max_iterations {
            case.max_iterations = value;
        }
        if let Some(value) = self.residual_tolerance {
            case.residual_tolerance = value;
        }
        if let Some(scheme) = self.time_scheme.as_deref() {
            case.time_scheme = match scheme {
                "backward_euler" => TimeScheme::BackwardEuler,
                "bdf2" => TimeScheme::Bdf2,
                other => {
                    return Err(McpError::InvalidConfig(format!(
                        "time_scheme must be backward_euler|bdf2, got `{other}`"
                    )));
                }
            };
        }
        if self.num_threads.is_some() {
            case.num_threads = self.num_threads;
        }
        if let Some(value) = self.adaptive_dt {
            case.adaptive_dt = value;
        }
        if let Some(value) = self.target_cfl {
            case.target_cfl = value;
        }
        case.min_dt = self.min_dt;
        case.max_dt = self.max_dt;
        if let Some(value) = self.max_growth_factor {
            case.max_growth_factor = value;
        }
        case.time_step = self.time_step;
        case.end_time = self.end_time;
        case.snapshot_interval = self.snapshot_interval;
        case.force_patch = self.force_patch;
        case.initial_velocity = self.initial_velocity;
        if let Some(mrf) = self.mrf {
            case.mrf = Some(MrfSettings {
                zone_name: mrf.zone_name,
                omega: mrf.omega,
                centre: mrf.centre.unwrap_or([0.0, 0.0]),
                rotating_wall_patches: mrf.rotating_wall_patches.unwrap_or_default(),
            });
        }
        if let Some(boundaries) = self.boundaries {
            let mut converted = Vec::with_capacity(boundaries.len());
            for boundary in boundaries {
                let kind = match boundary.kind.as_deref().unwrap_or("wall") {
                    "wall" => BoundaryKind::Wall,
                    "inlet" => BoundaryKind::Inlet,
                    "pressure_outlet" => BoundaryKind::PressureOutlet,
                    "symmetry" => BoundaryKind::Symmetry,
                    "rotating_wall" => BoundaryKind::RotatingWall,
                    other => {
                        return Err(McpError::InvalidConfig(format!(
                            "boundary kind must be wall|inlet|pressure_outlet|symmetry|rotating_wall, got `{other}`"
                        )));
                    }
                };
                let profile = match boundary.profile {
                    None => InletProfileKind::Uniform,
                    Some(profile) => match profile.kind.as_deref().unwrap_or("uniform") {
                        "uniform" => InletProfileKind::Uniform,
                        "parabolic_y" => InletProfileKind::ParabolicY {
                            y_min: profile.y_min.ok_or_else(|| {
                                McpError::InvalidConfig(
                                    "parabolic_y profile needs y_min/y_max".to_owned(),
                                )
                            })?,
                            y_max: profile.y_max.ok_or_else(|| {
                                McpError::InvalidConfig(
                                    "parabolic_y profile needs y_min/y_max".to_owned(),
                                )
                            })?,
                        },
                        "parabolic_x" => InletProfileKind::ParabolicX {
                            x_min: profile.x_min.ok_or_else(|| {
                                McpError::InvalidConfig(
                                    "parabolic_x profile needs x_min/x_max".to_owned(),
                                )
                            })?,
                            x_max: profile.x_max.ok_or_else(|| {
                                McpError::InvalidConfig(
                                    "parabolic_x profile needs x_min/x_max".to_owned(),
                                )
                            })?,
                        },
                        "radial" => InletProfileKind::Radial {
                            centre: profile.centre.unwrap_or([0.0, 0.0]),
                        },
                        other => {
                            return Err(McpError::InvalidConfig(format!(
                                "profile kind must be uniform|parabolic_y|parabolic_x|radial, got `{other}`"
                            )));
                        }
                    },
                };
                converted.push(BoundaryPatchDefinition {
                    name: boundary.name,
                    kind,
                    velocity: boundary.velocity.unwrap_or([0.0, 0.0]),
                    pressure: boundary.pressure.unwrap_or(0.0),
                    profile,
                    omega: boundary.omega.unwrap_or(0.0),
                    centre: boundary.centre.unwrap_or([0.0, 0.0]),
                });
            }
            case.boundaries = converted;
        }
        if let Some(value) = self.reference_length {
            case.reference_length = value;
        }
        if self.reference_velocity.is_some() {
            case.reference_velocity = self.reference_velocity;
        }
        case.normalize();
        case.validate()?;
        Ok(case)
    }
}

/// Parameters of `inspect_mesh`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct InspectMeshParams {
    /// Mesh id from `generate_mesh` (either this or `mesh_path`).
    #[serde(default)]
    pub mesh_id: Option<String>,
    /// Path to a Gmsh `.msh` file.
    #[serde(default)]
    pub mesh_path: Option<String>,
}

/// Parameters of `create_or_update_case`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct CreateOrUpdateCaseParams {
    /// Existing case id to update/reset (omit to create a new case).
    #[serde(default)]
    pub case_id: Option<String>,
    /// Mesh id from `generate_mesh` (either this or `mesh_path`).
    #[serde(default)]
    pub mesh_id: Option<String>,
    /// Path to a Gmsh `.msh` file.
    #[serde(default)]
    pub mesh_path: Option<String>,
    /// Case definition fields (shared defaults apply).
    #[serde(default)]
    pub case: CaseParams,
}

/// Parameters of `start_simulation`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct StartSimulationParams {
    /// Case id to start (must be in `created` state).
    pub case_id: String,
    /// Solve timeout [s] (default 1800); on expiry the solve is cancelled
    /// and the case ends `failed` with a timeout error.
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
}

/// Parameters naming one case.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct CaseIdParams {
    /// Case id.
    pub case_id: String,
}

/// Parameters of `list_cases` (no fields).
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ListCasesParams {}

/// Parameters of `compare_cases`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct CompareCasesParams {
    /// Case ids to compare, in table order (at least one).
    pub case_ids: Vec<String>,
    /// Wall patch for Cd/Cl (default: case force_patch, else
    /// cylinder/blades/body/wall, else first wall patch).
    #[serde(default)]
    pub force_patch: Option<String>,
    /// Multiplier for Cd/Cl on symmetry domains (e.g. 2.0 for a mirror
    /// half-domain cylinder). Default 1.0.
    #[serde(default)]
    pub symmetry_multiplier: Option<f64>,
}

/// Parameters of `query_wall_forces`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct QueryWallForcesParams {
    /// Case id with a completed result.
    pub case_id: String,
    /// Wall patch name (omit for all wall patches).
    #[serde(default)]
    pub patch: Option<String>,
    /// Multiplier applied to force/coefficients for symmetry domains
    /// (e.g. 2.0 for a mirror half-domain cylinder). Default 1.0.
    #[serde(default)]
    pub symmetry_multiplier: Option<f64>,
}

/// Parameters of `query_wall_torque`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct QueryWallTorqueParams {
    /// Case id with a completed result.
    pub case_id: String,
    /// Wall patch name.
    pub patch: String,
    /// Torque centre [x, y] (default [0, 0]).
    #[serde(default)]
    pub centre: Option<[f64; 2]>,
    /// Wall angular velocity [rad/s] for the -mu*omega curvature
    /// correction (default 0).
    #[serde(default)]
    pub omega: Option<f64>,
    /// Symmetry multiplier (default 1.0).
    #[serde(default)]
    pub symmetry_multiplier: Option<f64>,
}

/// Parameters of `sample_line`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct SampleLineParams {
    /// Case id with a completed result.
    pub case_id: String,
    /// Segment start [x, y].
    pub start: [f64; 2],
    /// Segment end [x, y].
    pub end: [f64; 2],
    /// Number of sample points (default 50).
    #[serde(default)]
    pub n_points: Option<u64>,
}

/// Parameters of `get_centerline_profile`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct CenterlineParams {
    /// Case id with a completed result.
    pub case_id: String,
    /// Fixed y coordinate of the horizontal profile (default domain mid-y).
    #[serde(default)]
    pub position: Option<f64>,
    /// Profile x range [min, max] (default domain bounds).
    #[serde(default)]
    pub x_range: Option<[f64; 2]>,
    /// Number of sample points (default 100).
    #[serde(default)]
    pub n_points: Option<u64>,
}

/// Parameters of `export_case_result`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ExportCaseParams {
    /// Case id with a completed result.
    pub case_id: String,
    /// vtu (default) / vtk / pvd (transient snapshot series).
    #[serde(default)]
    pub format: Option<String>,
    /// Explicit output path (default `<case work_dir>/result.<format>`).
    #[serde(default)]
    pub output_path: Option<String>,
}

/// The openflow-rs MCP server (rmcp stdio).
#[derive(Clone)]
pub struct OpenFlowMcp {
    config: McpConfig,
    manager: SharedCaseManager,
    #[allow(dead_code)]
    tool_router: ToolRouter<Self>,
}

impl std::fmt::Debug for OpenFlowMcp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenFlowMcp")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OpenFlowMcp {
    /// Create a server from configuration.
    pub fn new(config: McpConfig) -> Self {
        let manager = Arc::new(std::sync::Mutex::new(CaseManager::new(
            config.cases_dir.clone(),
        )));
        Self {
            config,
            manager,
            tool_router: Self::tool_router(),
        }
    }

    fn case_record(&self, case_id: &str) -> McpResult<CaseRecord> {
        let guard = lock_manager(&self.manager)?;
        Ok(guard.get_case(case_id)?.clone())
    }

    fn resolve_mesh(
        &self,
        mesh_id: Option<&str>,
        mesh_path: Option<&str>,
    ) -> McpResult<(Option<String>, PathBuf)> {
        match (mesh_id, mesh_path) {
            (Some(id), _) => {
                let guard = lock_manager(&self.manager)?;
                let mesh = guard.get_mesh(id)?;
                Ok((Some(id.to_owned()), mesh.path.clone()))
            }
            (None, Some(path)) => Ok((None, PathBuf::from(path))),
            (None, None) => Err(McpError::InvalidConfig(
                "mesh_id or mesh_path is required".to_owned(),
            )),
        }
    }
}

#[tool_router]
impl OpenFlowMcp {
    /// Generate a mesh from a template (channel/backward_step/cylinder/
    /// impeller) or a custom Gmsh .geo script, via the Python gmsh
    /// subprocess. Returns mesh_id, path and inspection summary.
    #[tool(
        description = "Generate a mesh from a template (channel/backward_step/cylinder/impeller) or custom .geo via Python gmsh"
    )]
    async fn generate_mesh(
        &self,
        Parameters(params): Parameters<GenerateMeshParams>,
    ) -> ToolResult {
        let template = MeshTemplate::from_name(&params.template).ok_or_else(|| {
            to_error_data(McpError::InvalidConfig(format!(
                "unknown mesh template `{}` (channel/backward_step/cylinder/impeller/custom_geo)",
                params.template
            )))
        })?;
        let mesh_id = {
            let mut guard = lock_manager(&self.manager).map_err(to_error_data)?;
            guard.allocate_mesh_id()
        };
        let output_path = match &params.output_path {
            Some(path) => PathBuf::from(path),
            None => default_mesh_path(&self.config, &mesh_id),
        };
        let config = self.config.clone();
        let parameters = params.parameters.clone();
        let summary = tokio::task::spawn_blocking(move || {
            generate_mesh_blocking(&config, template, &parameters, &output_path)
        })
        .await
        .map_err(|e| to_error_data(McpError::TaskFailed(e.to_string())))?
        .map_err(to_error_data)?;
        let mesh_path = summary["mesh_path"].as_str().unwrap_or_default().to_owned();
        {
            let mut guard = lock_manager(&self.manager).map_err(to_error_data)?;
            guard.register_mesh(MeshRecord {
                id: mesh_id.clone(),
                template: template.name().to_owned(),
                path: PathBuf::from(&mesh_path),
                parameters: serde_json::to_value(&params.parameters).unwrap_or(Value::Null),
            });
        }
        let mut out = summary;
        out["mesh_id"] = json!(mesh_id);
        ok(out)
    }

    /// Inspect a mesh: cell counts, type distribution, patches, cell
    /// zones, bounds, max non-orthogonality and aspect ratio.
    #[tool(
        description = "Inspect a mesh (cells, types, patches, cell zones, quality) by mesh_id or mesh_path"
    )]
    async fn inspect_mesh(&self, Parameters(params): Parameters<InspectMeshParams>) -> ToolResult {
        let (mesh_id, mesh_path) = self
            .resolve_mesh(params.mesh_id.as_deref(), params.mesh_path.as_deref())
            .map_err(to_error_data)?;
        let import = tokio::task::spawn_blocking(move || {
            cfd_io::read_gmsh_msh(&mesh_path, &CaseDefinition::default())
                .map(|import| (mesh_path, import))
        })
        .await
        .map_err(|e| to_error_data(McpError::TaskFailed(e.to_string())))?
        .map_err(|e| to_error_data(McpError::Io(e)))?;
        let (mesh_path, import) = import;
        let mut summary = mesh_summary_json(&import);
        summary["mesh_id"] = json!(mesh_id);
        summary["mesh_path"] = json!(mesh_path.display().to_string());
        ok(summary)
    }

    /// Create a new case (unique case_id + work directory with case.toml
    /// and summary.json) or update/reset an existing non-running case.
    #[tool(
        description = "Create or update a case from mesh_id/mesh_path with shared CaseDefinition defaults"
    )]
    async fn create_or_update_case(
        &self,
        Parameters(params): Parameters<CreateOrUpdateCaseParams>,
    ) -> ToolResult {
        let definition = params.case.into_definition().map_err(to_error_data)?;
        let (mesh_id, mesh_path) = self
            .resolve_mesh(params.mesh_id.as_deref(), params.mesh_path.as_deref())
            .map_err(to_error_data)?;
        if !mesh_path.is_file() {
            return Err(to_error_data(McpError::InvalidConfig(format!(
                "mesh file does not exist: {}",
                mesh_path.display()
            ))));
        }
        let mut guard = lock_manager(&self.manager).map_err(to_error_data)?;
        let case_id = match &params.case_id {
            Some(case_id) => {
                guard
                    .update_case(case_id, definition, mesh_id, mesh_path)
                    .map_err(to_error_data)?;
                case_id.clone()
            }
            None => guard
                .create_case(definition, mesh_id, mesh_path)
                .map_err(to_error_data)?,
        };
        let record = guard.get_case(&case_id).map_err(to_error_data)?;
        let mut status = record.status_json();
        status["case_toml"] = json!(record.work_dir.join("case.toml").display().to_string());
        status["summary_json"] = json!(record.work_dir.join("summary.json").display().to_string());
        ok(status)
    }

    /// Start a case asynchronously in the background. Returns immediately;
    /// poll get_case_status, cancel with cancel_simulation. When the
    /// request carries a progressToken, notifications/progress are pushed.
    #[tool(
        description = "Start a case asynchronously (background solve, timeout, cancellation, progress notifications)"
    )]
    async fn start_simulation(
        &self,
        Parameters(params): Parameters<StartSimulationParams>,
        meta: RequestMetaObject,
        peer: Peer<RoleServer>,
    ) -> ToolResult {
        let timeout = params.timeout_seconds.unwrap_or(DEFAULT_TIMEOUT_SECONDS);
        let status = start_case(
            Arc::clone(&self.manager),
            &params.case_id,
            timeout,
            Some(peer),
            meta.get_progress_token(),
        )
        .map_err(to_error_data)?;
        ok(status)
    }

    /// Query a case state and latest progress without blocking.
    #[tool(description = "Query case state and latest progress (non-blocking)")]
    async fn get_case_status(&self, Parameters(params): Parameters<CaseIdParams>) -> ToolResult {
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        ok(record.status_json())
    }

    /// Cancel a running case through its SolveControl token.
    #[tool(
        description = "Cancel a running case (state becomes cancelled once the solver observes the token)"
    )]
    async fn cancel_simulation(&self, Parameters(params): Parameters<CaseIdParams>) -> ToolResult {
        let status = cancel_case(&self.manager, &params.case_id).map_err(to_error_data)?;
        ok(status)
    }

    /// List all known cases and meshes with their states.
    #[tool(description = "List all cases (with states) and generated meshes")]
    async fn list_cases(&self, Parameters(_params): Parameters<ListCasesParams>) -> ToolResult {
        let guard = lock_manager(&self.manager).map_err(to_error_data)?;
        let cases: Vec<Value> = guard
            .list_case_ids()
            .iter()
            .filter_map(|id| guard.get_case(id).ok())
            .map(CaseRecord::status_json)
            .collect();
        let meshes: Vec<Value> = guard
            .list_mesh_ids()
            .iter()
            .filter_map(|id| guard.get_mesh(id).ok())
            .map(|mesh| {
                json!({
                    "mesh_id": mesh.id,
                    "template": mesh.template,
                    "mesh_path": mesh.path.display().to_string(),
                })
            })
            .collect();
        ok(json!({"cases": cases, "meshes": meshes}))
    }

    /// Compare several cases side by side: mesh size, convergence,
    /// iterations/time, Cd/Cl/St, pump metrics (Q, delta_p_total, Tz,
    /// eta for MRF cases), outlet backflow and mass imbalance.
    /// Inapplicable metrics are null; unfinished cases report state.
    #[tool(
        description = "Compare cases side by side (mesh/convergence/Cd/Cl/St/Q/delta_p_total/Tz/eta/backflow/mass imbalance); null for inapplicable metrics"
    )]
    async fn compare_cases(
        &self,
        Parameters(params): Parameters<CompareCasesParams>,
    ) -> ToolResult {
        if params.case_ids.is_empty() {
            return Err(to_error_data(McpError::InvalidConfig(
                "compare_cases needs at least one case_id".to_owned(),
            )));
        }
        let multiplier = params.symmetry_multiplier.unwrap_or(1.0);
        if !(multiplier.is_finite() && multiplier > 0.0) {
            return Err(to_error_data(McpError::InvalidConfig(
                "symmetry_multiplier must be finite and > 0".to_owned(),
            )));
        }
        let records = {
            let guard = lock_manager(&self.manager).map_err(to_error_data)?;
            let mut records = Vec::with_capacity(params.case_ids.len());
            for case_id in &params.case_ids {
                records.push(guard.get_case(case_id).map_err(to_error_data)?.clone());
            }
            records
        };
        ok(compare_cases_json(
            &records,
            params.force_patch.as_deref(),
            multiplier,
        ))
    }

    /// Wall force on a patch (fluid-on-wall: Fx > 0 is drag) with Cd/Cl.
    #[tool(
        description = "Query wall forces and Cd/Cl for a completed case (fluid-on-wall sign, Fx>0 drag)"
    )]
    async fn query_wall_forces(
        &self,
        Parameters(params): Parameters<QueryWallForcesParams>,
    ) -> ToolResult {
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        let data = record.completed_result().map_err(to_error_data)?;
        let multiplier = params.symmetry_multiplier.unwrap_or(1.0);
        if !(multiplier.is_finite() && multiplier > 0.0) {
            return Err(to_error_data(McpError::InvalidConfig(
                "symmetry_multiplier must be finite and > 0".to_owned(),
            )));
        }
        let mesh = &data.import.mesh;
        let reference_velocity = record.definition.effective_reference_velocity();
        let mut patches = serde_json::Map::new();
        for patch in mesh.patches() {
            if !patch.bc.is_wall() {
                continue;
            }
            if let Some(wanted) = &params.patch {
                if &patch.name != wanted {
                    continue;
                }
            }
            let force = wall_force(
                mesh,
                &patch.name,
                &data.result.u,
                &data.result.v,
                &data.result.p,
                record.definition.dynamic_viscosity,
            )
            .map_err(|e| to_error_data(McpError::Core(e)))?;
            patches.insert(
                patch.name.clone(),
                json!({
                    "force": [force.force[0] * multiplier, force.force[1] * multiplier],
                    "pressure_force": [
                        force.pressure_force[0] * multiplier,
                        force.pressure_force[1] * multiplier,
                    ],
                    "viscous_force": [
                        force.viscous_force[0] * multiplier,
                        force.viscous_force[1] * multiplier,
                    ],
                    "raw_force": force.force,
                    "cd": multiplier * force.drag_coefficient(
                        record.definition.density,
                        reference_velocity,
                        record.definition.reference_length),
                    "cl": multiplier * force.lift_coefficient(
                        record.definition.density,
                        reference_velocity,
                        record.definition.reference_length),
                }),
            );
        }
        if patches.is_empty() {
            return Err(to_error_data(McpError::InvalidConfig(format!(
                "no wall patch{} in case {}",
                params
                    .patch
                    .as_ref()
                    .map(|name| format!(" named `{name}`"))
                    .unwrap_or_default(),
                params.case_id
            ))));
        }
        let force_history = data.transient.as_ref().map(|transient| {
            json!({
                "force_patch": transient.force_patch,
                "samples": transient.force_history.iter().map(|sample| json!({
                    "step": sample.step, "time": sample.time,
                    "fx": sample.fx * multiplier, "fy": sample.fy * multiplier,
                    "cd": sample.cd * multiplier, "cl": sample.cl * multiplier,
                })).collect::<Vec<_>>(),
            })
        });
        ok(json!({
            "case_id": params.case_id,
            "symmetry_multiplier": multiplier,
            "reference_velocity": reference_velocity,
            "reference_length": record.definition.reference_length,
            "density": record.definition.density,
            "wall_forces": patches,
            "force_history": force_history,
        }))
    }

    /// Wall torque about a centre, incl. the -mu*omega curvature
    /// correction for rotating walls.
    #[tool(description = "Query wall torque about a centre incl. -mu*omega curvature correction")]
    async fn query_wall_torque(
        &self,
        Parameters(params): Parameters<QueryWallTorqueParams>,
    ) -> ToolResult {
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        let data = record.completed_result().map_err(to_error_data)?;
        // Defaults: explicit params, else the case MRF rotation, else the
        // patch's own RotatingWall data (handled in wall_torque).
        let centre = params
            .centre
            .or_else(|| record.definition.mrf.as_ref().map(|m| m.centre))
            .unwrap_or([0.0, 0.0]);
        let omega = params.omega.unwrap_or(0.0);
        let multiplier = params.symmetry_multiplier.unwrap_or(1.0);
        let torque = wall_torque(
            &data.import.mesh,
            &params.patch,
            &data.result.u,
            &data.result.v,
            &data.result.p,
            record.definition.dynamic_viscosity,
            WallRotation { centre, omega },
        )
        .map_err(|e| to_error_data(McpError::Core(e)))?;
        ok(json!({
            "case_id": params.case_id,
            "patch": params.patch,
            "centre": centre,
            "omega": omega,
            "symmetry_multiplier": multiplier,
            "torque_z": torque * multiplier,
            "raw_torque_z": torque,
        }))
    }

    /// Sample u/v/p along a line segment (nearest-cell LSQ reconstruction).
    #[tool(description = "Sample u/v/p along a line segment of a completed case")]
    async fn sample_line(&self, Parameters(params): Parameters<SampleLineParams>) -> ToolResult {
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        let data = record.completed_result().map_err(to_error_data)?;
        let n = params.n_points.unwrap_or(50).clamp(2, 100_000) as usize;
        let points: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let t = i as f64 / (n - 1) as f64;
                [
                    params.start[0] + (params.end[0] - params.start[0]) * t,
                    params.start[1] + (params.end[1] - params.start[1]) * t,
                ]
            })
            .collect();
        let samples = sample_field(
            &data.import.mesh,
            &data.result.u,
            &data.result.v,
            &data.result.p,
            &points,
        )
        .map_err(to_error_data)?;
        ok(json!({
            "case_id": params.case_id,
            "start": params.start,
            "end": params.end,
            "samples": samples,
        }))
    }

    /// Horizontal centreline profile u(x), v(x), p(x) at a fixed y.
    #[tool(description = "Centreline profile along x at fixed y (default domain mid-y)")]
    async fn get_centerline_profile(
        &self,
        Parameters(params): Parameters<CenterlineParams>,
    ) -> ToolResult {
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        let data = record.completed_result().map_err(to_error_data)?;
        let mesh = &data.import.mesh;
        let mut bounds_min = [f64::INFINITY; 2];
        let mut bounds_max = [f64::NEG_INFINITY; 2];
        for node in mesh.nodes() {
            for axis in 0..2 {
                bounds_min[axis] = bounds_min[axis].min(node[axis]);
                bounds_max[axis] = bounds_max[axis].max(node[axis]);
            }
        }
        let y = params
            .position
            .unwrap_or(0.5 * (bounds_min[1] + bounds_max[1]));
        let (x_lo, x_hi) = match params.x_range {
            Some([lo, hi]) if hi > lo => (lo, hi),
            Some(_) => {
                return Err(to_error_data(McpError::InvalidConfig(
                    "x_range must satisfy min < max".to_owned(),
                )));
            }
            None => (bounds_min[0], bounds_max[0]),
        };
        let n = params.n_points.unwrap_or(100).clamp(2, 100_000) as usize;
        let points: Vec<[f64; 2]> = (0..n)
            .map(|i| [x_lo + (x_hi - x_lo) * i as f64 / (n - 1) as f64, y])
            .collect();
        let samples = sample_field(
            mesh,
            &data.result.u,
            &data.result.v,
            &data.result.p,
            &points,
        )
        .map_err(to_error_data)?;
        let u_min = samples
            .iter()
            .filter_map(|s| s["u"].as_f64())
            .fold(f64::INFINITY, f64::min);
        let u_max = samples
            .iter()
            .filter_map(|s| s["u"].as_f64())
            .fold(f64::NEG_INFINITY, f64::max);
        ok(json!({
            "case_id": params.case_id,
            "position_y": y,
            "x_range": [x_lo, x_hi],
            "u_min": u_min,
            "u_max": u_max,
            "samples": samples,
        }))
    }

    /// Export a completed case result as VTU/VTK, or the transient
    /// snapshot series as a ParaView PVD collection (+ step_XXXX.vtu).
    #[tool(
        description = "Export completed case result as VTU, legacy VTK, or PVD snapshot series (transient)"
    )]
    async fn export_case_result(
        &self,
        Parameters(params): Parameters<ExportCaseParams>,
    ) -> ToolResult {
        let format = params.format.as_deref().unwrap_or("vtu").to_lowercase();
        if format != "vtu" && format != "vtk" && format != "pvd" {
            return Err(to_error_data(McpError::InvalidConfig(format!(
                "export format must be vtu|vtk|pvd, got `{format}`"
            ))));
        }
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        let data = record.completed_result().map_err(to_error_data)?;
        let output_path = match &params.output_path {
            Some(path) => PathBuf::from(path),
            None => record.work_dir.join(format!("result.{format}")),
        };
        if format == "pvd" {
            let transient = data.transient.as_ref().ok_or_else(|| {
                to_error_data(McpError::InvalidConfig(
                    "pvd export needs a transient case with snapshots                      (set snapshot_interval on the case)"
                        .to_owned(),
                ))
            })?;
            if transient.snapshots.is_empty() {
                return Err(to_error_data(McpError::InvalidConfig(
                    "pvd export: case stored no snapshots (set snapshot_interval)".to_owned(),
                )));
            }
            let parent = output_path
                .parent()
                .map(|path| path.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("."));
            let mut entries = Vec::with_capacity(transient.snapshots.len());
            for snapshot in &transient.snapshots {
                let file_name = cfd_io::snapshot_file_name(snapshot.step as u64);
                let path = parent.join("snapshots").join(&file_name);
                cfd_io::write_vtu(
                    &path,
                    &data.import.mesh,
                    &snapshot.u,
                    &snapshot.v,
                    &snapshot.p,
                )
                .map_err(|e| to_error_data(McpError::Io(e)))?;
                entries.push(cfd_io::PvdEntry {
                    timestep: snapshot.time,
                    file: format!("snapshots/{}", file_name.display()),
                });
            }
            cfd_io::write_pvd(&output_path, &entries)
                .map_err(|e| to_error_data(McpError::Io(e)))?;
            let bytes = std::fs::metadata(&output_path)
                .map(|m| m.len())
                .unwrap_or(0);
            return ok(json!({
                "case_id": params.case_id,
                "format": format,
                "output_path": output_path.display().to_string(),
                "file_bytes": bytes,
                "cells": data.import.mesh.n_cells(),
                "snapshots": entries.len(),
                "entries": entries.iter().map(|entry| json!({
                    "timestep": entry.timestep, "file": entry.file,
                })).collect::<Vec<_>>(),
            }));
        }
        let write_result = if format == "vtu" {
            cfd_io::write_vtu(
                &output_path,
                &data.import.mesh,
                &data.result.u,
                &data.result.v,
                &data.result.p,
            )
        } else {
            cfd_io::write_vtk_legacy(
                &output_path,
                &data.import.mesh,
                &data.result.u,
                &data.result.v,
                &data.result.p,
            )
        };
        write_result.map_err(|e| to_error_data(McpError::Io(e)))?;
        let bytes = std::fs::metadata(&output_path)
            .map(|m| m.len())
            .unwrap_or(0);
        ok(json!({
            "case_id": params.case_id,
            "format": format,
            "output_path": output_path.display().to_string(),
            "file_bytes": bytes,
            "cells": data.import.mesh.n_cells(),
        }))
    }

    /// Render a completed case with headless matplotlib (velocity /
    /// pressure / streamlines / residuals / centerline / vorticity /
    /// force_history PNG, animation GIF for transient cases).
    #[tool(
        description = "Render completed case via matplotlib (velocity/pressure/streamlines/residuals/centerline/vorticity/force_history/animation GIF)"
    )]
    async fn render_case_result(
        &self,
        Parameters(params): Parameters<RenderCaseParams>,
    ) -> ToolResult {
        let record = self.case_record(&params.case_id).map_err(to_error_data)?;
        let config = self.config.clone();
        let rendered =
            tokio::task::spawn_blocking(move || render_case_blocking(&config, &record, &params))
                .await
                .map_err(|e| to_error_data(McpError::TaskFailed(e.to_string())))?
                .map_err(to_error_data)?;
        ok(rendered)
    }
}

#[tool_handler(
    name = "openflow-rs",
    version = "0.7.1",
    instructions = "openflow-rs 2D FVM CFD: generate_mesh -> create_or_update_case -> start_simulation (async, progress/cancel) -> query_wall_forces/query_wall_torque/sample_line/render_case_result. Steady, transient PIMPLE (Phase 4) and MRF rotating-zone (Phase 5, incl. impeller) implemented."
)]
impl ServerHandler for OpenFlowMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(rmcp::model::Implementation::new(
                "openflow-rs",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(
                "openflow-rs 2D FVM CFD: generate_mesh -> create_or_update_case -> \
                 start_simulation (async, progress/cancel) -> query_wall_forces / \
                 query_wall_torque / sample_line / render_case_result. Steady, \
                 transient PIMPLE (Phase 4) and MRF (Phase 5) implemented.",
            )
    }
}

/// Run the stdio MCP server until the client disconnects.
///
/// Stdout carries only JSON-RPC frames (rmcp stdio transport); all
/// diagnostics are written to stderr by the caller/binary.
pub async fn serve_stdio(config: McpConfig) -> Result<(), Box<dyn std::error::Error>> {
    use rmcp::ServiceExt;
    let server = OpenFlowMcp::new(config);
    let service = server.serve(rmcp::transport::stdio()).await?;
    service.waiting().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn catalogue_is_complete_and_unique() {
        assert_eq!(TOOLS.len(), 14);
        let names: BTreeSet<&str> = TOOLS.iter().map(|tool| tool.name).collect();
        assert_eq!(names.len(), TOOLS.len());
        for expected in [
            "generate_mesh",
            "inspect_mesh",
            "create_or_update_case",
            "start_simulation",
            "get_case_status",
            "cancel_simulation",
            "list_cases",
            "query_wall_forces",
            "query_wall_torque",
            "sample_line",
            "get_centerline_profile",
            "export_case_result",
            "render_case_result",
            "compare_cases",
        ] {
            assert!(tool_definition(expected).is_some(), "missing {expected}");
        }
    }

    #[test]
    fn router_registers_all_tools() {
        let router = OpenFlowMcp::tool_router();
        for tool in TOOLS {
            assert!(router.has_route(tool.name), "missing route {}", tool.name);
        }
        assert_eq!(router.list_all().len(), TOOLS.len());
    }

    #[test]
    fn case_params_apply_shared_defaults() -> McpResult<()> {
        let params: CaseParams = serde_json::from_value(json!({
            "name": "cylinder-re20",
            "dynamic_viscosity": 0.05,
            "boundaries": [
                {"name": "inlet", "kind": "inlet", "velocity": [1.0, 0.0]},
                {"name": "cylinder", "kind": "wall"}
            ]
        }))
        .map_err(|e| McpError::InvalidConfig(e.to_string()))?;
        let case = params.into_definition()?;
        assert_eq!(case.pressure_inner_tolerance, 0.05);
        assert_eq!(case.limiter_k, Some(5.0));
        assert_eq!(case.boundaries.len(), 2);
        Ok(())
    }

    #[test]
    fn case_params_reject_unknown_enums() {
        let params: CaseParams =
            serde_json::from_value(json!({"solver": "banana"})).unwrap_or_default();
        assert!(params.into_definition().is_err());
    }
}
