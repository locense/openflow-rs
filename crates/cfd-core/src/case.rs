//! Declarative case definition shared verbatim by the CLI and the MCP layer.
//!
//! This is pure data (serde derives only; no file I/O here — parsing lives in
//! `cfd-io`). Both entry points therefore see identical defaults, which is a
//! hard project constraint.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::linalg::PreconditionerKind;

/// Which solver a case runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SolverKind {
    /// Steady SIMPLE (Phase 1).
    #[default]
    Steady,
    /// Transient PIMPLE (BDF1/BDF2, Phase 4).
    Transient,
}

/// Turbulence closure (Phase 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TurbulenceModel {
    /// Laminar (default; Phase 1-8 behaviour, zero regression).
    #[default]
    Laminar,
    /// Menter k-omega SST two-equation model with automatic wall
    /// treatment (Phase 9).
    KOmegaSst,
}

/// Time-integration scheme for transient cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TimeScheme {
    /// Backward Euler (BDF1).
    BackwardEuler,
    /// Second-order backward differentiation (default; first step is BDF1).
    #[default]
    Bdf2,
}

/// Moving-reference-frame settings for a rotating cell zone (Phase 5).
///
/// Absolute velocity is kept everywhere; inside the rotating zone the solver
/// uses the relative flux and adds only the Coriolis source term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MrfSettings {
    /// Name of the rotating cell zone (Gmsh physical surface).
    pub zone_name: String,
    /// Angular velocity about the z axis [rad/s]; sign gives direction.
    pub omega: f64,
    /// Rotation centre `[x, y]`.
    pub centre: [f64; 2],
    /// Wall patches rigidly rotating with the zone (e.g. impeller
    /// `"blades"`): per-face velocity `omega x r_w`, absolute swept
    /// continuity flux `rho (omega x r_w) . S_w`, zero relative
    /// convective flux.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rotating_wall_patches: Vec<String>,
}

impl Default for MrfSettings {
    fn default() -> Self {
        Self {
            zone_name: String::new(),
            omega: 0.0,
            centre: [0.0, 0.0],
            rotating_wall_patches: Vec::new(),
        }
    }
}

/// Kind of boundary condition assigned to a named mesh patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    /// No-slip / moving wall.
    #[default]
    Wall,
    /// Velocity inlet.
    Inlet,
    /// Pressure outlet (with `inletOutlet` backflow stabilisation).
    PressureOutlet,
    /// Symmetry plane.
    Symmetry,
    /// Rigidly rotating wall (`u_w = omega x (x - centre)`, using the
    /// assignment's `omega`/`centre` fields).
    RotatingWall,
}

/// Spatial profile of an inlet patch velocity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InletProfileKind {
    /// Uniform velocity over the patch.
    #[default]
    Uniform,
    /// Fully developed parabolic profile across `y in [y_min, y_max]`.
    /// The patch velocity is the *mean* velocity; the centreline peak is
    /// 1.5x the mean (plane-channel Poiseuille profile).
    ParabolicY {
        /// Lower wall coordinate.
        y_min: f64,
        /// Upper wall coordinate.
        y_max: f64,
    },
    /// Fully developed parabolic profile across `x in [x_min, x_max]`
    /// (patch velocity is the mean; peak is 1.5x).
    ParabolicX {
        /// Lower wall coordinate.
        x_min: f64,
        /// Upper wall coordinate.
        x_max: f64,
    },
    /// Radial/tangential profile about `centre` (circular eye inlet of a
    /// centrifugal impeller): the patch velocity is interpreted as
    /// `[u_r, u_theta]` (radial component negative for inflow), so
    /// `u(x) = u_r e_r + u_theta e_theta`.
    Radial {
        /// Centre of the circular inlet `[x, y]`.
        centre: [f64; 2],
    },
}

/// Boundary condition assignment for one named mesh patch (Gmsh physical
/// curve name). Patches not listed in a case fall back to name-based
/// inference in `cfd-io` (`inlet`/`outlet`/`symmetry`, otherwise wall).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoundaryPatchDefinition {
    /// Patch (physical curve) name in the mesh.
    pub name: String,
    /// Boundary condition kind.
    pub kind: BoundaryKind,
    /// Wall velocity, or inlet mean velocity `[u, v]`.
    pub velocity: [f64; 2],
    /// Static pressure (pressure outlet only).
    pub pressure: f64,
    /// Inlet spatial profile (inlet only).
    pub profile: InletProfileKind,
    /// Angular velocity [rad/s] (rotating wall only).
    #[serde(default)]
    pub omega: f64,
    /// Rotation centre `[x, y]` (rotating wall only).
    #[serde(default)]
    pub centre: [f64; 2],
}

impl Default for BoundaryPatchDefinition {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: BoundaryKind::Wall,
            velocity: [0.0, 0.0],
            pressure: 0.0,
            profile: InletProfileKind::Uniform,
            omega: 0.0,
            centre: [0.0, 0.0],
        }
    }
}

impl BoundaryPatchDefinition {
    /// Velocity prescribed at a point on this patch (wall velocity, or the
    /// inlet profile evaluated at the point).
    pub fn velocity_at(&self, point: [f64; 2]) -> [f64; 2] {
        if let InletProfileKind::Radial { centre } = self.profile {
            let r = [point[0] - centre[0], point[1] - centre[1]];
            let norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
            if norm <= 0.0 {
                return [0.0, 0.0];
            }
            let e_r = [r[0] / norm, r[1] / norm];
            let e_t = [-e_r[1], e_r[0]];
            return [
                self.velocity[0] * e_r[0] + self.velocity[1] * e_t[0],
                self.velocity[0] * e_r[1] + self.velocity[1] * e_t[1],
            ];
        }
        let factor = match self.profile {
            InletProfileKind::Uniform => 1.0,
            InletProfileKind::ParabolicY { y_min, y_max } => {
                parabolic_factor(point[1], y_min, y_max)
            }
            InletProfileKind::ParabolicX { x_min, x_max } => {
                parabolic_factor(point[0], x_min, x_max)
            }
            InletProfileKind::Radial { .. } => 1.0,
        };
        [self.velocity[0] * factor, self.velocity[1] * factor]
    }
}

/// `6 * eta * (1 - eta)` with `eta` clamped to `[0, 1]`: unit mean,
/// peak 1.5 at the centreline.
fn parabolic_factor(coord: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    let eta = ((coord - lo) / (hi - lo)).clamp(0.0, 1.0);
    6.0 * eta * (1.0 - eta)
}

/// Declarative definition of one simulation case (`case.toml` / JSON).
///
/// Defaults encode validated project choices, notably:
/// `pressure_inner_tolerance = 0.05` for the IC(0)-preconditioned pressure
/// PCG, and Venkatakrishnan `limiter_k` of 5.0 (steady) / 1.0 (transient).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaseDefinition {
    /// Human-readable case name.
    pub name: String,
    /// Steady or transient solver.
    pub solver: SolverKind,
    /// Path to the mesh file (`.msh`), when the case is mesh-based.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh_path: Option<String>,
    /// Fluid density rho [kg/m^3] (f64 everywhere in this project).
    pub density: f64,
    /// Dynamic viscosity mu [Pa*s].
    pub dynamic_viscosity: f64,
    /// Inlet velocity `[u, v]` [m/s].
    pub inlet_velocity: [f64; 2],
    /// Relative tolerance of the inner pressure PCG iterations.
    pub pressure_inner_tolerance: f64,
    /// Pressure preconditioner: `auto` (default; IC(0) on small
    /// meshes, aggregation AMG at/above 8k cells), `ic0`, `amg`, or
    /// `jacobi` (comparison).
    pub pressure_preconditioner: PreconditionerKind,
    /// Solver worker threads (rayon). `None` = auto
    /// (`min(available cores, 2)`, measured optimum for the
    /// memory-bound operators); `1` forces the serial path.
    /// Small meshes stay serial regardless (parallel threshold).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<usize>,
    /// Momentum under-relaxation factor (SIMPLE/PIMPLE).
    pub momentum_under_relaxation: f64,
    /// Pressure under-relaxation factor (SIMPLE/PIMPLE).
    pub pressure_under_relaxation: f64,
    /// Venkatakrishnan limiter constant. `None` means "auto": 5.0 for steady
    /// cases, 1.0 for transient cases (see [`CaseDefinition::effective_limiter_k`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limiter_k: Option<f64>,
    /// Maximum outer iterations (steady total, or PIMPLE outer
    /// iterations per time step for transient cases).
    pub max_iterations: u64,
    /// Pseudo-transient continuation target cell CFL (steady only,
    /// Phase 8): local time stepping that damps SIMPLE limit cycles
    /// in separated diffuser flows. `None` (default) is classic
    /// steady SIMPLE; typical values 1-10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pseudo_transient_cfl: Option<f64>,
    /// Relative tolerance of the inner momentum BiCGSTAB iterations
    /// (`None` = solver default 1e-4). Tightening can lower the
    /// outer-residual plateau on stiff impeller/diffuser cases.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub momentum_inner_tolerance: Option<f64>,
    /// Non-orthogonal pressure corrector loops (`None` = solver
    /// default; meshes above 10 degrees non-orthogonality always use
    /// at least 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_orthogonal_correctors: Option<usize>,
    /// Normalised-residual convergence target (mesh-refinement independent).
    pub residual_tolerance: f64,
    /// Time scheme (transient cases).
    pub time_scheme: TimeScheme,
    /// Fixed time step [s] (required for transient cases).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_step: Option<f64>,
    /// End time [s] (required for transient cases).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
    /// Adaptive time stepping (transient): adjust `dt` each step
    /// towards `target_cfl` with strict variable-step BDF2
    /// coefficients. `time_step` is then the initial step.
    #[serde(default)]
    pub adaptive_dt: bool,
    /// Target maximum cell CFL for adaptive stepping (default 1.0).
    #[serde(default = "default_target_cfl")]
    pub target_cfl: f64,
    /// Minimum adaptive time step [s] (`None` = `time_step / 100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_dt: Option<f64>,
    /// Maximum adaptive time step [s] (`None` = `10 * time_step`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dt: Option<f64>,
    /// Maximum per-step growth factor of adaptive `dt` (default 1.2;
    /// shrinkage is limited to its reciprocal).
    #[serde(default = "default_max_growth_factor")]
    pub max_growth_factor: f64,
    /// Snapshot interval [s] for transient cases (`None` = no snapshots;
    /// snapshots at t=0, every interval rounded to whole steps, and the
    /// final step, exported as `.pvd` + `step_XXXX.vtu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_interval: Option<f64>,
    /// URANS time-averaging window start [s] (transient, Phase 10):
    /// when set, fields and integral metrics are time-averaged over
    /// `[time_average_start, end_time]` (step-overlap weighted, with
    /// first/second-half means for statistical convergence checks).
    /// `None` (default) disables averaging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_average_start: Option<f64>,
    /// Wall patch whose force history `(t, Fx, Fy, Cd, Cl)` is recorded
    /// every time step (`None` = first wall patch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_patch: Option<String>,
    /// Initial velocity `[u, v]` (`None` = inlet velocity). A transverse
    /// component is a clean way to seed asymmetric wake development.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_velocity: Option<[f64; 2]>,
    /// Turbulence closure: `laminar` (default) or `k_omega_sst`.
    #[serde(default)]
    pub turbulence_model: TurbulenceModel,
    /// Inlet turbulence intensity I (SST only, default 0.05):
    /// `k_in = 1.5 (I U_ref)^2`.
    #[serde(default = "default_turbulence_intensity")]
    pub turbulence_intensity: f64,
    /// Inlet turbulent-to-molecular viscosity ratio mu_t/mu (SST
    /// only, default 10): sets `omega_in = rho k_in / (ratio mu)`.
    #[serde(default = "default_turbulent_viscosity_ratio")]
    pub turbulent_viscosity_ratio: f64,
    /// Optional MRF rotating-zone settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mrf: Option<MrfSettings>,
    /// Per-patch boundary condition assignments (mesh cases). Empty means
    /// name-based inference (`inlet`/`outlet`/`symmetry`, otherwise wall).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundaries: Vec<BoundaryPatchDefinition>,
    /// Reference length for force coefficients (e.g. cylinder diameter).
    pub reference_length: f64,
    /// Reference velocity for force coefficients and residual
    /// normalisation. `None` means the inlet velocity magnitude.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_velocity: Option<f64>,
}

fn default_turbulence_intensity() -> f64 {
    0.05
}

fn default_turbulent_viscosity_ratio() -> f64 {
    10.0
}

fn default_target_cfl() -> f64 {
    1.0
}

fn default_max_growth_factor() -> f64 {
    1.2
}

impl Default for CaseDefinition {
    fn default() -> Self {
        Self {
            name: "unnamed-case".to_owned(),
            solver: SolverKind::Steady,
            mesh_path: None,
            density: 1.0,
            dynamic_viscosity: 0.01,
            inlet_velocity: [1.0, 0.0],
            pressure_inner_tolerance: 0.05,
            pressure_preconditioner: PreconditionerKind::Auto,
            num_threads: None,
            momentum_under_relaxation: 0.7,
            pressure_under_relaxation: 0.3,
            limiter_k: None,
            max_iterations: 1000,
            pseudo_transient_cfl: None,
            momentum_inner_tolerance: None,
            non_orthogonal_correctors: None,
            residual_tolerance: 1.0e-6,
            time_scheme: TimeScheme::Bdf2,
            time_step: None,
            end_time: None,
            adaptive_dt: false,
            target_cfl: 1.0,
            min_dt: None,
            max_dt: None,
            max_growth_factor: 1.2,
            snapshot_interval: None,
            time_average_start: None,
            force_patch: None,
            initial_velocity: None,
            turbulence_model: TurbulenceModel::Laminar,
            turbulence_intensity: 0.05,
            turbulent_viscosity_ratio: 10.0,
            mrf: None,
            boundaries: Vec::new(),
            reference_length: 1.0,
            reference_velocity: None,
        }
    }
}

impl CaseDefinition {
    /// Default case for the given solver kind (shared by CLI and MCP).
    pub fn for_solver(solver: SolverKind) -> Self {
        Self {
            solver,
            ..Self::default()
        }
    }

    /// Effective Venkatakrishnan limiter constant: the explicit value when
    /// set, otherwise 5.0 (steady) / 1.0 (transient).
    pub fn effective_limiter_k(&self) -> f64 {
        self.limiter_k.unwrap_or(match self.solver {
            SolverKind::Steady => 5.0,
            SolverKind::Transient => 1.0,
        })
    }

    /// Boundary assignment for the named patch, if explicitly configured.
    pub fn boundary(&self, name: &str) -> Option<&BoundaryPatchDefinition> {
        self.boundaries.iter().find(|b| b.name == name)
    }

    /// Effective reference velocity: the explicit value, otherwise the
    /// inlet velocity magnitude (falling back to 1.0 for a zero inlet).
    pub fn effective_reference_velocity(&self) -> f64 {
        if let Some(u) = self.reference_velocity {
            return u;
        }
        let mag = (self.inlet_velocity[0].powi(2) + self.inlet_velocity[1].powi(2)).sqrt();
        if mag > 0.0 {
            mag
        } else {
            1.0
        }
    }

    /// Fill in auto defaults (currently `limiter_k`) so a serialised case is
    /// fully explicit and reproducible.
    pub fn normalize(&mut self) {
        if self.limiter_k.is_none() {
            self.limiter_k = Some(self.effective_limiter_k());
        }
    }

    /// Validate physical and numerical parameters.
    pub fn validate(&self) -> CoreResult<()> {
        fn positive(field: &'static str, value: f64) -> CoreResult<()> {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(CoreError::invalid_case(
                    field,
                    format!("must be finite and > 0, got {value}"),
                ))
            }
        }

        if self.name.trim().is_empty() {
            return Err(CoreError::invalid_case("name", "must not be empty"));
        }
        positive("density", self.density)?;
        positive("dynamic_viscosity", self.dynamic_viscosity)?;
        if !self.inlet_velocity.iter().all(|v| v.is_finite()) {
            return Err(CoreError::invalid_case(
                "inlet_velocity",
                "components must be finite",
            ));
        }
        if !(self.pressure_inner_tolerance.is_finite()
            && self.pressure_inner_tolerance > 0.0
            && self.pressure_inner_tolerance < 1.0)
        {
            return Err(CoreError::invalid_case(
                "pressure_inner_tolerance",
                format!("must be in (0, 1), got {}", self.pressure_inner_tolerance),
            ));
        }
        for (field, value) in [
            ("momentum_under_relaxation", self.momentum_under_relaxation),
            ("pressure_under_relaxation", self.pressure_under_relaxation),
        ] {
            if !(value.is_finite() && value > 0.0 && value <= 1.0) {
                return Err(CoreError::invalid_case(
                    field,
                    format!("must be in (0, 1], got {value}"),
                ));
            }
        }
        if let Some(k) = self.limiter_k {
            positive("limiter_k", k)?;
        }
        if let Some(cfl) = self.pseudo_transient_cfl {
            positive("pseudo_transient_cfl", cfl)?;
        }
        if let Some(tol) = self.momentum_inner_tolerance {
            positive("momentum_inner_tolerance", tol)?;
        }
        if self.non_orthogonal_correctors == Some(0) {
            return Err(CoreError::invalid_case(
                "non_orthogonal_correctors",
                "must be >= 1",
            ));
        }
        if self.max_iterations == 0 {
            return Err(CoreError::invalid_case("max_iterations", "must be > 0"));
        }
        positive("residual_tolerance", self.residual_tolerance)?;

        if self.solver == SolverKind::Transient {
            match self.time_step {
                Some(dt) => positive("time_step", dt)?,
                None => {
                    return Err(CoreError::invalid_case(
                        "time_step",
                        "is required for transient cases",
                    ))
                }
            }
            match self.end_time {
                Some(t) => positive("end_time", t)?,
                None => {
                    return Err(CoreError::invalid_case(
                        "end_time",
                        "is required for transient cases",
                    ))
                }
            }
        }

        if let Some(interval) = self.snapshot_interval {
            positive("snapshot_interval", interval)?;
        }
        if let Some(start) = self.time_average_start {
            if !(start.is_finite() && start >= 0.0) {
                return Err(CoreError::invalid_case(
                    "time_average_start",
                    format!("must be finite and >= 0, got {start}"),
                ));
            }
            if let Some(end) = self.end_time {
                if start >= end {
                    return Err(CoreError::invalid_case(
                        "time_average_start",
                        format!("must be < end_time ({end}), got {start}"),
                    ));
                }
            }
        }
        if let Some(name) = &self.force_patch {
            if name.trim().is_empty() {
                return Err(CoreError::invalid_case(
                    "force_patch",
                    "must not be empty when set",
                ));
            }
        }
        if let Some(initial) = self.initial_velocity {
            if !initial.iter().all(|value| value.is_finite()) {
                return Err(CoreError::invalid_case(
                    "initial_velocity",
                    "components must be finite",
                ));
            }
        }
        if let Some(threads) = self.num_threads {
            if threads == 0 || threads > 64 {
                return Err(CoreError::invalid_case(
                    "num_threads",
                    format!("must be in 1..=64, got {threads}"),
                ));
            }
        }
        positive("target_cfl", self.target_cfl)?;
        if !(self.max_growth_factor.is_finite() && self.max_growth_factor >= 1.0) {
            return Err(CoreError::invalid_case(
                "max_growth_factor",
                format!("must be finite and >= 1, got {}", self.max_growth_factor),
            ));
        }
        if let Some(min_dt) = self.min_dt {
            positive("min_dt", min_dt)?;
        }
        if let Some(max_dt) = self.max_dt {
            positive("max_dt", max_dt)?;
        }
        if let (Some(min_dt), Some(max_dt)) = (self.min_dt, self.max_dt) {
            if max_dt < min_dt {
                return Err(CoreError::invalid_case("max_dt", "must be >= min_dt"));
            }
        }
        if !(self.turbulence_intensity.is_finite()
            && self.turbulence_intensity > 0.0
            && self.turbulence_intensity < 1.0)
        {
            return Err(CoreError::invalid_case(
                "turbulence_intensity",
                format!("must be in (0, 1), got {}", self.turbulence_intensity),
            ));
        }
        positive("turbulent_viscosity_ratio", self.turbulent_viscosity_ratio)?;
        positive("reference_length", self.reference_length)?;
        if let Some(u) = self.reference_velocity {
            positive("reference_velocity", u)?;
        }
        for (i, b) in self.boundaries.iter().enumerate() {
            if b.name.trim().is_empty() {
                return Err(CoreError::invalid_case(
                    "boundaries.name",
                    "must not be empty",
                ));
            }
            if self.boundaries[..i]
                .iter()
                .any(|other| other.name == b.name)
            {
                return Err(CoreError::invalid_case(
                    "boundaries.name",
                    format!("duplicate boundary assignment for patch `{}`", b.name),
                ));
            }
            if !b.velocity.iter().all(|v| v.is_finite()) || !b.pressure.is_finite() {
                return Err(CoreError::invalid_case(
                    "boundaries",
                    format!("patch `{}` has non-finite velocity/pressure", b.name),
                ));
            }
            if !b.omega.is_finite() || !b.centre.iter().all(|v| v.is_finite()) {
                return Err(CoreError::invalid_case(
                    "boundaries",
                    format!("patch `{}` has non-finite omega/centre", b.name),
                ));
            }
            let range = match b.profile {
                InletProfileKind::Uniform | InletProfileKind::Radial { .. } => None,
                InletProfileKind::ParabolicY { y_min, y_max } => Some((y_min, y_max)),
                InletProfileKind::ParabolicX { x_min, x_max } => Some((x_min, x_max)),
            };
            if matches!(b.profile, InletProfileKind::Radial { .. }) && b.kind != BoundaryKind::Inlet
            {
                return Err(CoreError::invalid_case(
                    "boundaries.profile",
                    format!("patch `{}`: radial profile is inlet-only", b.name),
                ));
            }
            if let Some((lo, hi)) = range {
                if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                    return Err(CoreError::invalid_case(
                        "boundaries.profile",
                        format!("patch `{}` parabolic range must satisfy hi > lo", b.name),
                    ));
                }
                if b.kind != BoundaryKind::Inlet {
                    return Err(CoreError::invalid_case(
                        "boundaries.profile",
                        format!("patch `{}`: parabolic profile is inlet-only", b.name),
                    ));
                }
            }
        }

        if let Some(mrf) = &self.mrf {
            if mrf.zone_name.trim().is_empty() {
                return Err(CoreError::invalid_case(
                    "mrf.zone_name",
                    "must not be empty when MRF is configured",
                ));
            }
            if !mrf.omega.is_finite() || !mrf.centre.iter().all(|v| v.is_finite()) {
                return Err(CoreError::invalid_case(
                    "mrf",
                    "omega and centre must be finite",
                ));
            }
            for (i, name) in mrf.rotating_wall_patches.iter().enumerate() {
                if name.trim().is_empty() || mrf.rotating_wall_patches[..i].contains(name) {
                    return Err(CoreError::invalid_case(
                        "mrf.rotating_wall_patches",
                        "names must be non-empty and unique",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_encode_validated_choices() {
        let steady = CaseDefinition::default();
        assert_eq!(steady.pressure_inner_tolerance, 0.05);
        assert_eq!(steady.effective_limiter_k(), 5.0);
        assert_eq!(steady.time_scheme, TimeScheme::Bdf2);

        let transient = CaseDefinition::for_solver(SolverKind::Transient);
        assert_eq!(transient.effective_limiter_k(), 1.0);
    }

    #[test]
    fn normalize_makes_limiter_explicit() {
        let mut case = CaseDefinition::for_solver(SolverKind::Transient);
        case.normalize();
        assert_eq!(case.limiter_k, Some(1.0));
    }

    #[test]
    fn validation_rejects_bad_physics() {
        let mut case = CaseDefinition::default();
        assert!(case.validate().is_ok());
        case.density = -1.0;
        assert!(matches!(
            case.validate(),
            Err(CoreError::InvalidCase {
                field: "density",
                ..
            })
        ));
    }

    #[test]
    fn parabolic_inlet_profile_has_unit_mean_and_peak_1p5() {
        let patch = BoundaryPatchDefinition {
            name: "inlet".to_owned(),
            kind: BoundaryKind::Inlet,
            velocity: [2.0, 0.0],
            profile: InletProfileKind::ParabolicY {
                y_min: 1.0,
                y_max: 2.0,
            },
            ..BoundaryPatchDefinition::default()
        };
        assert!(patch.velocity_at([0.0, 1.0])[0].abs() < 1.0e-15);
        assert!((patch.velocity_at([0.0, 1.5])[0] - 3.0).abs() < 1.0e-15);
        // Numerical mean over the inlet height equals the mean velocity.
        let n = 10_000;
        let mean: f64 = (0..n)
            .map(|i| patch.velocity_at([0.0, 1.0 + (i as f64 + 0.5) / n as f64])[0])
            .sum::<f64>()
            / n as f64;
        assert!((mean - 2.0).abs() < 1.0e-6, "mean {mean}");
    }

    #[test]
    fn radial_inlet_profile_points_inward_everywhere() {
        let patch = BoundaryPatchDefinition {
            name: "inlet".to_owned(),
            kind: BoundaryKind::Inlet,
            velocity: [-2.0, 0.5],
            profile: InletProfileKind::Radial { centre: [0.0, 0.0] },
            ..BoundaryPatchDefinition::default()
        };
        // East point: u = -2 e_r + 0.5 e_theta = (-2, 0.5).
        assert_eq!(patch.velocity_at([1.0, 0.0]), [-2.0, 0.5]);
        // North point: e_r=(0,1), e_theta=(-1,0) -> (-0.5, -2).
        assert_eq!(patch.velocity_at([0.0, 1.0]), [-0.5, -2.0]);
    }

    #[test]
    fn transient_requires_time_step_and_end_time() {
        let case = CaseDefinition::for_solver(SolverKind::Transient);
        assert!(matches!(
            case.validate(),
            Err(CoreError::InvalidCase {
                field: "time_step",
                ..
            })
        ));
    }
}
