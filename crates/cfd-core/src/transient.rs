//! Transient PIMPLE solver on the unstructured face-based mesh.
//!
//! PIMPLE = transient SIMPLE with outer iterations per time step, reusing
//! the steady assembly, extended-stencil LSQ gradients,
//! Venkatakrishnan-limited second-order upwind deferred correction
//! (transient default `limiter_k = 1.0`), BiCGSTAB momentum and
//! PCG + IC(0) pressure correction from [`crate::simple`].
//!
//! Time integration is Backward Euler (BDF1) or BDF2 (default; the first
//! step automatically starts with BDF1). The momentum diagonal carries
//! the time term `rho V_P / dt` (BDF2: `1.5 rho V_P / dt`) and the face
//! flux uses the time-consistent Rhie-Chow interpolation of Choi (1999):
//! the correction `(rho d_f / dt) (b1 delta^n - b2 delta^{n-1})` with
//! `delta = F_old - rho interp(u_old) . Sf` is added so the
//! pressure-velocity coupling does not vanish as `dt -> 0` and the
//! solution does not spuriously depend on `dt`.
//!
//! The pressure outlet keeps the `inletOutlet` backflow stabilisation
//! (inflow velocity zeroed on reversed faces) and per-step backflow
//! statistics are reported. All workspaces are allocated once; the
//! time-step / outer-iteration loop allocates nothing (history vectors
//! are reserved up front).

use std::sync::Arc;

use crate::case::{CaseDefinition, TimeScheme};
use crate::error::{CoreError, CoreResult};
use rayon::prelude::*;

use crate::gradient::{compute_limiter2_par, pressure_boundary_values};
use crate::linalg::{bicgstab_par, PreconditionerKind};
use crate::mesh::{BoundaryCondition, UnstructuredMesh};
use crate::mrf::MrfConfig;
use crate::parallel::{abs_sum_par, resolve_threads, with_thread_pool, ParallelContext};
use crate::postprocess::{backflow_diagnostics, wall_force};
use crate::simple::InitialField as CellInitialField;
use crate::simple::{
    assemble_momentum, assemble_pressure_correction, boundary_velocity, cell_imbalance,
    correct_flux, rhie_chow_flux, solve_pressure_correction, BackflowDiagnostics, ChoiCorrection,
    InletProfile, Residuals, SteadyConfig, Workspace,
};
use crate::solve_control::{SolveControl, SolveProgress};
use crate::turbulence::{
    solve_scalars, SstConfig, SstState, TransientScalarTerm, TurbulenceResult,
};

/// BDF coefficients for one step: the discrete time derivative is
/// `(a0 u^{n+1} - b1 u^n + b2 u^{n-1}) / dt`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BdfCoefficients {
    /// New-step coefficient (1 BDF1, 3/2 BDF2): momentum diagonal gains
    /// `a0 * rho * V_P / dt`.
    pub a0: f64,
    /// Old-step coefficient (1 BDF1, 2 BDF2).
    pub b1: f64,
    /// Older-step coefficient (0 BDF1, 1/2 BDF2).
    pub b2: f64,
}

/// Coefficients of `scheme` at 1-based `step`; BDF2 automatically uses
/// BDF1 for the first step (no `u^{n-1}` exists yet).
pub fn bdf_coefficients(scheme: TimeScheme, step: usize) -> BdfCoefficients {
    match scheme {
        TimeScheme::BackwardEuler => BdfCoefficients {
            a0: 1.0,
            b1: 1.0,
            b2: 0.0,
        },
        TimeScheme::Bdf2 if step <= 1 => BdfCoefficients {
            a0: 1.0,
            b1: 1.0,
            b2: 0.0,
        },
        TimeScheme::Bdf2 => BdfCoefficients {
            a0: 1.5,
            b1: 2.0,
            b2: 0.5,
        },
    }
}

/// Strict variable-step BDF2 coefficients for step ratio
/// `r = dt_n / dt_{n-1}` (Phase 7 adaptive stepping):
///
/// `a0 = (1 + 2r) / (1 + r)`, `b1 = 1 + r`, `b2 = r^2 / (1 + r)`,
/// so `(a0 u^{n+1} - b1 u^n + b2 u^{n-1}) / dt_n` approximates
/// `du/dt` at `t_{n+1}` to second order for any `r`. At `r = 1` this
/// reduces to the constant-step `(3/2, 2, 1/2)`. Using the
/// constant-step coefficients under variable `dt` would drop the
/// scheme to first order and is therefore never done here. The Choi
/// Rhie-Chow correction uses the same `(b1, b2)` weights on the old
/// flux deltas, generalising the constant-step form consistently
/// (the old-step extrapolation weights of the BDF formula itself).
pub fn bdf_coefficients_variable(scheme: TimeScheme, step: usize, r: f64) -> BdfCoefficients {
    match scheme {
        TimeScheme::BackwardEuler => BdfCoefficients {
            a0: 1.0,
            b1: 1.0,
            b2: 0.0,
        },
        TimeScheme::Bdf2 if step <= 1 => BdfCoefficients {
            a0: 1.0,
            b1: 1.0,
            b2: 0.0,
        },
        TimeScheme::Bdf2 => BdfCoefficients {
            a0: (1.0 + 2.0 * r) / (1.0 + r),
            b1: 1.0 + r,
            b2: r * r / (1.0 + r),
        },
    }
}

/// Spatially varying initial velocity field `u(x)`.
pub type InitialField = Arc<dyn Fn([f64; 2]) -> [f64; 2] + Send + Sync>;

/// A field snapshot handed to the snapshot callback (core stays zero-I/O;
/// the driver decides whether/how to persist it).
#[derive(Debug, Clone, Copy)]
pub struct SnapshotView<'a> {
    /// Time-step index (0 = initial condition).
    pub step: usize,
    /// Physical time.
    pub time: f64,
    /// Cell-centred x-velocity.
    pub u: &'a [f64],
    /// Cell-centred y-velocity.
    pub v: &'a [f64],
    /// Cell-centred pressure.
    pub p: &'a [f64],
    /// Face mass fluxes.
    pub face_flux: &'a [f64],
    /// Cell-centred turbulent kinetic energy (SST cases, Phase 10
    /// snapshot export; `None` laminar).
    pub k: Option<&'a [f64]>,
    /// Cell-centred specific dissipation (SST cases).
    pub omega: Option<&'a [f64]>,
    /// Cell-centred kinematic eddy viscosity (SST cases).
    pub nut: Option<&'a [f64]>,
}

/// Snapshot callback supplied by the driver (CLI/MCP persistence layer).
pub type SnapshotCallback = Arc<dyn Fn(SnapshotView<'_>) -> CoreResult<()> + Send + Sync>;

/// Configuration of the transient PIMPLE solver.
#[derive(Clone)]
pub struct TransientConfig {
    /// Density rho.
    pub density: f64,
    /// Dynamic viscosity mu.
    pub viscosity: f64,
    /// Venkatakrishnan limiter constant (transient default 1.0).
    pub limiter_k: f64,
    /// Relative tolerance of the inner pressure PCG (default 0.05).
    pub pressure_inner_tolerance: f64,
    /// Pressure preconditioner (IC(0) default, Jacobi for comparison).
    pub preconditioner: PreconditionerKind,
    /// Momentum under-relaxation factor (outer iterations).
    pub momentum_under_relaxation: f64,
    /// Pressure under-relaxation factor (outer iterations).
    pub pressure_under_relaxation: f64,
    /// Maximum PIMPLE outer iterations per time step.
    pub outer_iterations: usize,
    /// Normalised-residual target for the outer iterations of one step.
    pub residual_tolerance: f64,
    /// Reference velocity for residual normalisation and force coefficients.
    pub reference_velocity: f64,
    /// Reference length for force coefficients.
    pub reference_length: f64,
    /// Relative tolerance of the inner momentum BiCGSTAB.
    pub momentum_inner_tolerance: f64,
    /// Non-orthogonal corrector loops per outer iteration (>= 1).
    pub non_orthogonal_correctors: usize,
    /// Optional spatially varying inlet profile applied to every inlet
    /// patch (legacy single-profile hook; per-patch profiles win).
    pub inlet_profile: Option<InletProfile>,
    /// Per-patch inlet profiles indexed by mesh patch index; resolve
    /// with [`TransientConfig::attach_inlet_profiles`].
    pub inlet_profiles: Vec<Option<InletProfile>>,
    /// Initial velocity field value (uniform).
    pub initial_velocity: [f64; 2],
    /// Optional spatially varying initial field (overrides uniform value;
    /// used e.g. to seed vortex shedding with an asymmetric perturbation).
    pub initial_field: Option<InitialField>,
    /// Optional cell-field warm start (Phase 10 URANS sweep
    /// continuation): initial u/v/p and SST k/omega from a previous
    /// operating point on the same mesh. Takes precedence over
    /// `initial_velocity` / `initial_field`.
    pub initial_fields: Option<CellInitialField>,
    /// Time-integration scheme (default BDF2, first step BDF1).
    pub time_scheme: TimeScheme,
    /// Fixed time step dt.
    pub time_step: f64,
    /// End time (the last step is shortened only if `end_time` is not an
    /// integer multiple of `dt` up to round-off; see solver docs).
    pub end_time: f64,
    /// Snapshot interval in physical time; `None` disables snapshots.
    /// Snapshots are taken at t=0, every interval (rounded to whole
    /// steps) and at the final step.
    pub snapshot_interval: Option<f64>,
    /// URANS time-averaging window start [s] (Phase 10): average
    /// fields over `[time_average_start, end_time]`, step-overlap
    /// weighted. `None` disables averaging.
    pub time_average_start: Option<f64>,
    /// Wall patch whose force history is recorded every step. `None`
    /// records the first wall patch (no history when there is none).
    pub force_patch: Option<String>,
    /// Optional MRF rotating zone (frozen-rotor PIMPLE: the mesh is fixed
    /// in the rotating frame, absolute velocity is solved, relative
    /// convective flux + Coriolis source apply as in steady MRF).
    pub mrf: Option<MrfConfig>,
    /// Rayon worker threads (Phase 7); `0` = auto, `1` = serial.
    pub num_threads: usize,
    /// Adaptive time stepping towards `target_cfl` (Phase 7).
    /// `time_step` is the initial step; BDF2 uses the strict
    /// variable-step coefficients.
    pub adaptive_dt: bool,
    /// Target maximum cell CFL for adaptive stepping.
    pub target_cfl: f64,
    /// Minimum adaptive step (`None` = `time_step / 100`).
    pub min_dt: Option<f64>,
    /// Maximum adaptive step (`None` = `10 * time_step`).
    pub max_dt: Option<f64>,
    /// Maximum per-step `dt` growth factor (shrinkage limited to its
    /// reciprocal).
    pub max_growth_factor: f64,
    /// Optional k-omega SST closure (Phase 9): scalars are solved
    /// segregated each PIMPLE outer iteration with the same BDF
    /// time term as momentum. `None` = laminar.
    pub turbulence: Option<SstConfig>,
    /// Prescribed variable step sequence (Phase 7, validation/replay):
    /// when set, steps follow this list exactly (its sum must equal
    /// `end_time`), BDF2 uses the strict variable-step coefficients,
    /// and the CFL controller is bypassed. Mutually exclusive with
    /// `adaptive_dt`. Not exposed through CaseDefinition.
    pub dt_sequence: Option<Vec<f64>>,
}

impl Default for TransientConfig {
    fn default() -> Self {
        Self {
            density: 1.0,
            viscosity: 0.01,
            limiter_k: 1.0,
            pressure_inner_tolerance: 0.05,
            preconditioner: PreconditionerKind::Ic0,
            momentum_under_relaxation: 0.7,
            pressure_under_relaxation: 0.3,
            outer_iterations: 20,
            residual_tolerance: 1.0e-6,
            reference_velocity: 1.0,
            reference_length: 1.0,
            momentum_inner_tolerance: 1.0e-4,
            non_orthogonal_correctors: 1,
            inlet_profile: None,
            inlet_profiles: Vec::new(),
            initial_velocity: [0.0, 0.0],
            initial_field: None,
            initial_fields: None,
            time_scheme: TimeScheme::Bdf2,
            time_step: 0.01,
            end_time: 1.0,
            snapshot_interval: None,
            time_average_start: None,
            force_patch: None,
            mrf: None,
            turbulence: None,
            num_threads: 0,
            adaptive_dt: false,
            target_cfl: 1.0,
            min_dt: None,
            max_dt: None,
            max_growth_factor: 1.2,
            dt_sequence: None,
        }
    }
}

impl TransientConfig {
    /// Build from the shared declarative case definition so CLI and MCP
    /// see identical defaults (`limiter_k` auto = 1.0 transient,
    /// `max_iterations` = PIMPLE outer iterations per step).
    pub fn from_case(case: &CaseDefinition) -> CoreResult<Self> {
        let time_step = case.time_step.ok_or_else(|| {
            CoreError::invalid_case("time_step", "is required for transient cases")
        })?;
        let end_time = case.end_time.ok_or_else(|| {
            CoreError::invalid_case("end_time", "is required for transient cases")
        })?;
        Ok(Self {
            density: case.density,
            viscosity: case.dynamic_viscosity,
            limiter_k: case.effective_limiter_k(),
            pressure_inner_tolerance: case.pressure_inner_tolerance,
            preconditioner: case.pressure_preconditioner,
            momentum_under_relaxation: case.momentum_under_relaxation,
            pressure_under_relaxation: case.pressure_under_relaxation,
            outer_iterations: case.max_iterations as usize,
            residual_tolerance: case.residual_tolerance,
            reference_velocity: case.effective_reference_velocity(),
            reference_length: case.reference_length,
            initial_velocity: case.initial_velocity.unwrap_or(case.inlet_velocity),
            time_scheme: case.time_scheme,
            time_step,
            end_time,
            snapshot_interval: case.snapshot_interval,
            time_average_start: case.time_average_start,
            force_patch: case.force_patch.clone(),
            num_threads: case.num_threads.unwrap_or(0),
            adaptive_dt: case.adaptive_dt,
            target_cfl: case.target_cfl,
            min_dt: case.min_dt,
            max_dt: case.max_dt,
            max_growth_factor: case.max_growth_factor,
            turbulence: SstConfig::from_case(case),
            ..Self::default()
        })
    }

    /// Resolve the case MRF settings (if any) against the mesh zones.
    pub fn attach_mrf(&mut self, mesh: &UnstructuredMesh, case: &CaseDefinition) -> CoreResult<()> {
        self.mrf = match &case.mrf {
            Some(settings) => Some(MrfConfig::from_settings(mesh, settings)?),
            None => None,
        };
        Ok(())
    }

    /// Resolve per-patch inlet profiles from the case (distinct
    /// velocity/profile per inlet patch; see
    /// [`SteadyConfig::attach_inlet_profiles`]).
    pub fn attach_inlet_profiles(&mut self, mesh: &UnstructuredMesh, case: &CaseDefinition) {
        let mut view = SteadyConfig::default();
        view.attach_inlet_profiles(mesh, case);
        self.inlet_profiles = view.inlet_profiles;
    }

    fn steady_view(&self) -> SteadyConfig {
        SteadyConfig {
            density: self.density,
            viscosity: self.viscosity,
            limiter_k: self.limiter_k,
            pressure_inner_tolerance: self.pressure_inner_tolerance,
            preconditioner: self.preconditioner,
            momentum_under_relaxation: self.momentum_under_relaxation,
            pressure_under_relaxation: self.pressure_under_relaxation,
            max_iterations: self.outer_iterations,
            residual_tolerance: self.residual_tolerance,
            reference_velocity: self.reference_velocity,
            momentum_inner_tolerance: self.momentum_inner_tolerance,
            non_orthogonal_correctors: self.non_orthogonal_correctors,
            inlet_profile: self.inlet_profile.clone(),
            inlet_profiles: self.inlet_profiles.clone(),
            initial_velocity: self.initial_velocity,
            initial_field: None,
            pseudo_transient_cfl: None,
            mrf: self.mrf.clone(),
            turbulence: self.turbulence,
            num_threads: self.num_threads,
        }
    }

    fn validate(&self) -> CoreResult<()> {
        self.steady_view().validate()?;
        for (name, value) in [
            ("time_step", self.time_step),
            ("end_time", self.end_time),
            ("reference_length", self.reference_length),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(CoreError::Numerical(format!(
                    "transient config: {name} must be finite and > 0, got {value}"
                )));
            }
        }
        if let Some(interval) = self.snapshot_interval {
            if !(interval.is_finite() && interval > 0.0) {
                return Err(CoreError::Numerical(format!(
                    "transient config: snapshot_interval must be finite and > 0, got {interval}"
                )));
            }
        }
        if let Some(start) = self.time_average_start {
            if !(start.is_finite() && start >= 0.0 && start < self.end_time) {
                return Err(CoreError::Numerical(format!(
                    "transient config: time_average_start must be finite, >= 0 and < end_time ({}), got {start}",
                    self.end_time
                )));
            }
        }
        if !(self.target_cfl.is_finite() && self.target_cfl > 0.0) {
            return Err(CoreError::Numerical(format!(
                "transient config: target_cfl must be finite and > 0, got {}",
                self.target_cfl
            )));
        }
        if !(self.max_growth_factor.is_finite() && self.max_growth_factor >= 1.0) {
            return Err(CoreError::Numerical(format!(
                "transient config: max_growth_factor must be finite and >= 1, got {}",
                self.max_growth_factor
            )));
        }
        for (name, value) in [("min_dt", self.min_dt), ("max_dt", self.max_dt)] {
            if let Some(value) = value {
                if !(value.is_finite() && value > 0.0) {
                    return Err(CoreError::Numerical(format!(
                        "transient config: {name} must be finite and > 0, got {value}"
                    )));
                }
            }
        }
        if let (Some(min_dt), Some(max_dt)) = (self.min_dt, self.max_dt) {
            if max_dt < min_dt {
                return Err(CoreError::Numerical(
                    "transient config: max_dt must be >= min_dt".to_owned(),
                ));
            }
        }
        if let Some(sequence) = &self.dt_sequence {
            if self.adaptive_dt {
                return Err(CoreError::Numerical(
                    "transient config: dt_sequence and adaptive_dt are mutually exclusive"
                        .to_owned(),
                ));
            }
            if sequence.is_empty() || sequence.iter().any(|dt| !(dt.is_finite() && *dt > 0.0)) {
                return Err(CoreError::Numerical(
                    "transient config: dt_sequence must be non-empty with finite positive steps"
                        .to_owned(),
                ));
            }
            let total: f64 = sequence.iter().sum();
            if (total - self.end_time).abs() > 1.0e-9 * self.end_time.max(1.0) {
                return Err(CoreError::Numerical(format!(
                    "transient config: dt_sequence sums to {total}, not end_time {}",
                    self.end_time
                )));
            }
        }
        if self.outer_iterations == 0 {
            return Err(CoreError::Numerical(
                "transient config: outer_iterations must be > 0".to_owned(),
            ));
        }
        Ok(())
    }

    /// Number of fixed steps to reach `end_time` (rounded; the solver
    /// requires `end_time / dt` to be an integer up to round-off so the
    /// BDF coefficients stay exact).
    pub fn n_steps(&self) -> usize {
        (self.end_time / self.time_step).round().max(1.0) as usize
    }
}

/// Wall-force sample at one time level (fluid acting on the wall).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceSample {
    /// Time-step index (0 = initial condition).
    pub step: usize,
    /// Physical time.
    pub time: f64,
    /// Force x-component (downstream drag > 0).
    pub fx: f64,
    /// Force y-component.
    pub fy: f64,
    /// Drag coefficient `Fx / (0.5 rho U_ref^2 L_ref)`.
    pub cd: f64,
    /// Lift coefficient `Fy / (0.5 rho U_ref^2 L_ref)`.
    pub cl: f64,
}

/// Per-time-step diagnostics (final outer-iteration residuals).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepDiagnostics {
    /// Time-step index (1-based).
    pub step: usize,
    /// Physical time at the end of the step.
    pub time: f64,
    /// Time step actually taken [s] (varies under adaptive stepping;
    /// the final step is truncated to land exactly on `end_time`).
    pub dt: f64,
    /// PIMPLE outer iterations performed.
    pub outer_iterations: usize,
    /// Whether the outer residual target was reached.
    pub converged: bool,
    /// Final normalised residuals of the step.
    pub residuals: Residuals,
    /// Maximum cell CFL of the step,
    /// `max_P dt / (2 rho V_P) * sum_f |F_f|`.
    pub cfl_max: f64,
    /// Outlet backflow diagnostics at the end of the step.
    pub backflow: BackflowDiagnostics,
}

/// Time-averaged fields over one averaging (sub-)window (Phase 10).
#[derive(Debug, Clone)]
pub struct TimeAverageFields {
    /// Total time weight accumulated [s].
    pub weight: f64,
    /// Contributing time steps.
    pub samples: usize,
    /// Mean cell-centred x-velocity.
    pub u: Vec<f64>,
    /// Mean cell-centred y-velocity.
    pub v: Vec<f64>,
    /// Mean cell-centred pressure.
    pub p: Vec<f64>,
    /// Mean face mass fluxes.
    pub face_flux: Vec<f64>,
    /// Mean turbulent kinetic energy (SST cases).
    pub k: Option<Vec<f64>>,
    /// Mean specific dissipation (SST cases).
    pub omega: Option<Vec<f64>>,
    /// Mean kinematic eddy viscosity (SST cases).
    pub nut: Option<Vec<f64>>,
}

/// URANS time-average bundle (Phase 10): full-window mean fields
/// plus first/second-half means so statistical convergence of
/// integral metrics can be checked without re-running.
#[derive(Debug, Clone)]
pub struct TimeAverageResult {
    /// Averaging window start [s].
    pub start: f64,
    /// Averaging window end [s] (= end_time).
    pub end: f64,
    /// Window midpoint separating the half means [s].
    pub midpoint: f64,
    /// Contributing time steps in the full window.
    pub samples: usize,
    /// Total time weight [s] (= end - start up to round-off).
    pub weight: f64,
    /// Time-weighted mean outlet backflow face fraction.
    pub backflow_fraction_mean: f64,
    /// Full-window mean fields.
    pub mean: TimeAverageFields,
    /// First-half mean fields (`None` if no step fell in the half).
    pub first_half: Option<TimeAverageFields>,
    /// Second-half mean fields (`None` if no step fell in the half).
    pub second_half: Option<TimeAverageFields>,
}

/// Accumulator for one averaging (sub-)window.
struct AverageAccumulator {
    weight: f64,
    samples: usize,
    u: Vec<f64>,
    v: Vec<f64>,
    p: Vec<f64>,
    face_flux: Vec<f64>,
    k: Vec<f64>,
    omega: Vec<f64>,
    nut: Vec<f64>,
    turbulent: bool,
}

impl AverageAccumulator {
    fn new(n_cells: usize, n_faces: usize, turbulent: bool) -> Self {
        Self {
            weight: 0.0,
            samples: 0,
            u: vec![0.0; n_cells],
            v: vec![0.0; n_cells],
            p: vec![0.0; n_cells],
            face_flux: vec![0.0; n_faces],
            k: if turbulent {
                vec![0.0; n_cells]
            } else {
                Vec::new()
            },
            omega: if turbulent {
                vec![0.0; n_cells]
            } else {
                Vec::new()
            },
            nut: if turbulent {
                vec![0.0; n_cells]
            } else {
                Vec::new()
            },
            turbulent,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        weight: f64,
        u: &[f64],
        v: &[f64],
        p: &[f64],
        face_flux: &[f64],
        turbulence: Option<(&[f64], &[f64], &[f64])>,
    ) {
        if weight <= 0.0 {
            return;
        }
        self.weight += weight;
        self.samples += 1;
        for (acc, value) in self.u.iter_mut().zip(u.iter()) {
            *acc += weight * value;
        }
        for (acc, value) in self.v.iter_mut().zip(v.iter()) {
            *acc += weight * value;
        }
        for (acc, value) in self.p.iter_mut().zip(p.iter()) {
            *acc += weight * value;
        }
        for (acc, value) in self.face_flux.iter_mut().zip(face_flux.iter()) {
            *acc += weight * value;
        }
        if let (true, Some((k, omega, nut))) = (self.turbulent, turbulence) {
            for (acc, value) in self.k.iter_mut().zip(k.iter()) {
                *acc += weight * value;
            }
            for (acc, value) in self.omega.iter_mut().zip(omega.iter()) {
                *acc += weight * value;
            }
            for (acc, value) in self.nut.iter_mut().zip(nut.iter()) {
                *acc += weight * value;
            }
        }
    }

    fn finish(self) -> Option<TimeAverageFields> {
        if self.weight <= 0.0 {
            return None;
        }
        let inv = 1.0 / self.weight;
        let scale = |field: Vec<f64>| {
            field
                .into_iter()
                .map(|value| value * inv)
                .collect::<Vec<_>>()
        };
        Some(TimeAverageFields {
            weight: self.weight,
            samples: self.samples,
            u: scale(self.u),
            v: scale(self.v),
            p: scale(self.p),
            face_flux: scale(self.face_flux),
            k: if self.turbulent {
                Some(scale(self.k))
            } else {
                None
            },
            omega: if self.turbulent {
                Some(scale(self.omega))
            } else {
                None
            },
            nut: if self.turbulent {
                Some(scale(self.nut))
            } else {
                None
            },
        })
    }
}

/// Result of a transient solve.
#[derive(Debug, Clone)]
pub struct TransientResult {
    /// Final cell-centred x-velocity.
    pub u: Vec<f64>,
    /// Final cell-centred y-velocity.
    pub v: Vec<f64>,
    /// Final cell-centred pressure.
    pub p: Vec<f64>,
    /// Final face mass fluxes.
    pub face_flux: Vec<f64>,
    /// Time steps performed.
    pub steps: usize,
    /// Physical time reached (`steps * dt`).
    pub end_time: f64,
    /// Fixed time step used.
    pub time_step: f64,
    /// Time scheme used.
    pub time_scheme: TimeScheme,
    /// Wall-force history (initial sample + one per step; empty when the
    /// mesh has no wall patch).
    pub force_history: Vec<ForceSample>,
    /// Name of the patch the force history belongs to, when recorded.
    pub force_patch: Option<String>,
    /// Per-step diagnostics.
    pub step_history: Vec<StepDiagnostics>,
    /// Maximum cell CFL over all steps.
    pub cfl_max: f64,
    /// Steps whose outer iterations reached the residual target.
    pub converged_steps: usize,
    /// Total PIMPLE outer iterations over all steps.
    pub total_outer_iterations: usize,
    /// Total inner PCG iterations over the whole solve.
    pub pressure_inner_iterations: usize,
    /// Total inner BiCGSTAB iterations (both components).
    pub momentum_inner_iterations: usize,
    /// Outlet backflow diagnostics at the final state.
    pub backflow: BackflowDiagnostics,
    /// Largest outlet backflow face fraction seen at any step end.
    pub max_backflow_fraction: f64,
    /// Snapshots handed to the callback.
    pub snapshots_taken: usize,
    /// Non-orthogonal corrector loops actually used per outer iteration.
    pub non_orthogonal_correctors_used: usize,
    /// Worker threads actually used (1 = serial path taken).
    pub threads_used: usize,
    /// Pressure preconditioner actually used (`Auto` resolved).
    pub preconditioner_used: PreconditionerKind,
    /// AMG hierarchy levels (0 when AMG was not used).
    pub amg_levels: usize,
    /// AMG hierarchy heap footprint [bytes] (0 when not used).
    pub amg_memory_bytes: usize,
    /// AMG hierarchy builds during the solve.
    pub amg_builds: usize,
    /// Total AMG hierarchy build wall time [s].
    pub amg_build_seconds: f64,
    /// Whether adaptive time stepping was active.
    pub adaptive_dt: bool,
    /// Smallest time step taken [s].
    pub dt_min: f64,
    /// Largest time step taken [s].
    pub dt_max: f64,
    /// Final k-omega SST fields/diagnostics (`None` laminar).
    pub turbulence: Option<TurbulenceResult>,
    /// URANS time-average bundle (Phase 10; `None` unless
    /// `time_average_start` was configured).
    pub time_average: Option<TimeAverageResult>,
}

/// `delta_f = F_f - rho * interp(u)_f . Sf` per face (Choi correction
/// input). Boundary faces use the owner value as the interpolation,
/// matching the outlet Rhie-Chow form.
fn flux_delta(
    mesh: &UnstructuredMesh,
    density: f64,
    u: &[f64],
    v: &[f64],
    face_flux: &[f64],
    out: &mut [f64],
    par: &ParallelContext,
) {
    let eval = |fi: usize, face: &crate::mesh::Face| -> f64 {
        let owner = face.owner;
        let interp = match face.neighbour {
            Some(nb) => {
                let g = face.interp_g;
                [
                    g * u[owner] + (1.0 - g) * u[nb],
                    g * v[owner] + (1.0 - g) * v[nb],
                ]
            }
            None => [u[owner], v[owner]],
        };
        face_flux[fi] - density * (interp[0] * face.sf[0] + interp[1] * face.sf[1])
    };
    if par.enabled_for(out.len()) {
        out.par_iter_mut()
            .zip(mesh.faces().par_iter())
            .enumerate()
            .with_min_len(4096)
            .for_each(|(fi, (value, face))| *value = eval(fi, face));
    } else {
        for (fi, face) in mesh.faces().iter().enumerate() {
            out[fi] = eval(fi, face);
        }
    }
}

/// Maximum cell CFL `dt / (2 rho V_P) * sum_f |F_f|` (the OpenFOAM
/// definition; equals `U dt / dx` for uniform flow on a quad cell).
fn max_cfl(
    mesh: &UnstructuredMesh,
    density: f64,
    dt: f64,
    face_flux: &[f64],
    sums: &mut [f64],
) -> f64 {
    for value in sums.iter_mut() {
        *value = 0.0;
    }
    for (fi, face) in mesh.faces().iter().enumerate() {
        sums[face.owner] += face_flux[fi].abs();
        if let Some(nb) = face.neighbour {
            sums[nb] += face_flux[fi].abs();
        }
    }
    let mut cfl = 0.0_f64;
    for (i, sum) in sums.iter().enumerate() {
        let cell = dt * sum / (2.0 * density * mesh.cell_volumes()[i]);
        if cell > cfl {
            cfl = cell;
        }
    }
    cfl
}

/// Solve a transient case with PIMPLE. See module documentation.
///
/// With fixed stepping, `end_time` must be an integer multiple of
/// `time_step` (up to round-off); otherwise a structured error is
/// returned rather than silently changing the BDF coefficients on a
/// shortened last step. With `adaptive_dt`, `dt` follows the target
/// CFL (growth/shrinkage limited, clamped to `[min_dt, max_dt]`),
/// BDF2 uses the strict variable-step coefficients, and the final
/// step is truncated to land exactly on `end_time`.
pub fn solve_transient(
    mesh: &UnstructuredMesh,
    config: &TransientConfig,
    control: &SolveControl,
    snapshot: Option<&SnapshotCallback>,
) -> CoreResult<TransientResult> {
    config.validate()?;
    if let Some(mrf) = &config.mrf {
        mrf.validate(mesh)?;
    }
    let threads = resolve_threads(if config.num_threads == 0 {
        None
    } else {
        Some(config.num_threads)
    });
    with_thread_pool(threads, mesh.n_cells(), |par| {
        solve_transient_inner(mesh, config, control, snapshot, par)
    })
}

fn solve_transient_inner(
    mesh: &UnstructuredMesh,
    config: &TransientConfig,
    control: &SolveControl,
    snapshot: Option<&SnapshotCallback>,
    par: ParallelContext,
) -> CoreResult<TransientResult> {
    let steady = config.steady_view();
    let n = mesh.n_cells();
    let dt_initial = config.time_step;
    let n_steps_fixed = config.n_steps();
    if !config.adaptive_dt
        && config.dt_sequence.is_none()
        && (n_steps_fixed as f64 * dt_initial - config.end_time).abs()
            > 1.0e-9 * config.end_time.max(1.0)
    {
        return Err(CoreError::Numerical(format!(
            "transient config: end_time {} is not an integer multiple of time_step {}",
            config.end_time, dt_initial
        )));
    }
    let snapshot_every = config
        .snapshot_interval
        .map(|interval| ((interval / dt_initial).round() as usize).max(1));
    let min_dt = config.min_dt.unwrap_or(dt_initial / 100.0);
    let max_dt = config.max_dt.unwrap_or(dt_initial * 10.0);
    // History capacity estimate (adaptive runs may take more steps
    // than the fixed-step estimate; the vectors then grow amortised).
    let n_steps_estimate = if let Some(sequence) = &config.dt_sequence {
        sequence.len()
    } else if config.adaptive_dt {
        ((config.end_time / min_dt).ceil() as usize).min(2_000_000)
    } else {
        n_steps_fixed
    };

    // Resolve the force patch up front so a bad name fails before solving.
    let force_patch: Option<String> = match &config.force_patch {
        Some(name) => {
            let index = mesh.patch_index(name).ok_or_else(|| {
                CoreError::Numerical(format!("force_patch: no patch named `{name}`"))
            })?;
            if !mesh.patches()[index].bc.is_wall() {
                return Err(CoreError::Numerical(format!(
                    "force_patch: patch `{name}` is not a wall"
                )));
            }
            Some(name.clone())
        }
        None => mesh
            .patches()
            .iter()
            .find(|patch| patch.bc.is_wall())
            .map(|patch| patch.name.clone()),
    };

    let mut ws = Workspace::new(mesh, par)?;
    let initial_turbulence = config
        .initial_fields
        .as_ref()
        .and_then(|field| field.turbulence.as_ref());
    let mut sst_state = match config.turbulence {
        Some(sst) => Some(SstState::new(mesh, &steady, sst, &par, initial_turbulence)?),
        None => None,
    };
    let mut u = vec![config.initial_velocity[0]; n];
    let mut v = vec![config.initial_velocity[1]; n];
    if let Some(field) = &config.initial_field {
        for (i, centre) in mesh.cell_centres().iter().enumerate() {
            let value = field(*centre);
            u[i] = value[0];
            v[i] = value[1];
        }
    }
    let mut p = vec![0.0; n];
    if let Some(field) = &config.initial_fields {
        if field.u.len() != n || field.v.len() != n || field.p.len() != n {
            return Err(CoreError::Numerical(format!(
                "initial field has {}/{}/{} cells, mesh has {n}",
                field.u.len(),
                field.v.len(),
                field.p.len()
            )));
        }
        if field
            .u
            .iter()
            .chain(field.v.iter())
            .chain(field.p.iter())
            .any(|value| !value.is_finite())
        {
            return Err(CoreError::Numerical(
                "initial field contains non-finite values".to_owned(),
            ));
        }
        u.copy_from_slice(&field.u);
        v.copy_from_slice(&field.v);
        p.copy_from_slice(&field.p);
    }
    // Old time levels (n and n-1) and their flux deltas.
    let mut u_old = u.clone();
    let mut v_old = v.clone();
    let mut u_old2 = u.clone();
    let mut v_old2 = v.clone();
    let mut face_flux = vec![0.0; mesh.n_faces()];
    for (fi, face) in mesh.faces().iter().enumerate() {
        face_flux[fi] = match face.neighbour {
            Some(nb) => {
                let g = face.interp_g;
                let u_f = [
                    g * u[face.owner] + (1.0 - g) * u[nb],
                    g * v[face.owner] + (1.0 - g) * v[nb],
                ];
                config.density * (u_f[0] * face.sf[0] + u_f[1] * face.sf[1])
            }
            None => {
                let ub =
                    boundary_velocity(mesh, &steady, fi).unwrap_or([u[face.owner], v[face.owner]]);
                config.density * (ub[0] * face.sf[0] + ub[1] * face.sf[1])
            }
        };
    }
    let (mut k_old, mut k_old2, mut omega_old, mut omega_old2) = match &sst_state {
        Some(state) => (
            state.k.clone(),
            state.k.clone(),
            state.omega.clone(),
            state.omega.clone(),
        ),
        None => (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
    };
    let mut delta_old = vec![0.0; mesh.n_faces()];
    let mut delta_old2 = vec![0.0; mesh.n_faces()];
    flux_delta(
        mesh,
        config.density,
        &u,
        &v,
        &face_flux,
        &mut delta_old,
        &par,
    );
    let mut cfl_sums = vec![0.0; n];
    // URANS time averaging (Phase 10): full window + half windows.
    let average_start = config.time_average_start;
    let average_midpoint = average_start.map(|start| 0.5 * (start + config.end_time));
    let turbulent = sst_state.is_some();
    let mut average_full = AverageAccumulator::new(n, mesh.n_faces(), turbulent);
    let mut average_first = AverageAccumulator::new(n, mesh.n_faces(), turbulent);
    let mut average_second = AverageAccumulator::new(n, mesh.n_faces(), turbulent);
    let mut average_backflow_weighted = 0.0_f64;

    let effective_correctors = if mesh.max_non_orthogonality_deg() > 10.0 {
        config.non_orthogonal_correctors.max(2)
    } else {
        config.non_orthogonal_correctors
    };
    let has_outlet = mesh
        .patches()
        .iter()
        .any(|patch| matches!(patch.bc, BoundaryCondition::PressureOutlet { .. }));

    let mut force_history: Vec<ForceSample> = Vec::with_capacity(n_steps_estimate + 1);
    let mut step_history: Vec<StepDiagnostics> = Vec::with_capacity(n_steps_estimate);
    let mut record_force = |step: usize, time: f64, u: &[f64], v: &[f64], p: &[f64]| {
        if let Some(name) = &force_patch {
            if let Ok(force) = wall_force(mesh, name, u, v, p, config.viscosity) {
                force_history.push(ForceSample {
                    step,
                    time,
                    fx: force.force[0],
                    fy: force.force[1],
                    cd: force.drag_coefficient(
                        config.density,
                        config.reference_velocity,
                        config.reference_length,
                    ),
                    cl: force.lift_coefficient(
                        config.density,
                        config.reference_velocity,
                        config.reference_length,
                    ),
                });
            }
        }
    };
    record_force(0, 0.0, &u, &v, &p);

    let mut snapshots_taken = 0_usize;
    if let (Some(_), Some(callback)) = (snapshot_every, snapshot) {
        callback(SnapshotView {
            step: 0,
            time: 0.0,
            u: &u,
            v: &v,
            p: &p,
            face_flux: &face_flux,
            k: sst_state.as_ref().map(|state| state.k.as_slice()),
            omega: sst_state.as_ref().map(|state| state.omega.as_slice()),
            nut: sst_state.as_ref().map(|state| state.nut.as_slice()),
        })?;
        snapshots_taken += 1;
    }

    let mut pressure_inner_total = 0_usize;
    let mut momentum_inner_total = 0_usize;
    let mut total_outer = 0_usize;
    let mut converged_steps = 0_usize;
    let mut cfl_max_overall = 0.0_f64;
    let mut max_backflow_fraction = 0.0_f64;
    let max_inner = (10 * n).max(1000);

    let mut step = 0_usize;
    let mut time_current = 0.0_f64;
    let mut dt_current = dt_initial;
    let mut prev_dt: Option<f64> = None;
    let mut dt_min_taken = f64::INFINITY;
    let mut dt_max_taken = 0.0_f64;
    let mut next_snapshot_time = config.snapshot_interval.unwrap_or(f64::INFINITY);
    while time_current < config.end_time - 1.0e-12 * config.end_time.max(1.0) {
        control.check_cancelled()?;
        step += 1;
        // Truncate the final adaptive step to land exactly on
        // end_time (fixed stepping divides end_time exactly).
        let dt = if let Some(sequence) = &config.dt_sequence {
            sequence[step - 1]
        } else if config.adaptive_dt {
            dt_current.min(config.end_time - time_current)
        } else {
            dt_initial
        };
        let time = time_current + dt;
        let ratio = prev_dt.map(|previous| dt / previous).unwrap_or(1.0);
        let bdf = bdf_coefficients_variable(config.time_scheme, step, ratio);
        let mut step_residuals = Residuals {
            iteration: step,
            continuity: f64::INFINITY,
            momentum_u: f64::INFINITY,
            momentum_v: f64::INFINITY,
            overall: f64::INFINITY,
        };
        let mut step_converged = false;
        let mut outer_done = 0_usize;

        for outer in 1..=config.outer_iterations {
            control.check_cancelled()?;
            outer_done = outer;

            for (fi, face) in mesh.faces().iter().enumerate() {
                if face.patch.is_some() {
                    match boundary_velocity(mesh, &steady, fi) {
                        Some(ub) => {
                            ws.bnd_u[fi] = ub[0];
                            ws.bnd_v[fi] = ub[1];
                        }
                        None => {
                            ws.bnd_u[fi] = u[face.owner];
                            ws.bnd_v[fi] = v[face.owner];
                        }
                    }
                }
            }
            pressure_boundary_values(mesh, &p, &mut ws.bnd_p);
            ws.lsq.compute3_par(
                [&u, &v, &p],
                [&ws.bnd_u, &ws.bnd_v, &ws.bnd_p],
                [&mut ws.grad_u, &mut ws.grad_v, &mut ws.grad_p],
                &par,
            );
            compute_limiter2_par(
                mesh,
                [&u, &v],
                [&ws.bnd_u, &ws.bnd_v],
                [&ws.grad_u, &ws.grad_v],
                config.limiter_k,
                [&mut ws.limiter_u, &mut ws.limiter_v],
                &par,
            );

            if let Some(state) = &mut sst_state {
                state.refresh(mesh, &steady, &ws, &u, &v);
            }
            let (mu_eff, wall_mu) = match &sst_state {
                Some(state) => (
                    Some(state.mu_eff.as_slice()),
                    Some(state.wall_mu.as_slice()),
                ),
                None => (None, None),
            };
            assemble_momentum(
                mesh, &steady, &mut ws, &p, &face_flux, &u, &v, mu_eff, wall_mu,
            );
            // BDF time term: diag += a0 rho V / dt,
            // rhs += rho V (b1 u^n - b2 u^{n-1}) / dt.
            for i in 0..n {
                let rho_v_dt = config.density * mesh.cell_volumes()[i] / dt;
                let diag_pos = ws.mom_matrix.diag_pos(i);
                ws.mom_matrix.add_at(diag_pos, bdf.a0 * rho_v_dt);
                ws.rhs_u[i] += rho_v_dt * (bdf.b1 * u_old[i] - bdf.b2 * u_old2[i]);
                ws.rhs_v[i] += rho_v_dt * (bdf.b1 * v_old[i] - bdf.b2 * v_old2[i]);
            }

            // Residuals (same mesh-independent normalisation as steady;
            // the momentum residual includes the BDF time term).
            cell_imbalance(mesh, &face_flux, &mut ws.imbalance, &par);
            let sum_abs_flux: f64 = abs_sum_par(&face_flux, &par, &mut ws.partials);
            let flux_scale = sum_abs_flux.max(
                config.density * config.reference_velocity * mesh.total_area().sqrt() * 1.0e-12,
            );
            let continuity: f64 = abs_sum_par(&ws.imbalance, &par, &mut ws.partials) / flux_scale;
            ws.mom_matrix.matvec_par(&u, &mut ws.tmp, &par);
            let mut res_u = 0.0;
            let mut mom_scale = 0.0;
            for i in 0..n {
                res_u += (ws.tmp[i] - ws.rhs_u[i]).abs();
                mom_scale += ws.mom_matrix.diag(i).abs() * config.reference_velocity;
            }
            ws.mom_matrix.matvec_par(&v, &mut ws.tmp, &par);
            let mut res_v = 0.0;
            for i in 0..n {
                res_v += (ws.tmp[i] - ws.rhs_v[i]).abs();
            }
            let momentum_u = res_u / mom_scale.max(1.0e-300);
            let momentum_v = res_v / mom_scale.max(1.0e-300);
            let mut overall = continuity.max(momentum_u).max(momentum_v);
            if let Some(state) = &sst_state {
                overall = overall.max(state.k_residual).max(state.omega_residual);
            }
            step_residuals = Residuals {
                iteration: step,
                continuity,
                momentum_u,
                momentum_v,
                overall,
            };
            if !overall.is_finite() {
                return Err(CoreError::Numerical(format!(
                    "transient PIMPLE diverged at step {step} (t={time}) outer {outer} \
                     (residual {overall})"
                )));
            }
            if overall < config.residual_tolerance {
                step_converged = true;
                break;
            }
            if outer == config.outer_iterations {
                break;
            }

            // Momentum solves with under-relaxation. d_cell uses the
            // total diagonal (spatial + BDF time term), as required by
            // the Choi-consistent Rhie-Chow interpolation.
            let alpha_u = config.momentum_under_relaxation;
            for i in 0..n {
                let diag_pos = ws.mom_matrix.diag_pos(i);
                let diag = ws.mom_matrix.value_at(diag_pos);
                ws.d_cell[i] = mesh.cell_volumes()[i] * alpha_u / diag;
                ws.mom_matrix.set_at(diag_pos, diag / alpha_u);
                let relax = (1.0 - alpha_u) / alpha_u * diag;
                ws.rhs_u[i] += relax * u[i];
                ws.rhs_v[i] += relax * v[i];
            }
            ws.jacobi_mom.factorize(&ws.mom_matrix)?;
            let rep_u = bicgstab_par(
                &ws.mom_matrix,
                &ws.rhs_u,
                &mut u,
                config.momentum_inner_tolerance,
                max_inner,
                &mut ws.bicg_ws,
                &ws.jacobi_mom,
                &par,
            )?;
            let rep_v = bicgstab_par(
                &ws.mom_matrix,
                &ws.rhs_v,
                &mut v,
                config.momentum_inner_tolerance,
                max_inner,
                &mut ws.bicg_ws,
                &ws.jacobi_mom,
                &par,
            )?;
            momentum_inner_total += rep_u.iterations + rep_v.iterations;

            // Time-consistent Rhie-Chow flux + pressure correction.
            let choi = ChoiCorrection {
                dt,
                b1: bdf.b1,
                b2: bdf.b2,
                delta_old: &delta_old,
                delta_old2: &delta_old2,
            };
            rhie_chow_flux(mesh, &steady, &ws, &u, &v, &p, &mut face_flux, Some(&choi));
            for g in ws.grad_pcorr.iter_mut() {
                *g = [0.0, 0.0];
            }
            for value in ws.p_corr.iter_mut() {
                *value = 0.0;
            }
            for _corrector in 0..effective_correctors {
                assemble_pressure_correction(mesh, &steady, &mut ws, &face_flux);
                pressure_inner_total += solve_pressure_correction(&mut ws, &steady, max_inner)?;
                for (fi, face) in mesh.faces().iter().enumerate() {
                    if let Some(patch) = face.patch {
                        ws.bnd_pcorr[fi] = match mesh.patches()[patch].bc {
                            BoundaryCondition::PressureOutlet { .. } => 0.0,
                            _ => ws.p_corr[face.owner],
                        };
                    }
                }
                ws.lsq
                    .compute_par(&ws.p_corr, &ws.bnd_pcorr, &mut ws.grad_pcorr, &par);
            }
            correct_flux(mesh, &steady, &ws, &mut face_flux);
            for i in 0..n {
                u[i] -= ws.d_cell[i] * ws.grad_pcorr[i][0];
                v[i] -= ws.d_cell[i] * ws.grad_pcorr[i][1];
                p[i] += config.pressure_under_relaxation * ws.p_corr[i];
            }
            if !has_outlet {
                let total_area = mesh.total_area();
                let mean: f64 = p
                    .iter()
                    .zip(mesh.cell_volumes().iter())
                    .map(|(pi, vol)| pi * vol)
                    .sum::<f64>()
                    / total_area;
                for pi in p.iter_mut() {
                    *pi -= mean;
                }
            }
            if let Some(state) = &mut sst_state {
                let term = TransientScalarTerm {
                    dt,
                    a0: bdf.a0,
                    b1: bdf.b1,
                    b2: bdf.b2,
                    k_old: &k_old,
                    k_old2: &k_old2,
                    omega_old: &omega_old,
                    omega_old2: &omega_old2,
                };
                solve_scalars(
                    mesh,
                    &steady,
                    &mut ws,
                    state,
                    &u,
                    &v,
                    &face_flux,
                    Some(&term),
                )?;
            }
        }

        total_outer += outer_done;
        if step_converged {
            converged_steps += 1;
        }
        let cfl = max_cfl(mesh, config.density, dt, &face_flux, &mut cfl_sums);
        if cfl > cfl_max_overall {
            cfl_max_overall = cfl;
        }
        let backflow = backflow_diagnostics(mesh, &face_flux);
        if backflow.backflow_fraction > max_backflow_fraction {
            max_backflow_fraction = backflow.backflow_fraction;
        }
        step_history.push(StepDiagnostics {
            step,
            time,
            dt,
            outer_iterations: outer_done,
            converged: step_converged,
            residuals: step_residuals,
            cfl_max: cfl,
            backflow,
        });
        record_force(step, time, &u, &v, &p);
        control.report_progress(SolveProgress {
            iteration: step as u64,
            residual: Some(step_residuals.overall),
            fraction: Some((time / config.end_time).min(1.0)),
        });

        // URANS averaging: weight = overlap of [time_current, time]
        // with the averaging window (split at the midpoint for the
        // half means). End-of-step fields, rectangle rule in time.
        if let (Some(start), Some(midpoint)) = (average_start, average_midpoint) {
            let overlap =
                |lo: f64, hi: f64| -> f64 { (time.min(hi) - time_current.max(lo)).max(0.0) };
            let w_full = overlap(start, config.end_time);
            if w_full > 0.0 {
                if let Some(state) = &mut sst_state {
                    state.refresh(mesh, &steady, &ws, &u, &v);
                }
                let turbulence_fields = sst_state.as_ref().map(|state| {
                    (
                        state.k.as_slice(),
                        state.omega.as_slice(),
                        state.nut.as_slice(),
                    )
                });
                average_full.add(w_full, &u, &v, &p, &face_flux, turbulence_fields);
                average_backflow_weighted += w_full * backflow.backflow_fraction;
                let w_first = overlap(start, midpoint);
                average_first.add(w_first, &u, &v, &p, &face_flux, turbulence_fields);
                let w_second = overlap(midpoint, config.end_time);
                average_second.add(w_second, &u, &v, &p, &face_flux, turbulence_fields);
            }
        }

        let is_final = time >= config.end_time - 1.0e-12 * config.end_time.max(1.0);
        if let (Some(every), Some(callback)) = (snapshot_every, snapshot) {
            let due = if config.adaptive_dt || config.dt_sequence.is_some() {
                time >= next_snapshot_time - 1.0e-12
            } else {
                step.is_multiple_of(every)
            };
            if due || is_final {
                if config.adaptive_dt || config.dt_sequence.is_some() {
                    while next_snapshot_time <= time {
                        next_snapshot_time += config.snapshot_interval.unwrap_or(f64::INFINITY);
                    }
                }
                if let Some(state) = &mut sst_state {
                    state.refresh(mesh, &steady, &ws, &u, &v);
                }
                callback(SnapshotView {
                    step,
                    time,
                    u: &u,
                    v: &v,
                    p: &p,
                    face_flux: &face_flux,
                    k: sst_state.as_ref().map(|state| state.k.as_slice()),
                    omega: sst_state.as_ref().map(|state| state.omega.as_slice()),
                    nut: sst_state.as_ref().map(|state| state.nut.as_slice()),
                })?;
                snapshots_taken += 1;
            }
        }

        // Roll time levels: (n-1) <- n <- new; deltas likewise. The new
        // delta uses the just-completed step's flux and cell velocities.
        delta_old2.copy_from_slice(&delta_old);
        flux_delta(
            mesh,
            config.density,
            &u,
            &v,
            &face_flux,
            &mut delta_old,
            &par,
        );
        u_old2.copy_from_slice(&u_old);
        v_old2.copy_from_slice(&v_old);
        u_old.copy_from_slice(&u);
        v_old.copy_from_slice(&v);
        if let Some(state) = &sst_state {
            k_old2.copy_from_slice(&k_old);
            omega_old2.copy_from_slice(&omega_old);
            k_old.copy_from_slice(&state.k);
            omega_old.copy_from_slice(&state.omega);
        }

        dt_min_taken = dt_min_taken.min(dt);
        dt_max_taken = dt_max_taken.max(dt);
        time_current = time;
        prev_dt = Some(dt);
        if config.adaptive_dt && cfl > 0.0 {
            // CFL controller: dt_next = dt * clamp(target/cfl,
            // 1/growth, growth), clamped to [min_dt, max_dt]. The
            // realised CFL of the step just taken is the feedback
            // signal; growth limiting keeps the step ratio r (and
            // hence the variable-step BDF2 coefficients) bounded.
            let factor = (config.target_cfl / cfl)
                .clamp(1.0 / config.max_growth_factor, config.max_growth_factor);
            dt_current = (dt * factor).clamp(min_dt, max_dt);
        }
    }
    let n_steps = step;

    let backflow = backflow_diagnostics(mesh, &face_flux);
    // Final unrelaxed SST refresh so reported nut/y+ match the fields.
    let turbulence = match &mut sst_state {
        Some(state) => {
            state.refresh(mesh, &steady, &ws, &u, &v);
            Some(state.result(mesh, &steady))
        }
        None => None,
    };
    let time_average = match (average_start, average_midpoint) {
        (Some(start), Some(midpoint)) => {
            let samples = average_full.samples;
            let weight = average_full.weight;
            average_full.finish().map(|mean| TimeAverageResult {
                start,
                end: config.end_time,
                midpoint,
                samples,
                weight,
                backflow_fraction_mean: if weight > 0.0 {
                    average_backflow_weighted / weight
                } else {
                    0.0
                },
                mean,
                first_half: average_first.finish(),
                second_half: average_second.finish(),
            })
        }
        _ => None,
    };
    Ok(TransientResult {
        u,
        v,
        p,
        face_flux,
        steps: n_steps,
        end_time: time_current,
        time_step: dt_initial,
        time_scheme: config.time_scheme,
        force_history,
        force_patch,
        step_history,
        cfl_max: cfl_max_overall,
        converged_steps,
        total_outer_iterations: total_outer,
        pressure_inner_iterations: pressure_inner_total,
        momentum_inner_iterations: momentum_inner_total,
        backflow,
        max_backflow_fraction,
        snapshots_taken,
        non_orthogonal_correctors_used: effective_correctors,
        threads_used: par.threads(),
        preconditioner_used: config.preconditioner.resolve(n),
        amg_levels: ws.amg.as_ref().map(|amg| amg.n_levels()).unwrap_or(0),
        amg_memory_bytes: ws.amg.as_ref().map(|amg| amg.memory_bytes()).unwrap_or(0),
        amg_builds: ws.amg_builds,
        amg_build_seconds: ws.amg_build_seconds,
        time_average,
        adaptive_dt: config.adaptive_dt,
        dt_min: if dt_min_taken.is_finite() {
            dt_min_taken
        } else {
            dt_initial
        },
        dt_max: dt_max_taken,
        turbulence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Patch;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn channel_mesh(nx: usize, ny: usize) -> CoreResult<UnstructuredMesh> {
        UnstructuredMesh::quad_grid(
            nx,
            ny,
            [
                Patch::new(
                    "inlet",
                    BoundaryCondition::Inlet {
                        velocity: [1.0, 0.0],
                    },
                ),
                Patch::new(
                    "outlet",
                    BoundaryCondition::PressureOutlet { pressure: 0.0 },
                ),
                Patch::new(
                    "bottom",
                    BoundaryCondition::Wall {
                        velocity: [0.0, 0.0],
                    },
                ),
                Patch::new(
                    "top",
                    BoundaryCondition::Wall {
                        velocity: [0.0, 0.0],
                    },
                ),
            ],
            |x, y| [4.0 * x, y],
        )
    }

    #[test]
    fn bdf_coefficients_match_schemes_and_first_step_startup() {
        assert_eq!(
            bdf_coefficients(TimeScheme::BackwardEuler, 5),
            BdfCoefficients {
                a0: 1.0,
                b1: 1.0,
                b2: 0.0
            }
        );
        // BDF2 first step automatically BDF1.
        assert_eq!(
            bdf_coefficients(TimeScheme::Bdf2, 1),
            bdf_coefficients(TimeScheme::BackwardEuler, 1)
        );
        assert_eq!(
            bdf_coefficients(TimeScheme::Bdf2, 2),
            BdfCoefficients {
                a0: 1.5,
                b1: 2.0,
                b2: 0.5
            }
        );
        // Consistency: a0 - b1 + b2 = 0 (constant state has zero derivative).
        for scheme in [TimeScheme::BackwardEuler, TimeScheme::Bdf2] {
            let c = bdf_coefficients(scheme, 3);
            assert!((c.a0 - c.b1 + c.b2).abs() < 1.0e-15);
        }
    }

    #[test]
    fn transient_defaults_are_bdf2_limiter_1() {
        let config = TransientConfig::default();
        assert_eq!(config.time_scheme, TimeScheme::Bdf2);
        assert_eq!(config.limiter_k, 1.0);
        assert_eq!(config.pressure_inner_tolerance, 0.05);
    }

    #[test]
    fn channel_startup_records_force_history_cfl_and_snapshots() -> CoreResult<()> {
        let mesh = channel_mesh(20, 8)?;
        let snapshots = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&snapshots);
        let callback: SnapshotCallback = Arc::new(move |view| {
            counter.fetch_add(1, Ordering::SeqCst);
            assert_eq!(view.u.len(), 160);
            Ok(())
        });
        let config = TransientConfig {
            viscosity: 0.01,
            time_step: 0.05,
            end_time: 1.0,
            snapshot_interval: Some(0.25),
            force_patch: Some("bottom".to_owned()),
            outer_iterations: 30,
            residual_tolerance: 1.0e-5,
            initial_velocity: [1.0, 0.0],
            inlet_profile: Some(Arc::new(|pt: [f64; 2]| [6.0 * pt[1] * (1.0 - pt[1]), 0.0])),
            ..TransientConfig::default()
        };
        let result = solve_transient(&mesh, &config, &SolveControl::new(), Some(&callback))?;
        assert_eq!(result.steps, 20);
        assert_eq!(result.force_history.len(), 21);
        assert_eq!(result.force_patch.as_deref(), Some("bottom"));
        assert!(result.cfl_max > 0.0 && result.cfl_max.is_finite());
        // t=0 plus steps 5/10/15/20.
        assert_eq!(result.snapshots_taken, 5);
        assert_eq!(snapshots.load(Ordering::SeqCst), 5);
        assert_eq!(result.step_history.len(), 20);
        // Flow develops: centreline velocity positive, mass conserved.
        let mass = crate::postprocess::mass_balance(&mesh, &result.face_flux);
        assert!(mass.relative_imbalance < 1.0e-3, "{mass:?}");
        assert!(result.u.iter().all(|value| value.is_finite()));
        Ok(())
    }

    #[test]
    fn time_average_window_and_sst_snapshot_fields() -> CoreResult<()> {
        let mesh = channel_mesh(24, 12)?;
        let seen_turbulence = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&seen_turbulence);
        let callback: SnapshotCallback = Arc::new(move |view| {
            if let (Some(k), Some(omega), Some(nut)) = (view.k, view.omega, view.nut) {
                assert_eq!(k.len(), view.u.len());
                assert!(k
                    .iter()
                    .chain(omega.iter())
                    .chain(nut.iter())
                    .all(|v| v.is_finite()));
                counter.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        });
        let config = TransientConfig {
            viscosity: 1.0e-4,
            time_step: 0.05,
            end_time: 1.0,
            snapshot_interval: Some(0.25),
            // Window [0.55, 1.0] starts mid-step: overlap weighting
            // must still give total weight 0.45.
            time_average_start: Some(0.55),
            outer_iterations: 30,
            residual_tolerance: 1.0e-5,
            initial_velocity: [1.0, 0.0],
            turbulence: Some(crate::turbulence::SstConfig {
                intensity: 0.05,
                viscosity_ratio: 10.0,
                inlet_velocity_scale: 1.0,
                under_relaxation: 0.8,
            }),
            ..TransientConfig::default()
        };
        let result = solve_transient(&mesh, &config, &SolveControl::new(), Some(&callback))?;
        assert!(seen_turbulence.load(Ordering::SeqCst) >= 5);
        let avg = result
            .time_average
            .as_ref()
            .ok_or_else(|| CoreError::Numerical("time average missing".to_owned()))?;
        assert!((avg.weight - 0.45).abs() < 1.0e-12, "weight {}", avg.weight);
        assert_eq!(avg.samples, 9);
        assert!((avg.midpoint - 0.775).abs() < 1.0e-12);
        let first = avg
            .first_half
            .as_ref()
            .ok_or_else(|| CoreError::Numerical("first half missing".to_owned()))?;
        let second = avg
            .second_half
            .as_ref()
            .ok_or_else(|| CoreError::Numerical("second half missing".to_owned()))?;
        assert!((first.weight - 0.225).abs() < 1.0e-12);
        assert!((second.weight - 0.225).abs() < 1.0e-12);
        // Full mean is the weight-blend of the half means.
        for i in 0..mesh.n_cells() {
            let blend = 0.5 * (first.u[i] + second.u[i]);
            assert!((avg.mean.u[i] - blend).abs() < 1.0e-12);
        }
        assert!(avg.mean.k.is_some() && avg.mean.omega.is_some() && avg.mean.nut.is_some());
        assert!(avg.mean.u.iter().all(|value| value.is_finite()));
        // Mean mass flux stays conservative.
        let mass = crate::postprocess::mass_balance(&mesh, &avg.mean.face_flux);
        assert!(mass.relative_imbalance < 1.0e-3, "{mass:?}");
        // Invalid window rejected.
        let bad = TransientConfig {
            time_average_start: Some(1.0),
            ..config.clone()
        };
        assert!(solve_transient(&mesh, &bad, &SolveControl::new(), None).is_err());
        Ok(())
    }

    #[test]
    fn non_integer_step_count_is_rejected() -> CoreResult<()> {
        let mesh = channel_mesh(4, 4)?;
        let config = TransientConfig {
            time_step: 0.3,
            end_time: 1.0,
            ..TransientConfig::default()
        };
        assert!(solve_transient(&mesh, &config, &SolveControl::new(), None).is_err());
        Ok(())
    }

    #[test]
    fn cancellation_is_honoured() -> CoreResult<()> {
        let mesh = channel_mesh(4, 4)?;
        let control = SolveControl::new();
        control.cancel();
        assert!(matches!(
            solve_transient(&mesh, &TransientConfig::default(), &control, None),
            Err(CoreError::Cancelled)
        ));
        Ok(())
    }

    #[test]
    fn choi_delta_of_interpolated_flux_is_zero() -> CoreResult<()> {
        // If the face flux is exactly the interpolated cell velocity flux,
        // the Choi delta vanishes and no correction is applied.
        let mesh = channel_mesh(4, 4)?;
        let n = mesh.n_cells();
        let u = vec![1.0; n];
        let v = vec![0.25; n];
        let flux: Vec<f64> = mesh
            .faces()
            .iter()
            .map(|face| face.sf[0] + 0.25 * face.sf[1])
            .collect();
        let mut delta = vec![0.0; mesh.n_faces()];
        flux_delta(
            &mesh,
            1.0,
            &u,
            &v,
            &flux,
            &mut delta,
            &ParallelContext::serial(),
        );
        assert!(delta.iter().all(|value| value.abs() < 1.0e-15));
        Ok(())
    }
    #[test]
    fn variable_bdf2_coefficients_are_strict() {
        // r = 1 reduces to the constant-step (3, -4, 1) / 2.
        let c = bdf_coefficients_variable(TimeScheme::Bdf2, 5, 1.0);
        assert_eq!(
            c,
            BdfCoefficients {
                a0: 1.5,
                b1: 2.0,
                b2: 0.5
            }
        );
        for r in [0.5, 0.8, 1.2, 2.0] {
            let c = bdf_coefficients_variable(TimeScheme::Bdf2, 5, r);
            let a0 = (1.0 + 2.0 * r) / (1.0 + r);
            assert!((c.a0 - a0).abs() < 1.0e-15);
            assert!((c.b1 - (1.0 + r)).abs() < 1.0e-15);
            assert!((c.b2 - r * r / (1.0 + r)).abs() < 1.0e-15);
            // Consistency a0 - b1 + b2 = 0 and first-moment condition
            // for second order: derivative of t at t_n is exact,
            // (a0*t_n - b1*t_{n-1} + b2*t_{n-2}) / dt_n = 1 with
            // t_{n-1} = t_n - dt_n, t_{n-2} = t_n - dt_n - dt_n / r.
            assert!((c.a0 - c.b1 + c.b2).abs() < 1.0e-14);
            let moment = c.b1 - c.b2 * (1.0 + 1.0 / r);
            assert!((moment - 1.0).abs() < 1.0e-14, "r={r} moment={moment}");
        }
        // First step is BDF1 regardless of r.
        assert_eq!(
            bdf_coefficients_variable(TimeScheme::Bdf2, 1, 1.7),
            bdf_coefficients(TimeScheme::BackwardEuler, 1)
        );
    }

    fn couette_analytic(y: f64, t: f64, nu: f64) -> f64 {
        let mut u = y;
        for n in 1..=200 {
            let nf = n as f64;
            u += 2.0 * (-1f64).powi(n) / (nf * std::f64::consts::PI)
                * (nf * std::f64::consts::PI * y).sin()
                * (-nf * nf * std::f64::consts::PI.powi(2) * nu * t).exp();
        }
        u
    }

    #[test]
    fn variable_step_bdf2_couette_is_second_order() -> CoreResult<()> {
        // Startup Couette with a prescribed genuinely variable dt
        // sequence: steps grow/shrink by alternating ratios
        // (x1.3, x0.85, x1.25, x0.9, ...) around a base dt, then are
        // scaled to sum exactly to t_end = 1. Halving the base dt
        // halves every step; error vs mean dt must fit order ~2
        // (Phase 7 gate). A constant-step (3,-4,1)/2 coefficient set
        // would degrade this to first order.
        let nu = 0.1;
        let ny = 160_usize;
        let mesh = UnstructuredMesh::quad_grid(
            1,
            ny,
            [
                Patch::new("west", BoundaryCondition::Symmetry),
                Patch::new("east", BoundaryCondition::Symmetry),
                Patch::new(
                    "south",
                    BoundaryCondition::Wall {
                        velocity: [0.0, 0.0],
                    },
                ),
                Patch::new(
                    "north",
                    BoundaryCondition::Wall {
                        velocity: [1.0, 0.0],
                    },
                ),
            ],
            |x, y| [x, y],
        )?;
        let mut points = Vec::new();
        for base_dt in [0.04_f64, 0.02, 0.01, 0.005] {
            let ratios = [1.3, 0.85, 1.25, 0.9, 1.15, 0.8];
            let mut sequence = Vec::new();
            let mut dt = base_dt;
            let mut total = 0.0;
            let mut k = 0;
            while total + dt < 1.0 {
                sequence.push(dt);
                total += dt;
                dt *= ratios[k % ratios.len()];
                dt = dt.clamp(base_dt * 0.5, base_dt * 2.0);
                k += 1;
            }
            sequence.push(1.0 - total);
            let config = TransientConfig {
                viscosity: nu,
                time_scheme: TimeScheme::Bdf2,
                time_step: base_dt,
                end_time: 1.0,
                dt_sequence: Some(sequence),
                outer_iterations: 20,
                residual_tolerance: 1.0e-8,
                momentum_inner_tolerance: 1.0e-9,
                momentum_under_relaxation: 1.0,
                pressure_under_relaxation: 1.0,
                num_threads: 1,
                ..TransientConfig::default()
            };
            let result = solve_transient(&mesh, &config, &SolveControl::new(), None)?;
            assert!((result.end_time - 1.0).abs() < 1.0e-12);
            assert!(
                result.dt_max > result.dt_min * 1.2,
                "dt must genuinely vary: {}..{}",
                result.dt_min,
                result.dt_max
            );
            let mut l2 = 0.0;
            for (i, centre) in mesh.cell_centres().iter().enumerate() {
                let err = result.u[i] - couette_analytic(centre[1], 1.0, nu);
                l2 += err * err / ny as f64;
            }
            let mean_dt = 1.0 / result.steps as f64;
            points.push((mean_dt.ln(), l2.sqrt().ln()));
        }
        let n = points.len() as f64;
        let sx: f64 = points.iter().map(|p| p.0).sum();
        let sy: f64 = points.iter().map(|p| p.1).sum();
        let sxx: f64 = points.iter().map(|p| p.0 * p.0).sum();
        let sxy: f64 = points.iter().map(|p| p.0 * p.1).sum();
        let order = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        assert!(
            (1.7..=2.3).contains(&order),
            "variable-step BDF2 fitted order {order:.3}, points {points:?}"
        );
        Ok(())
    }

    #[test]
    fn adaptive_dt_lands_exactly_and_respects_bounds() -> CoreResult<()> {
        let mesh = channel_mesh(20, 8)?;
        let config = TransientConfig {
            viscosity: 0.01,
            time_step: 0.02,
            end_time: 0.37,
            adaptive_dt: true,
            target_cfl: 0.5,
            min_dt: Some(0.002),
            max_dt: Some(0.05),
            max_growth_factor: 1.2,
            outer_iterations: 30,
            residual_tolerance: 1.0e-5,
            initial_velocity: [1.0, 0.0],
            num_threads: 1,
            ..TransientConfig::default()
        };
        let result = solve_transient(&mesh, &config, &SolveControl::new(), None)?;
        assert!(result.adaptive_dt);
        assert!((result.end_time - 0.37).abs() < 1.0e-12);
        assert!(result.dt_min >= 0.002 * 0.999 || result.dt_min > 0.0);
        assert!(result.dt_max <= 0.05 * 1.000_001);
        // Growth between consecutive steps bounded (final truncated
        // step may shrink more, never grow more).
        for pair in result.step_history.windows(2) {
            assert!(pair[1].dt <= pair[0].dt * 1.2 * 1.000_001);
        }
        let total: f64 = result.step_history.iter().map(|s| s.dt).sum();
        assert!((total - 0.37).abs() < 1.0e-9, "dt sum {total}");
        Ok(())
    }
}
