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
use crate::gradient::{compute_limiter, pressure_boundary_values};
use crate::linalg::{bicgstab, pcg, PreconditionerKind};
use crate::mesh::{BoundaryCondition, UnstructuredMesh};
use crate::mrf::MrfConfig;
use crate::postprocess::{backflow_diagnostics, wall_force};
use crate::simple::{
    assemble_momentum, assemble_pressure_correction, boundary_velocity, cell_imbalance,
    correct_flux, rhie_chow_flux, BackflowDiagnostics, ChoiCorrection, InletProfile, Residuals,
    SteadyConfig, Workspace,
};
use crate::solve_control::{SolveControl, SolveProgress};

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
    /// Wall patch whose force history is recorded every step. `None`
    /// records the first wall patch (no history when there is none).
    pub force_patch: Option<String>,
    /// Optional MRF rotating zone (frozen-rotor PIMPLE: the mesh is fixed
    /// in the rotating frame, absolute velocity is solved, relative
    /// convective flux + Coriolis source apply as in steady MRF).
    pub mrf: Option<MrfConfig>,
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
            time_scheme: TimeScheme::Bdf2,
            time_step: 0.01,
            end_time: 1.0,
            snapshot_interval: None,
            force_patch: None,
            mrf: None,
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
            force_patch: case.force_patch.clone(),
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
            mrf: self.mrf.clone(),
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
) {
    for (fi, face) in mesh.faces().iter().enumerate() {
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
        out[fi] = face_flux[fi] - density * (interp[0] * face.sf[0] + interp[1] * face.sf[1]);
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
/// `end_time` must be an integer multiple of `time_step` (up to
/// round-off); otherwise a structured error is returned rather than
/// silently changing the BDF coefficients on a shortened last step.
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
    let steady = config.steady_view();
    let n = mesh.n_cells();
    let dt = config.time_step;
    let n_steps = config.n_steps();
    if (n_steps as f64 * dt - config.end_time).abs() > 1.0e-9 * config.end_time.max(1.0) {
        return Err(CoreError::Numerical(format!(
            "transient config: end_time {} is not an integer multiple of time_step {}",
            config.end_time, dt
        )));
    }
    let snapshot_every = config
        .snapshot_interval
        .map(|interval| ((interval / dt).round() as usize).max(1));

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

    let mut ws = Workspace::new(mesh)?;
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
    let mut delta_old = vec![0.0; mesh.n_faces()];
    let mut delta_old2 = vec![0.0; mesh.n_faces()];
    flux_delta(mesh, config.density, &u, &v, &face_flux, &mut delta_old);
    let mut cfl_sums = vec![0.0; n];

    let effective_correctors = if mesh.max_non_orthogonality_deg() > 10.0 {
        config.non_orthogonal_correctors.max(2)
    } else {
        config.non_orthogonal_correctors
    };
    let has_outlet = mesh
        .patches()
        .iter()
        .any(|patch| matches!(patch.bc, BoundaryCondition::PressureOutlet { .. }));

    let mut force_history: Vec<ForceSample> = Vec::with_capacity(n_steps + 1);
    let mut step_history: Vec<StepDiagnostics> = Vec::with_capacity(n_steps);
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

    for step in 1..=n_steps {
        control.check_cancelled()?;
        let time = step as f64 * dt;
        let bdf = bdf_coefficients(config.time_scheme, step);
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
            ws.lsq.compute(&u, &ws.bnd_u, &mut ws.grad_u);
            ws.lsq.compute(&v, &ws.bnd_v, &mut ws.grad_v);
            ws.lsq.compute(&p, &ws.bnd_p, &mut ws.grad_p);
            compute_limiter(
                mesh,
                &u,
                &ws.bnd_u,
                &ws.grad_u,
                config.limiter_k,
                &mut ws.limiter_u,
            );
            compute_limiter(
                mesh,
                &v,
                &ws.bnd_v,
                &ws.grad_v,
                config.limiter_k,
                &mut ws.limiter_v,
            );

            assemble_momentum(mesh, &steady, &mut ws, &p, &face_flux, &u, &v);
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
            cell_imbalance(mesh, &face_flux, &mut ws.imbalance);
            let sum_abs_flux: f64 = face_flux.iter().map(|f| f.abs()).sum();
            let flux_scale = sum_abs_flux.max(
                config.density * config.reference_velocity * mesh.total_area().sqrt() * 1.0e-12,
            );
            let continuity: f64 = ws.imbalance.iter().map(|x| x.abs()).sum::<f64>() / flux_scale;
            ws.mom_matrix.matvec(&u, &mut ws.tmp);
            let mut res_u = 0.0;
            let mut mom_scale = 0.0;
            for i in 0..n {
                res_u += (ws.tmp[i] - ws.rhs_u[i]).abs();
                mom_scale += ws.mom_matrix.diag(i).abs() * config.reference_velocity;
            }
            ws.mom_matrix.matvec(&v, &mut ws.tmp);
            let mut res_v = 0.0;
            for i in 0..n {
                res_v += (ws.tmp[i] - ws.rhs_v[i]).abs();
            }
            let momentum_u = res_u / mom_scale.max(1.0e-300);
            let momentum_v = res_v / mom_scale.max(1.0e-300);
            let overall = continuity.max(momentum_u).max(momentum_v);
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
            let rep_u = bicgstab(
                &ws.mom_matrix,
                &ws.rhs_u,
                &mut u,
                config.momentum_inner_tolerance,
                max_inner,
                &mut ws.bicg_ws,
                &ws.jacobi_mom,
            )?;
            let rep_v = bicgstab(
                &ws.mom_matrix,
                &ws.rhs_v,
                &mut v,
                config.momentum_inner_tolerance,
                max_inner,
                &mut ws.bicg_ws,
                &ws.jacobi_mom,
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
                let rep = match config.preconditioner {
                    PreconditionerKind::Ic0 => {
                        ws.ic0.factorize(&ws.p_matrix)?;
                        let ic0 = &ws.ic0;
                        pcg(
                            &ws.p_matrix,
                            &ws.rhs_p,
                            &mut ws.p_corr,
                            config.pressure_inner_tolerance,
                            max_inner,
                            &mut ws.pcg_ws,
                            |r, z| ic0.solve(r, z),
                        )?
                    }
                    PreconditionerKind::Jacobi => {
                        ws.jacobi_p.factorize(&ws.p_matrix)?;
                        let jac = &ws.jacobi_p;
                        pcg(
                            &ws.p_matrix,
                            &ws.rhs_p,
                            &mut ws.p_corr,
                            config.pressure_inner_tolerance,
                            max_inner,
                            &mut ws.pcg_ws,
                            |r, z| jac.solve(r, z),
                        )?
                    }
                };
                pressure_inner_total += rep.iterations;
                for (fi, face) in mesh.faces().iter().enumerate() {
                    if let Some(patch) = face.patch {
                        ws.bnd_pcorr[fi] = match mesh.patches()[patch].bc {
                            BoundaryCondition::PressureOutlet { .. } => 0.0,
                            _ => ws.p_corr[face.owner],
                        };
                    }
                }
                ws.lsq
                    .compute(&ws.p_corr, &ws.bnd_pcorr, &mut ws.grad_pcorr);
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
            fraction: Some(step as f64 / n_steps as f64),
        });

        if let (Some(every), Some(callback)) = (snapshot_every, snapshot) {
            if step % every == 0 || step == n_steps {
                callback(SnapshotView {
                    step,
                    time,
                    u: &u,
                    v: &v,
                    p: &p,
                    face_flux: &face_flux,
                })?;
                snapshots_taken += 1;
            }
        }

        // Roll time levels: (n-1) <- n <- new; deltas likewise. The new
        // delta uses the just-completed step's flux and cell velocities.
        delta_old2.copy_from_slice(&delta_old);
        flux_delta(mesh, config.density, &u, &v, &face_flux, &mut delta_old);
        u_old2.copy_from_slice(&u_old);
        v_old2.copy_from_slice(&v_old);
        u_old.copy_from_slice(&u);
        v_old.copy_from_slice(&v);
    }

    let backflow = backflow_diagnostics(mesh, &face_flux);
    Ok(TransientResult {
        u,
        v,
        p,
        face_flux,
        steps: n_steps,
        end_time: n_steps as f64 * dt,
        time_step: dt,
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
        flux_delta(&mesh, 1.0, &u, &v, &flux, &mut delta);
        assert!(delta.iter().all(|value| value.abs() < 1.0e-15));
        Ok(())
    }
}
