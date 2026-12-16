//! Steady SIMPLE solver on the unstructured face-based mesh.
//!
//! Collocated finite volumes with:
//! - extended-stencil LSQ gradients ([`crate::gradient`]),
//! - second-order upwind deferred correction limited by the
//!   Venkatakrishnan limiter (steady default `limiter_k = 5.0`),
//! - Rhie-Chow face interpolation (no pressure checkerboarding),
//! - over-relaxed non-orthogonal diffusion decomposition,
//! - momentum BiCGSTAB, pressure-correction PCG with CSR IC(0)
//!   (Jacobi switchable), inner relative tolerance default 0.05,
//! - pressure-outlet `inletOutlet` backflow stabilisation,
//! - mesh-refinement-independent residual normalisation.
//!
//! All workspaces are allocated once before the iteration loop; assembly,
//! gradient evaluation, linear solves and flux correction allocate nothing.

use std::sync::Arc;

use crate::case::{BoundaryKind, CaseDefinition, InletProfileKind};
use crate::error::{CoreError, CoreResult};
use rayon::prelude::*;

use crate::gradient::{compute_limiter2_par, pressure_boundary_values, LsqGradient};
use crate::linalg::{
    bicgstab_par, pcg_par, AmgPreconditioner, BicgstabWorkspace, CsrMatrix, Ic0Preconditioner,
    JacobiPreconditioner, PcgWorkspace, PreconditionerKind,
};
use crate::mesh::{BoundaryCondition, UnstructuredMesh};
use crate::mrf::{coriolis_source, relative_flux, MrfConfig};
use crate::parallel::{
    abs_sum_par, reduction_partials, resolve_threads, with_thread_pool, ParallelContext,
};
use crate::solve_control::{SolveControl, SolveProgress};
use crate::turbulence::{solve_scalars, SstConfig, SstState, TurbulenceResult};

/// Spatially varying inlet velocity profile `u(x)`.
pub type InletProfile = Arc<dyn Fn([f64; 2]) -> [f64; 2] + Send + Sync>;

/// Warm-start initial field for the steady solver (Phase 8): full
/// cell-centred u/v/p from a previous solve on the same mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct InitialField {
    /// Cell-centred x-velocity.
    pub u: Vec<f64>,
    /// Cell-centred y-velocity.
    pub v: Vec<f64>,
    /// Cell-centred pressure.
    pub p: Vec<f64>,
    /// Cell-centred `(k, omega)` warm-start fields for SST cases
    /// (Phase 9 sweep continuation). Without them a warm-started
    /// SST point re-initialises turbulence from the inlet level
    /// while the velocity field is developed, and whether
    /// turbulence re-develops becomes path-dependent.
    pub turbulence: Option<(Vec<f64>, Vec<f64>)>,
}

/// Configuration of the steady SIMPLE solver.
#[derive(Clone)]
pub struct SteadyConfig {
    /// Density rho.
    pub density: f64,
    /// Dynamic viscosity mu.
    pub viscosity: f64,
    /// Venkatakrishnan limiter constant (steady default 5.0).
    pub limiter_k: f64,
    /// Relative tolerance of the inner pressure PCG (default 0.05).
    pub pressure_inner_tolerance: f64,
    /// Pressure preconditioner (IC(0) default, Jacobi for comparison).
    pub preconditioner: PreconditionerKind,
    /// Momentum under-relaxation factor.
    pub momentum_under_relaxation: f64,
    /// Pressure under-relaxation factor.
    pub pressure_under_relaxation: f64,
    /// Maximum outer (SIMPLE) iterations.
    pub max_iterations: usize,
    /// Normalised-residual convergence target.
    pub residual_tolerance: f64,
    /// Reference velocity for residual normalisation.
    pub reference_velocity: f64,
    /// Relative tolerance of the inner momentum BiCGSTAB.
    pub momentum_inner_tolerance: f64,
    /// Non-orthogonal corrector loops per outer iteration (>= 1).
    pub non_orthogonal_correctors: usize,
    /// Optional spatially varying inlet profile applied to every inlet
    /// patch (overrides patch velocity). Legacy single-profile hook;
    /// per-patch profiles in `inlet_profiles` take precedence.
    pub inlet_profile: Option<InletProfile>,
    /// Per-patch inlet profiles indexed by mesh patch index (`None` =
    /// uniform patch velocity / global `inlet_profile`). Resolve from a
    /// case with [`SteadyConfig::attach_inlet_profiles`]; this is what
    /// makes several inlets with distinct velocities/profiles work.
    pub inlet_profiles: Vec<Option<InletProfile>>,
    /// Initial velocity field value.
    pub initial_velocity: [f64; 2],
    /// Optional warm-start initial field (Phase 8 continuation, e.g.
    /// the previous operating point of a parameter sweep on the same
    /// mesh). Overrides `initial_velocity` and the zero pressure.
    pub initial_field: Option<InitialField>,
    /// Pseudo-transient continuation (Phase 8, steady only): local
    /// time stepping with this target cell CFL adds
    /// `rho*V/dt_local` to the momentum diagonal (and the matching
    /// explicit source), damping SIMPLE limit cycles in separated
    /// diffuser/impeller flows. The reported residual remains the
    /// true steady residual and the term vanishes at convergence.
    /// `None` (default) is the classic steady SIMPLE iteration.
    pub pseudo_transient_cfl: Option<f64>,
    /// Optional MRF rotating zone (Phase 5, absolute-velocity
    /// formulation). Resolve with [`SteadyConfig::attach_mrf`].
    pub mrf: Option<MrfConfig>,
    /// Optional k-omega SST turbulence closure (Phase 9). `None`
    /// (default) is the laminar Phase 1-8 path, unchanged.
    pub turbulence: Option<SstConfig>,
    /// Rayon worker threads (Phase 7). `0` = auto
    /// (`min(available cores, 2)`); `1` forces serial. Meshes below
    /// the parallel threshold stay serial regardless.
    pub num_threads: usize,
}

impl Default for SteadyConfig {
    fn default() -> Self {
        Self {
            density: 1.0,
            viscosity: 0.01,
            limiter_k: 5.0,
            pressure_inner_tolerance: 0.05,
            preconditioner: PreconditionerKind::Ic0,
            momentum_under_relaxation: 0.7,
            pressure_under_relaxation: 0.3,
            max_iterations: 5000,
            residual_tolerance: 1.0e-6,
            reference_velocity: 1.0,
            momentum_inner_tolerance: 1.0e-4,
            non_orthogonal_correctors: 1,
            inlet_profile: None,
            inlet_profiles: Vec::new(),
            initial_velocity: [0.0, 0.0],
            initial_field: None,
            pseudo_transient_cfl: None,
            mrf: None,
            turbulence: None,
            num_threads: 0,
        }
    }
}

impl SteadyConfig {
    /// Build from the shared declarative case definition so CLI and MCP see
    /// identical defaults.
    pub fn from_case(case: &CaseDefinition, reference_velocity: f64) -> Self {
        Self {
            density: case.density,
            viscosity: case.dynamic_viscosity,
            limiter_k: case.effective_limiter_k(),
            pressure_inner_tolerance: case.pressure_inner_tolerance,
            preconditioner: case.pressure_preconditioner,
            momentum_under_relaxation: case.momentum_under_relaxation,
            pressure_under_relaxation: case.pressure_under_relaxation,
            max_iterations: case.max_iterations as usize,
            residual_tolerance: case.residual_tolerance,
            reference_velocity,
            num_threads: case.num_threads.unwrap_or(0),
            pseudo_transient_cfl: case.pseudo_transient_cfl,
            momentum_inner_tolerance: case.momentum_inner_tolerance.unwrap_or(1.0e-4),
            non_orthogonal_correctors: case.non_orthogonal_correctors.unwrap_or(1),
            turbulence: SstConfig::from_case(case),
            ..Self::default()
        }
    }

    /// Resolve the case MRF settings (if any) against the mesh zones and
    /// attach them. Structured error when the named zone / rotating wall
    /// patch does not exist.
    pub fn attach_mrf(&mut self, mesh: &UnstructuredMesh, case: &CaseDefinition) -> CoreResult<()> {
        self.mrf = match &case.mrf {
            Some(settings) => Some(MrfConfig::from_settings(mesh, settings)?),
            None => None,
        };
        Ok(())
    }

    /// Resolve per-patch inlet profiles from the case boundary
    /// assignments against the mesh patches. Every inlet patch with a
    /// non-uniform profile (parabolic/radial) gets its own profile
    /// closure, so several inlets may carry distinct mean velocities
    /// and profile shapes (Phase 6; removes the former single distinct
    /// inlet restriction). Uniform inlets keep their patch velocity.
    pub fn attach_inlet_profiles(&mut self, mesh: &UnstructuredMesh, case: &CaseDefinition) {
        self.inlet_profiles = mesh
            .patches()
            .iter()
            .map(|patch| {
                let definition = case.boundary(&patch.name)?;
                if definition.kind != BoundaryKind::Inlet
                    || definition.profile == InletProfileKind::Uniform
                {
                    return None;
                }
                let definition = definition.clone();
                Some(Arc::new(move |point: [f64; 2]| definition.velocity_at(point)) as InletProfile)
            })
            .collect();
    }

    pub(crate) fn validate(&self) -> CoreResult<()> {
        let checks = [
            ("density", self.density),
            ("viscosity", self.viscosity),
            ("limiter_k", self.limiter_k),
            ("reference_velocity", self.reference_velocity),
        ];
        for (name, value) in checks {
            if !(value.is_finite() && value > 0.0) {
                return Err(CoreError::Numerical(format!(
                    "steady config: {name} must be finite and > 0, got {value}"
                )));
            }
        }
        for (name, value) in [
            ("momentum_under_relaxation", self.momentum_under_relaxation),
            ("pressure_under_relaxation", self.pressure_under_relaxation),
        ] {
            if !(value > 0.0 && value <= 1.0) {
                return Err(CoreError::Numerical(format!(
                    "steady config: {name} must be in (0, 1], got {value}"
                )));
            }
        }
        if let Some(cfl) = self.pseudo_transient_cfl {
            if !(cfl.is_finite() && cfl > 0.0) {
                return Err(CoreError::Numerical(format!(
                    "steady config: pseudo_transient_cfl must be finite and > 0, got {cfl}"
                )));
            }
        }
        if self.max_iterations == 0 || self.non_orthogonal_correctors == 0 {
            return Err(CoreError::Numerical(
                "steady config: iteration counts must be > 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Normalised residuals at one outer iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residuals {
    /// Outer iteration (1-based).
    pub iteration: usize,
    /// Continuity residual (mesh-independent normalisation).
    pub continuity: f64,
    /// x-momentum residual.
    pub momentum_u: f64,
    /// y-momentum residual.
    pub momentum_v: f64,
    /// Maximum of the three.
    pub overall: f64,
}

/// Outlet backflow diagnostics (`inletOutlet` stabilisation statistics).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BackflowDiagnostics {
    /// Number of pressure-outlet faces.
    pub outlet_faces: usize,
    /// Outlet faces with reversed flux `F_f < 0`.
    pub backflow_faces: usize,
    /// `backflow_faces / outlet_faces` (0 when there is no outlet).
    pub backflow_fraction: f64,
    /// Area-weighted backflow fraction.
    pub backflow_area_fraction: f64,
}

/// Result of a steady solve.
#[derive(Debug, Clone)]
pub struct SteadyResult {
    /// Cell-centred x-velocity.
    pub u: Vec<f64>,
    /// Cell-centred y-velocity.
    pub v: Vec<f64>,
    /// Cell-centred pressure.
    pub p: Vec<f64>,
    /// Face mass fluxes `F_f = rho U_f . Sf` (owner -> neighbour).
    pub face_flux: Vec<f64>,
    /// Outer iterations performed.
    pub iterations: usize,
    /// Whether the residual target was reached.
    pub converged: bool,
    /// Residual history (one entry per outer iteration).
    pub residual_history: Vec<Residuals>,
    /// Total inner PCG iterations over the whole solve.
    pub pressure_inner_iterations: usize,
    /// Total inner BiCGSTAB iterations (both components).
    pub momentum_inner_iterations: usize,
    /// Outlet backflow diagnostics at the final state.
    pub backflow: BackflowDiagnostics,
    /// Non-orthogonal corrector loops actually used per outer iteration
    /// (auto-escalated to at least 2 on strongly non-orthogonal meshes).
    pub non_orthogonal_correctors_used: usize,
    /// Worker threads actually used (1 = serial path taken).
    pub threads_used: usize,
    /// Pressure preconditioner actually used (`Auto` resolved).
    pub preconditioner_used: PreconditionerKind,
    /// AMG hierarchy levels (0 when AMG was not used).
    pub amg_levels: usize,
    /// AMG hierarchy heap footprint [bytes] (0 when not used).
    pub amg_memory_bytes: usize,
    /// AMG hierarchy builds during the solve (reuse amortises these).
    pub amg_builds: usize,
    /// Total AMG hierarchy build wall time [s].
    pub amg_build_seconds: f64,
    /// k-omega SST fields/diagnostics (`None` for laminar cases).
    pub turbulence: Option<TurbulenceResult>,
}

impl SteadyResult {
    /// Final residuals, if any iteration ran.
    pub fn final_residuals(&self) -> Option<Residuals> {
        self.residual_history.last().copied()
    }
}

/// Pre-allocated solver workspace (no allocation inside the iteration loop).
pub(crate) struct Workspace {
    pub(crate) lsq: LsqGradient,
    pub(crate) mom_matrix: CsrMatrix,
    pub(crate) p_matrix: CsrMatrix,
    /// For each face: matrix positions (owner->neighbour, neighbour->owner)
    /// in the shared sparsity pattern, `usize::MAX` on the boundary.
    pub(crate) face_pos: Vec<[usize; 2]>,
    pub(crate) rhs_u: Vec<f64>,
    pub(crate) rhs_v: Vec<f64>,
    pub(crate) rhs_p: Vec<f64>,
    pub(crate) grad_u: Vec<[f64; 2]>,
    pub(crate) grad_v: Vec<[f64; 2]>,
    pub(crate) grad_p: Vec<[f64; 2]>,
    pub(crate) grad_pcorr: Vec<[f64; 2]>,
    pub(crate) limiter_u: Vec<f64>,
    pub(crate) limiter_v: Vec<f64>,
    pub(crate) bnd_u: Vec<f64>,
    pub(crate) bnd_v: Vec<f64>,
    pub(crate) bnd_p: Vec<f64>,
    pub(crate) bnd_pcorr: Vec<f64>,
    pub(crate) d_cell: Vec<f64>,
    /// Per-cell pseudo-transient diagonal coefficient (Phase 8).
    pub(crate) pseudo_diag: Vec<f64>,
    pub(crate) imbalance: Vec<f64>,
    pub(crate) p_corr: Vec<f64>,
    pub(crate) tmp: Vec<f64>,
    pub(crate) bicg_ws: BicgstabWorkspace,
    pub(crate) pcg_ws: PcgWorkspace,
    pub(crate) ic0: Ic0Preconditioner,
    pub(crate) jacobi_mom: JacobiPreconditioner,
    pub(crate) jacobi_p: JacobiPreconditioner,
    /// Parallel context for this solve (Phase 7).
    pub(crate) par: ParallelContext,
    /// AMG hierarchy, built lazily and reused across outer iterations
    /// (rebuilt periodically; see `solve_pressure_correction`).
    pub(crate) amg: Option<AmgPreconditioner>,
    /// Outer iterations since the AMG hierarchy was built.
    pub(crate) amg_age: usize,
    pub(crate) amg_builds: usize,
    pub(crate) amg_build_seconds: f64,
    /// Reduction partials buffer (deterministic parallel sums).
    pub(crate) partials: Vec<f64>,
}

impl Workspace {
    pub(crate) fn new(mesh: &UnstructuredMesh, par: ParallelContext) -> CoreResult<Self> {
        let n = mesh.n_cells();
        let mut rows: Vec<Vec<usize>> = Vec::with_capacity(n);
        for p in 0..n {
            let mut row = vec![p];
            row.extend_from_slice(mesh.cell_neighbours(p));
            rows.push(row);
        }
        let mom_matrix = CsrMatrix::from_row_columns(&rows)?;
        let p_matrix = CsrMatrix::from_row_columns(&rows)?;
        let mut face_pos = Vec::with_capacity(mesh.n_faces());
        for face in mesh.faces() {
            match face.neighbour {
                Some(nb) => {
                    let a = mom_matrix.entry_index(face.owner, nb).ok_or_else(|| {
                        CoreError::Numerical("missing owner-neighbour matrix entry".to_owned())
                    })?;
                    let b = mom_matrix.entry_index(nb, face.owner).ok_or_else(|| {
                        CoreError::Numerical("missing neighbour-owner matrix entry".to_owned())
                    })?;
                    face_pos.push([a, b]);
                }
                None => face_pos.push([usize::MAX, usize::MAX]),
            }
        }
        let nf = mesh.n_faces();
        Ok(Self {
            lsq: LsqGradient::new(mesh)?,
            ic0: Ic0Preconditioner::new(&p_matrix),
            mom_matrix,
            p_matrix,
            face_pos,
            rhs_u: vec![0.0; n],
            rhs_v: vec![0.0; n],
            rhs_p: vec![0.0; n],
            grad_u: vec![[0.0, 0.0]; n],
            grad_v: vec![[0.0, 0.0]; n],
            grad_p: vec![[0.0, 0.0]; n],
            grad_pcorr: vec![[0.0, 0.0]; n],
            limiter_u: vec![1.0; n],
            limiter_v: vec![1.0; n],
            bnd_u: vec![0.0; nf],
            bnd_v: vec![0.0; nf],
            bnd_p: vec![0.0; nf],
            bnd_pcorr: vec![0.0; nf],
            d_cell: vec![0.0; n],
            pseudo_diag: vec![0.0; n],
            imbalance: vec![0.0; n],
            p_corr: vec![0.0; n],
            tmp: vec![0.0; n],
            bicg_ws: BicgstabWorkspace::new(n),
            pcg_ws: PcgWorkspace::new(n),
            jacobi_mom: JacobiPreconditioner::new(n),
            jacobi_p: JacobiPreconditioner::new(n),
            par,
            amg: None,
            amg_age: 0,
            amg_builds: 0,
            amg_build_seconds: 0.0,
            partials: vec![0.0; reduction_partials(n.max(mesh.n_faces()))],
        })
    }
}

pub(crate) fn boundary_velocity(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    face_id: usize,
) -> Option<[f64; 2]> {
    let face = &mesh.faces()[face_id];
    let patch = face.patch?;
    // MRF rotating wall patches move rigidly with the zone, whatever
    // uniform velocity the patch was declared with.
    if let Some(mrf) = &config.mrf {
        if mrf.patch_rotates(patch) {
            return Some(mrf.frame_velocity(face.centre));
        }
    }
    match mesh.patches()[patch].bc {
        BoundaryCondition::Wall { velocity } => Some(velocity),
        BoundaryCondition::RotatingWall { centre, omega } => Some([
            -omega * (face.centre[1] - centre[1]),
            omega * (face.centre[0] - centre[0]),
        ]),
        BoundaryCondition::Inlet { velocity } => Some(
            match config.inlet_profiles.get(patch).and_then(|p| p.as_ref()) {
                Some(profile) => profile(face.centre),
                None => match &config.inlet_profile {
                    Some(profile) => profile(face.centre),
                    None => velocity,
                },
            },
        ),
        // Symmetry: zero normal flux but tangential velocity is extrapolated,
        // so no Dirichlet value is supplied for gradients/reconstruction.
        BoundaryCondition::Symmetry => None,
        BoundaryCondition::PressureOutlet { .. } => None,
    }
}

/// Assemble the momentum matrix and right-hand sides for the current fields.
///
/// Equation per cell: `sum_f F_f u_f - sum_f mu Sf.grad(u)_f = -sum_f p_f Sf`
/// with upwind-implicit convection, deferred second-order correction, and
/// over-relaxed non-orthogonal diffusion decomposition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_momentum(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    ws: &mut Workspace,
    p: &[f64],
    face_flux: &[f64],
    u: &[f64],
    v: &[f64],
    mu_eff: Option<&[f64]>,
    wall_mu: Option<&[f64]>,
) {
    let mu = config.viscosity;
    // Effective (molecular + turbulent) viscosity of a cell; the
    // laminar path (`mu_eff = None`) is bit-identical to Phase 1-8.
    let cell_mu = |cell: usize| mu_eff.map(|field| field[cell]).unwrap_or(mu);
    ws.mom_matrix.zero_values();
    for i in 0..mesh.n_cells() {
        ws.rhs_u[i] = 0.0;
        ws.rhs_v[i] = 0.0;
    }
    let centres = mesh.cell_centres();
    for (fi, face) in mesh.faces().iter().enumerate() {
        let owner = face.owner;
        let f = face_flux[fi];
        match face.neighbour {
            Some(nb) => {
                // Pressure source -p_f Sf (owner) / +p_f Sf (neighbour).
                let p_f = face.interp_g * p[owner] + (1.0 - face.interp_g) * p[nb];
                ws.rhs_u[owner] -= p_f * face.sf[0];
                ws.rhs_v[owner] -= p_f * face.sf[1];
                ws.rhs_u[nb] += p_f * face.sf[0];
                ws.rhs_v[nb] += p_f * face.sf[1];

                let g_mu = face.interp_g;
                let mu_f = g_mu * cell_mu(owner) + (1.0 - g_mu) * cell_mu(nb);
                let diff = mu_f * face.alpha;
                let [pos_on, pos_no] = ws.face_pos[fi];
                let diag_o = ws.mom_matrix.diag_pos(owner);
                let diag_n = ws.mom_matrix.diag_pos(nb);
                // MRF: momentum convection uses the relative flux
                // F_r = F_abs - rho (omega x r_f) . S_f on the rotating
                // side of the face (absolute flux on the stationary side;
                // both coincide on a circular interface where the frame
                // velocity is tangential). Continuity keeps F_abs.
                let mrf = config.mrf.as_ref();
                let f_owner = relative_flux(
                    mrf,
                    mrf.map(|m| m.cell_rotates(owner)).unwrap_or(false),
                    config.density,
                    face.centre,
                    face.sf,
                    f,
                );
                let f_neigh = relative_flux(
                    mrf,
                    mrf.map(|m| m.cell_rotates(nb)).unwrap_or(false),
                    config.density,
                    face.centre,
                    face.sf,
                    f,
                );
                // Convection (upwind implicit) + orthogonal diffusion.
                ws.mom_matrix.add_at(diag_o, f_owner.max(0.0) + diff);
                ws.mom_matrix.add_at(pos_on, f_owner.min(0.0) - diff);
                ws.mom_matrix.add_at(diag_n, (-f_neigh).max(0.0) + diff);
                ws.mom_matrix.add_at(pos_no, (-f_neigh).min(0.0) - diff);
                // Explicit non-orthogonal diffusion correction.
                let g = face.interp_g;
                let gu_f = [
                    g * ws.grad_u[owner][0] + (1.0 - g) * ws.grad_u[nb][0],
                    g * ws.grad_u[owner][1] + (1.0 - g) * ws.grad_u[nb][1],
                ];
                let gv_f = [
                    g * ws.grad_v[owner][0] + (1.0 - g) * ws.grad_v[nb][0],
                    g * ws.grad_v[owner][1] + (1.0 - g) * ws.grad_v[nb][1],
                ];
                let corr_u = mu_f * (face.k[0] * gu_f[0] + face.k[1] * gu_f[1]);
                let corr_v = mu_f * (face.k[0] * gv_f[0] + face.k[1] * gv_f[1]);
                ws.rhs_u[owner] += corr_u;
                ws.rhs_v[owner] += corr_v;
                ws.rhs_u[nb] -= corr_u;
                ws.rhs_v[nb] -= corr_v;
                // Deferred second-order upwind correction (limited), per
                // side so MRF relative fluxes upwind consistently.
                for (cell, flux, sign) in [(owner, f_owner, -1.0), (nb, f_neigh, 1.0)] {
                    let up = if flux >= 0.0 { owner } else { nb };
                    let dx = face.centre[0] - centres[up][0];
                    let dy = face.centre[1] - centres[up][1];
                    let du = ws.limiter_u[up] * (ws.grad_u[up][0] * dx + ws.grad_u[up][1] * dy);
                    let dv = ws.limiter_v[up] * (ws.grad_v[up][0] * dx + ws.grad_v[up][1] * dy);
                    ws.rhs_u[cell] += sign * flux * du;
                    ws.rhs_v[cell] += sign * flux * dv;
                }
            }
            None => {
                let patch = face.patch.unwrap_or(0);
                let bc = mesh.patches()[patch].bc;
                let p_f = match bc {
                    BoundaryCondition::PressureOutlet { pressure } => pressure,
                    _ => p[owner],
                };
                ws.rhs_u[owner] -= p_f * face.sf[0];
                ws.rhs_v[owner] -= p_f * face.sf[1];
                let diag_o = ws.mom_matrix.diag_pos(owner);
                // Convective flux for momentum: relative flux in the
                // rotating zone; exactly zero on a rotating wall
                // (impermeable solid, F_r,w = 0) even though the
                // continuity flux there is the absolute swept flux
                // F_abs,w = rho (omega x r_w) . S_w.
                let mrf = config.mrf.as_ref();
                let rotating_wall = matches!(bc, BoundaryCondition::RotatingWall { .. })
                    || mrf.map(|m| m.patch_rotates(patch)).unwrap_or(false);
                let f_conv = if rotating_wall {
                    0.0
                } else {
                    relative_flux(
                        mrf,
                        mrf.map(|m| m.cell_rotates(owner)).unwrap_or(false),
                        config.density,
                        face.centre,
                        face.sf,
                        f,
                    )
                };
                match bc {
                    BoundaryCondition::Wall { .. }
                    | BoundaryCondition::RotatingWall { .. }
                    | BoundaryCondition::Inlet { .. } => {
                        let ub = boundary_velocity(mesh, config, fi).unwrap_or([0.0, 0.0]);
                        // Known convective flux (relative flux under MRF).
                        ws.rhs_u[owner] -= f_conv * ub[0];
                        ws.rhs_v[owner] -= f_conv * ub[1];
                        // Dirichlet diffusion (wall-normal finite difference
                        // coefficient mu*alpha = mu*area/d_perp on orthogonal
                        // faces) + non-orthogonal correction. With SST the
                        // wall faces use the automatic-wall-treatment
                        // effective viscosity (Spalding law), inlets the
                        // owner-cell effective viscosity.
                        let is_wall = matches!(
                            bc,
                            BoundaryCondition::Wall { .. } | BoundaryCondition::RotatingWall { .. }
                        ) || rotating_wall;
                        let mu_b = if is_wall {
                            wall_mu.map(|field| field[fi]).unwrap_or(mu)
                        } else {
                            cell_mu(owner)
                        };
                        let diff = mu_b * face.alpha;
                        ws.mom_matrix.add_at(diag_o, diff);
                        ws.rhs_u[owner] += diff * ub[0]
                            + mu_b
                                * (face.k[0] * ws.grad_u[owner][0]
                                    + face.k[1] * ws.grad_u[owner][1]);
                        ws.rhs_v[owner] += diff * ub[1]
                            + mu_b
                                * (face.k[0] * ws.grad_v[owner][0]
                                    + face.k[1] * ws.grad_v[owner][1]);
                    }
                    BoundaryCondition::PressureOutlet { .. } => {
                        if f_conv >= 0.0 {
                            // Outflow: upwind implicit + deferred correction.
                            ws.mom_matrix.add_at(diag_o, f_conv);
                            let dx = face.centre[0] - centres[owner][0];
                            let dy = face.centre[1] - centres[owner][1];
                            let du = ws.limiter_u[owner]
                                * (ws.grad_u[owner][0] * dx + ws.grad_u[owner][1] * dy);
                            let dv = ws.limiter_v[owner]
                                * (ws.grad_v[owner][0] * dx + ws.grad_v[owner][1] * dy);
                            ws.rhs_u[owner] -= f_conv * du;
                            ws.rhs_v[owner] -= f_conv * dv;
                        }
                        // Backflow (f < 0): inletOutlet sets the inflow
                        // velocity to zero, so the known convective term
                        // f * 0 contributes nothing and no diagonal is added.
                        // This is the stabilisation that prevents a strong
                        // vortex leaving the outlet from injecting the
                        // extrapolated interior velocity back upstream.
                    }
                    BoundaryCondition::Symmetry => {
                        // Zero flux, zero normal gradient: nothing to add.
                    }
                }
            }
        }
    }
    // MRF Coriolis source -rho (omega x u) V_P in rotating-zone cells
    // (explicit in the outer iteration; no centrifugal source term).
    if let Some(mrf) = &config.mrf {
        for i in 0..mesh.n_cells() {
            if mrf.cell_rotates(i) {
                let source = coriolis_source(
                    mrf.omega,
                    config.density,
                    [u[i], v[i]],
                    mesh.cell_volumes()[i],
                );
                ws.rhs_u[i] += source[0];
                ws.rhs_v[i] += source[1];
            }
        }
    }
}

pub(crate) fn cell_imbalance(
    mesh: &UnstructuredMesh,
    face_flux: &[f64],
    out: &mut [f64],
    par: &ParallelContext,
) {
    // Cell-based gather (each cell sums its own faces in mesh order):
    // parallel-safe and deterministic, unlike the face-scatter form.
    let eval = |cell: usize| -> f64 {
        let mut sum = 0.0;
        for &fi in mesh.cell_faces(cell) {
            let face = &mesh.faces()[fi];
            if face.owner == cell {
                sum += face_flux[fi];
            } else {
                sum -= face_flux[fi];
            }
        }
        sum
    };
    if par.enabled_for(out.len()) {
        out.par_iter_mut()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(cell, value)| *value = eval(cell));
    } else {
        for (cell, value) in out.iter_mut().enumerate() {
            *value = eval(cell);
        }
    }
}

/// Choi (1999) time-consistent Rhie-Chow correction data.
///
/// `delta_old[f] = F_f^n - rho * interp(u^n)_f . Sf` is the difference
/// between the previous time step's face mass flux and the flux of the
/// interpolated previous cell velocities (likewise `delta_old2` at
/// `n-1`). The face flux gains
/// `(rho d_f / dt) * (b1 * delta_old - b2 * delta_old2)`, where
/// `(b1, b2) = (1, 0)` for BDF1 and `(2, 1/2)` for BDF2. As `dt -> 0`,
/// `rho d_f / dt -> 1 / a0` (`a0 = 1` BDF1, `3/2` BDF2), so the
/// pressure-velocity coupling encoded in the old face flux is carried
/// into the new step instead of vanishing with `d_f`; this removes the
/// spurious dependence of the solution on `dt`.
pub(crate) struct ChoiCorrection<'a> {
    /// Fixed time step.
    pub dt: f64,
    /// BDF old-step coefficient (1 for BDF1, 2 for BDF2).
    pub b1: f64,
    /// BDF older-step coefficient (0 for BDF1, 1/2 for BDF2).
    pub b2: f64,
    /// `F^n - rho interp(u^n).Sf` per face.
    pub delta_old: &'a [f64],
    /// `F^{n-1} - rho interp(u^{n-1}).Sf` per face (zeros for BDF1).
    pub delta_old2: &'a [f64],
}

/// Rhie-Chow face mass fluxes from the current velocity/pressure fields.
///
/// With `choi = Some(..)` the time-consistent (Choi 1999) correction is
/// added on interior and pressure-outlet faces; prescribed-flux faces
/// (wall/inlet/symmetry) are exact and uncorrected.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rhie_chow_flux(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    ws: &Workspace,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    face_flux: &mut [f64],
    choi: Option<&ChoiCorrection<'_>>,
) {
    let rho = config.density;
    // Face-parallel (Phase 7): each face flux is independent.
    let eval = |fi: usize, face: &crate::mesh::Face| -> f64 {
        let mut flux: f64;
        let owner = face.owner;
        match face.neighbour {
            Some(nb) => {
                let g = face.interp_g;
                let u_f = [
                    g * u[owner] + (1.0 - g) * u[nb],
                    g * v[owner] + (1.0 - g) * v[nb],
                ];
                let d_f = g * ws.d_cell[owner] + (1.0 - g) * ws.d_cell[nb];
                let grad_p_f = [
                    g * ws.grad_p[owner][0] + (1.0 - g) * ws.grad_p[nb][0],
                    g * ws.grad_p[owner][1] + (1.0 - g) * ws.grad_p[nb][1],
                ];
                let n = [face.sf[0] / face.area, face.sf[1] / face.area];
                let n_dot_d = n[0] * face.d[0] + n[1] * face.d[1];
                let lambda = ((p[nb] - p[owner])
                    - (grad_p_f[0] * face.d[0] + grad_p_f[1] * face.d[1]))
                    / n_dot_d;
                let u_rc = [u_f[0] - d_f * lambda * n[0], u_f[1] - d_f * lambda * n[1]];
                flux = rho * (u_rc[0] * face.sf[0] + u_rc[1] * face.sf[1]);
                if let Some(choi) = choi {
                    flux += (rho * d_f / choi.dt)
                        * (choi.b1 * choi.delta_old[fi] - choi.b2 * choi.delta_old2[fi]);
                }
            }
            None => {
                let patch = face.patch.unwrap_or(0);
                match mesh.patches()[patch].bc {
                    BoundaryCondition::Wall { .. }
                    | BoundaryCondition::RotatingWall { .. }
                    | BoundaryCondition::Inlet { .. } => {
                        // Absolute flux. On a rotating wall this is the
                        // swept flux F_abs,w = rho (omega x r_w) . S_w
                        // (zero only when the wall is circular).
                        let ub = boundary_velocity(mesh, config, fi).unwrap_or([0.0, 0.0]);
                        flux = rho * (ub[0] * face.sf[0] + ub[1] * face.sf[1]);
                    }
                    BoundaryCondition::Symmetry => {
                        flux = 0.0;
                    }
                    BoundaryCondition::PressureOutlet { pressure } => {
                        let n = [face.sf[0] / face.area, face.sf[1] / face.area];
                        let n_dot_d = n[0] * face.d[0] + n[1] * face.d[1];
                        let lambda = ((pressure - p[owner])
                            - (ws.grad_p[owner][0] * face.d[0] + ws.grad_p[owner][1] * face.d[1]))
                            / n_dot_d;
                        let u_rc = [
                            u[owner] - ws.d_cell[owner] * lambda * n[0],
                            v[owner] - ws.d_cell[owner] * lambda * n[1],
                        ];
                        flux = rho * (u_rc[0] * face.sf[0] + u_rc[1] * face.sf[1]);
                        if let Some(choi) = choi {
                            flux += (rho * ws.d_cell[owner] / choi.dt)
                                * (choi.b1 * choi.delta_old[fi] - choi.b2 * choi.delta_old2[fi]);
                        }
                    }
                }
            }
        }
        flux
    };
    if ws.par.enabled_for(face_flux.len()) {
        face_flux
            .par_iter_mut()
            .zip(mesh.faces().par_iter())
            .enumerate()
            .with_min_len(4096)
            .for_each(|(fi, (out, face))| *out = eval(fi, face));
    } else {
        for (fi, face) in mesh.faces().iter().enumerate() {
            face_flux[fi] = eval(fi, face);
        }
    }
}

/// Assemble the pressure-correction system `A p' = rhs`.
///
/// `grad_pcorr` holds the explicit non-orthogonal correction gradient
/// (zero on the first corrector loop).
pub(crate) fn assemble_pressure_correction(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    ws: &mut Workspace,
    face_flux: &[f64],
) {
    let rho = config.density;
    ws.p_matrix.zero_values();
    cell_imbalance(mesh, face_flux, &mut ws.imbalance, &ws.par);
    for i in 0..mesh.n_cells() {
        ws.rhs_p[i] = -ws.imbalance[i];
    }
    let mut has_outlet = false;
    for (fi, face) in mesh.faces().iter().enumerate() {
        let owner = face.owner;
        match face.neighbour {
            Some(nb) => {
                let g = face.interp_g;
                let d_f = g * ws.d_cell[owner] + (1.0 - g) * ws.d_cell[nb];
                let coeff = rho * d_f * face.alpha;
                let [pos_on, pos_no] = ws.face_pos[fi];
                let diag_o = ws.p_matrix.diag_pos(owner);
                let diag_n = ws.p_matrix.diag_pos(nb);
                ws.p_matrix.add_at(diag_o, coeff);
                ws.p_matrix.add_at(pos_on, -coeff);
                ws.p_matrix.add_at(diag_n, coeff);
                ws.p_matrix.add_at(pos_no, -coeff);
                let grad_f = [
                    g * ws.grad_pcorr[owner][0] + (1.0 - g) * ws.grad_pcorr[nb][0],
                    g * ws.grad_pcorr[owner][1] + (1.0 - g) * ws.grad_pcorr[nb][1],
                ];
                let corr = rho * d_f * (face.k[0] * grad_f[0] + face.k[1] * grad_f[1]);
                ws.rhs_p[owner] += corr;
                ws.rhs_p[nb] -= corr;
            }
            None => {
                let patch = face.patch.unwrap_or(0);
                if let BoundaryCondition::PressureOutlet { .. } = mesh.patches()[patch].bc {
                    has_outlet = true;
                    let coeff = rho * ws.d_cell[owner] * face.alpha;
                    let diag_o = ws.p_matrix.diag_pos(owner);
                    ws.p_matrix.add_at(diag_o, coeff);
                    ws.rhs_p[owner] += rho
                        * ws.d_cell[owner]
                        * (face.k[0] * ws.grad_pcorr[owner][0]
                            + face.k[1] * ws.grad_pcorr[owner][1]);
                }
            }
        }
    }
    if !has_outlet {
        // Closed domain: pressure level is undetermined. Anchor cell 0 with
        // a symmetric penalty beta * e0 e0^T (keeps the matrix SPD for PCG,
        // unlike row replacement). The mean pressure is also removed after
        // each update.
        let diag0 = ws.p_matrix.diag_pos(0);
        let beta = ws.p_matrix.value_at(diag0).abs().max(1.0e-30);
        ws.p_matrix.add_at(diag0, beta);
    }
}

/// Apply the pressure-correction flux update to `face_flux`.
pub(crate) fn correct_flux(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    ws: &Workspace,
    face_flux: &mut [f64],
) {
    let rho = config.density;
    // Face-parallel (Phase 7): correction delta per face.
    let eval = |face: &crate::mesh::Face| -> f64 {
        let mut delta = 0.0;
        let owner = face.owner;
        match face.neighbour {
            Some(nb) => {
                let g = face.interp_g;
                let d_f = g * ws.d_cell[owner] + (1.0 - g) * ws.d_cell[nb];
                let grad_f = [
                    g * ws.grad_pcorr[owner][0] + (1.0 - g) * ws.grad_pcorr[nb][0],
                    g * ws.grad_pcorr[owner][1] + (1.0 - g) * ws.grad_pcorr[nb][1],
                ];
                delta -= rho
                    * d_f
                    * (face.alpha * (ws.p_corr[nb] - ws.p_corr[owner])
                        + face.k[0] * grad_f[0]
                        + face.k[1] * grad_f[1]);
            }
            None => {
                let patch = face.patch.unwrap_or(0);
                if let BoundaryCondition::PressureOutlet { .. } = mesh.patches()[patch].bc {
                    delta -= rho
                        * ws.d_cell[owner]
                        * (face.alpha * (0.0 - ws.p_corr[owner])
                            + face.k[0] * ws.grad_pcorr[owner][0]
                            + face.k[1] * ws.grad_pcorr[owner][1]);
                }
            }
        }
        delta
    };
    if ws.par.enabled_for(face_flux.len()) {
        face_flux
            .par_iter_mut()
            .zip(mesh.faces().par_iter())
            .with_min_len(4096)
            .for_each(|(out, face)| *out += eval(face));
    } else {
        for (fi, face) in mesh.faces().iter().enumerate() {
            face_flux[fi] += eval(face);
        }
    }
}

/// AMG hierarchy rebuild interval [pressure solves]. A stale
/// hierarchy only affects PCG iteration count (the fine operator is
/// always current), so a long interval amortises build cost safely.
pub(crate) const AMG_REBUILD_INTERVAL: usize = 500;

/// Solve the assembled pressure-correction system in `ws` with the
/// configured preconditioner (`Auto` resolved by size). Returns the
/// PCG inner iteration count.
///
/// AMG policy (Phase 7): the hierarchy is built from the current
/// pressure matrix on first use and **reused** across outer
/// iterations, rebuilt every 500 pressure solves. The matrix drifts
/// only through the Rhie-Chow `d_cell` coefficients, so a stale
/// hierarchy remains an effective SPD preconditioner; rebuilding
/// every solve would erase the AMG advantage. IC(0) is refactorised
/// every solve as before (its factorisation is comparatively cheap
/// and serial).
pub(crate) fn solve_pressure_correction(
    ws: &mut Workspace,
    config: &SteadyConfig,
    max_inner: usize,
) -> CoreResult<usize> {
    let kind = config.preconditioner.resolve(ws.p_matrix.size());
    let par = ws.par;
    let report = match kind {
        PreconditionerKind::Ic0 | PreconditionerKind::Auto => {
            ws.ic0.factorize(&ws.p_matrix)?;
            let Workspace {
                p_matrix,
                rhs_p,
                p_corr,
                pcg_ws,
                ic0,
                ..
            } = ws;
            // IC(0) forward/back substitution is inherently serial;
            // SpMV and reductions around it are parallel.
            pcg_par(
                p_matrix,
                rhs_p,
                p_corr,
                config.pressure_inner_tolerance,
                max_inner,
                pcg_ws,
                &par,
                |r, z| ic0.solve(r, z),
            )?
        }
        PreconditionerKind::Jacobi => {
            ws.jacobi_p.factorize(&ws.p_matrix)?;
            let Workspace {
                p_matrix,
                rhs_p,
                p_corr,
                pcg_ws,
                jacobi_p,
                ..
            } = ws;
            pcg_par(
                p_matrix,
                rhs_p,
                p_corr,
                config.pressure_inner_tolerance,
                max_inner,
                pcg_ws,
                &par,
                |r, z| jacobi_p.solve_par(r, z, &par),
            )?
        }
        PreconditionerKind::Amg => {
            if ws.amg.is_none() || ws.amg_age >= AMG_REBUILD_INTERVAL {
                let started = std::time::Instant::now();
                ws.amg = Some(AmgPreconditioner::new(&ws.p_matrix)?);
                ws.amg_build_seconds += started.elapsed().as_secs_f64();
                ws.amg_builds += 1;
                ws.amg_age = 0;
            }
            ws.amg_age += 1;
            let Workspace {
                p_matrix,
                rhs_p,
                p_corr,
                pcg_ws,
                amg,
                ..
            } = ws;
            let amg = match amg {
                Some(amg) => amg,
                None => {
                    return Err(CoreError::Numerical(
                        "AMG hierarchy missing after build".to_owned(),
                    ))
                }
            };
            pcg_par(
                p_matrix,
                rhs_p,
                p_corr,
                config.pressure_inner_tolerance,
                max_inner,
                pcg_ws,
                &par,
                |r, z| amg.solve(r, z, &par),
            )?
        }
    };
    Ok(report.iterations)
}

/// Solve a steady case with SIMPLE. See module documentation.
pub fn solve_steady(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    control: &SolveControl,
) -> CoreResult<SteadyResult> {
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
        solve_steady_inner(mesh, config, control, par)
    })
}

fn solve_steady_inner(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    control: &SolveControl,
    par: ParallelContext,
) -> CoreResult<SteadyResult> {
    let n = mesh.n_cells();
    let mut ws = Workspace::new(mesh, par)?;
    let mut sst_state = match config.turbulence {
        Some(sst) => Some(SstState::new(
            mesh,
            config,
            sst,
            &par,
            config
                .initial_field
                .as_ref()
                .and_then(|field| field.turbulence.as_ref()),
        )?),
        None => None,
    };
    let (mut u, mut v, mut p) = match &config.initial_field {
        Some(field) => {
            if field.u.len() != n || field.v.len() != n || field.p.len() != n {
                return Err(CoreError::Numerical(format!(
                    "steady config: initial_field lengths ({}, {}, {}) do not                      match mesh cell count {n}",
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
                    "steady config: initial_field contains non-finite values".to_owned(),
                ));
            }
            (field.u.clone(), field.v.clone(), field.p.clone())
        }
        None => (
            vec![config.initial_velocity[0]; n],
            vec![config.initial_velocity[1]; n],
            vec![0.0; n],
        ),
    };
    let mut face_flux = vec![0.0; mesh.n_faces()];
    // Initial fluxes from the initial velocity (boundary-exact).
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
                    boundary_velocity(mesh, config, fi).unwrap_or([u[face.owner], v[face.owner]]);
                config.density * (ub[0] * face.sf[0] + ub[1] * face.sf[1])
            }
        };
    }

    // On strongly non-orthogonal meshes a single pressure-correction pass
    // leaves the explicit non-orthogonal flux correction inconsistent with
    // the solved system and the iteration can diverge (observed at 38.7
    // degrees); two corrector loops are the standard remedy and are
    // therefore enforced automatically above 10 degrees.
    let effective_correctors = if mesh.max_non_orthogonality_deg() > 10.0 {
        config.non_orthogonal_correctors.max(2)
    } else {
        config.non_orthogonal_correctors
    };
    let has_outlet = mesh
        .patches()
        .iter()
        .any(|patch| matches!(patch.bc, BoundaryCondition::PressureOutlet { .. }));
    let mut history: Vec<Residuals> = Vec::new();
    let mut pressure_inner_total = 0usize;
    let mut momentum_inner_total = 0usize;
    let mut converged = false;
    let mut iterations_done = 0usize;

    for iteration in 1..=config.max_iterations {
        control.check_cancelled()?;
        iterations_done = iteration;

        // Gradients + limiters for the current fields.
        for (fi, face) in mesh.faces().iter().enumerate() {
            if face.patch.is_some() {
                match boundary_velocity(mesh, config, fi) {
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
            state.refresh(mesh, config, &ws, &u, &v);
        }
        let (mu_eff, wall_mu) = match &sst_state {
            Some(state) => (
                Some(state.mu_eff.as_slice()),
                Some(state.wall_mu.as_slice()),
            ),
            None => (None, None),
        };
        assemble_momentum(
            mesh, config, &mut ws, &p, &face_flux, &u, &v, mu_eff, wall_mu,
        );

        // --- Residuals (mesh-refinement-independent normalisation) ---
        cell_imbalance(mesh, &face_flux, &mut ws.imbalance, &ws.par);
        let sum_abs_flux: f64 = abs_sum_par(&face_flux, &par, &mut ws.partials);
        let flux_scale = sum_abs_flux
            .max(config.density * config.reference_velocity * mesh.total_area().sqrt() * 1.0e-12);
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
            // SST convergence requires the k/omega equations too
            // (residuals from the previous segregated sweep).
            overall = overall.max(state.k_residual).max(state.omega_residual);
        }
        history.push(Residuals {
            iteration,
            continuity,
            momentum_u,
            momentum_v,
            overall,
        });
        control.report_progress(SolveProgress {
            iteration: iteration as u64,
            residual: Some(overall),
            fraction: None,
        });
        if !overall.is_finite() {
            return Err(CoreError::Numerical(format!(
                "steady SIMPLE diverged at iteration {iteration} (residual {overall})"
            )));
        }
        if overall < config.residual_tolerance {
            converged = true;
            break;
        }
        if iteration == config.max_iterations {
            break;
        }

        // --- Pseudo-transient continuation (Phase 8, optional) ---
        // Local time stepping: coeff_i = sum_f |F_f| / CFL adds
        // rho*V/dt_local to the momentum diagonal with the matching
        // explicit source coeff_i * u_old. Applied after the true
        // steady residual above, so convergence reporting is exact
        // and the term vanishes at a steady solution.
        if let Some(cfl) = config.pseudo_transient_cfl {
            for value in ws.pseudo_diag.iter_mut() {
                *value = 0.0;
            }
            for (fi, face) in mesh.faces().iter().enumerate() {
                let flux = face_flux[fi].abs();
                ws.pseudo_diag[face.owner] += flux;
                if let Some(nb) = face.neighbour {
                    ws.pseudo_diag[nb] += flux;
                }
            }
            for i in 0..n {
                let coeff = ws.pseudo_diag[i] / cfl;
                ws.pseudo_diag[i] = coeff;
                let diag_pos = ws.mom_matrix.diag_pos(i);
                ws.mom_matrix.add_at(diag_pos, coeff);
                ws.rhs_u[i] += coeff * u[i];
                ws.rhs_v[i] += coeff * v[i];
            }
        }

        // --- Momentum solves with under-relaxation ---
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
        let max_inner = (10 * n).max(1000);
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

        // --- Rhie-Chow flux + pressure correction ---
        rhie_chow_flux(mesh, config, &ws, &u, &v, &p, &mut face_flux, None);
        for g in ws.grad_pcorr.iter_mut() {
            *g = [0.0, 0.0];
        }
        for val in ws.p_corr.iter_mut() {
            *val = 0.0;
        }
        for _corrector in 0..effective_correctors {
            assemble_pressure_correction(mesh, config, &mut ws, &face_flux);
            pressure_inner_total += solve_pressure_correction(&mut ws, config, max_inner)?;
            // Gradient of p' for velocity/flux correction and the next
            // non-orthogonal corrector.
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
        correct_flux(mesh, config, &ws, &mut face_flux);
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
        // Segregated SST sweep with the corrected face fluxes.
        if let Some(state) = &mut sst_state {
            solve_scalars(mesh, config, &mut ws, state, &u, &v, &face_flux, None)?;
        }
    }

    let backflow = crate::postprocess::backflow_diagnostics(mesh, &face_flux);
    let turbulence = match &mut sst_state {
        Some(state) => {
            // Final wall-treatment refresh so y+ / nut diagnostics
            // match the reported fields exactly.
            pressure_boundary_values(mesh, &p, &mut ws.bnd_p);
            for (fi, face) in mesh.faces().iter().enumerate() {
                if face.patch.is_some() {
                    match boundary_velocity(mesh, config, fi) {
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
            ws.lsq.compute3_par(
                [&u, &v, &p],
                [&ws.bnd_u, &ws.bnd_v, &ws.bnd_p],
                [&mut ws.grad_u, &mut ws.grad_v, &mut ws.grad_p],
                &par,
            );
            state.refresh(mesh, config, &ws, &u, &v);
            Some(state.result(mesh, config))
        }
        None => None,
    };
    Ok(SteadyResult {
        u,
        v,
        p,
        face_flux,
        iterations: iterations_done,
        converged,
        residual_history: history,
        pressure_inner_iterations: pressure_inner_total,
        momentum_inner_iterations: momentum_inner_total,
        backflow,
        non_orthogonal_correctors_used: effective_correctors,
        threads_used: par.threads(),
        preconditioner_used: config.preconditioner.resolve(n),
        amg_levels: ws.amg.as_ref().map(|amg| amg.n_levels()).unwrap_or(0),
        amg_memory_bytes: ws.amg.as_ref().map(|amg| amg.memory_bytes()).unwrap_or(0),
        amg_builds: ws.amg_builds,
        amg_build_seconds: ws.amg_build_seconds,
        turbulence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Patch;

    pub(crate) fn cavity_mesh(nx: usize, ny: usize) -> CoreResult<UnstructuredMesh> {
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        UnstructuredMesh::quad_grid(
            nx,
            ny,
            [
                Patch::new("west", wall),
                Patch::new("east", wall),
                Patch::new("south", wall),
                Patch::new(
                    "lid",
                    BoundaryCondition::Wall {
                        velocity: [1.0, 0.0],
                    },
                ),
            ],
            |x, y| [x, y],
        )
    }

    #[test]
    fn cavity_re100_converges_and_centre_velocity_is_physical() -> CoreResult<()> {
        let mesh = cavity_mesh(24, 24)?;
        let config = SteadyConfig {
            viscosity: 0.01,
            max_iterations: 3000,
            residual_tolerance: 1.0e-6,
            ..SteadyConfig::default()
        };
        let result = solve_steady(&mesh, &config, &SolveControl::new())?;
        assert!(result.converged, "residuals {:?}", result.final_residuals());
        // u at the cavity centre should be negative (return flow), Ghia
        // Re=100: u(0.5, 0.5) = -0.20581.
        let mut best = (f64::INFINITY, 0.0);
        for (i, c) in mesh.cell_centres().iter().enumerate() {
            let d = (c[0] - 0.5).powi(2) + (c[1] - 0.5).powi(2);
            if d < best.0 {
                best = (d, result.u[i]);
            }
        }
        assert!((best.1 + 0.20581).abs() < 0.03, "centre u {}", best.1);
        Ok(())
    }

    #[test]
    fn poiseuille_wall_force_downstream_positive() -> CoreResult<()> {
        let patches = [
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
        ];
        let mesh = UnstructuredMesh::quad_grid(40, 10, patches, |x, y| [4.0 * x, y])?;
        let config = SteadyConfig {
            viscosity: 0.01,
            max_iterations: 3000,
            inlet_profile: Some(std::sync::Arc::new(|pt: [f64; 2]| {
                [6.0 * pt[1] * (1.0 - pt[1]), 0.0]
            })),
            initial_velocity: [1.0, 0.0],
            ..SteadyConfig::default()
        };
        let result = solve_steady(&mesh, &config, &SolveControl::new())?;
        assert!(result.converged, "{:?}", result.final_residuals());
        let bottom =
            crate::postprocess::wall_force(&mesh, "bottom", &result.u, &result.v, &result.p, 0.01)?;
        let top =
            crate::postprocess::wall_force(&mesh, "top", &result.u, &result.v, &result.p, 0.01)?;
        // Fluid drags both walls downstream: Fx > 0, total near analytic
        // 2 * tau_w * L = 2 * 6 mu U_mean/H * L = 0.48.
        assert!(bottom.force[0] > 0.0 && top.force[0] > 0.0);
        let total = bottom.force[0] + top.force[0];
        assert!((total - 0.48).abs() < 0.02, "Fx total {total}");
        assert_eq!(result.backflow.backflow_faces, 0);
        let mb = crate::postprocess::mass_balance(&mesh, &result.face_flux);
        assert!(mb.relative_imbalance < 1.0e-6, "{mb:?}");
        Ok(())
    }

    #[test]
    fn warm_start_restart_converges_immediately_and_validates_length() -> CoreResult<()> {
        let mesh = cavity_mesh(16, 16)?;
        let config = SteadyConfig {
            viscosity: 0.01,
            max_iterations: 3000,
            residual_tolerance: 1.0e-6,
            ..SteadyConfig::default()
        };
        let cold = solve_steady(&mesh, &config, &SolveControl::new())?;
        assert!(cold.converged);
        // Restarting from the converged field (Phase 8 continuation)
        // must stay converged in a handful of iterations.
        let warm_config = SteadyConfig {
            initial_field: Some(InitialField {
                u: cold.u.clone(),
                v: cold.v.clone(),
                p: cold.p.clone(),
                turbulence: None,
            }),
            ..config.clone()
        };
        let warm = solve_steady(&mesh, &warm_config, &SolveControl::new())?;
        assert!(warm.converged, "{:?}", warm.final_residuals());
        assert!(
            warm.iterations < cold.iterations / 4,
            "warm {} vs cold {} iterations",
            warm.iterations,
            cold.iterations
        );
        // A field from another mesh is a structured error.
        let bad_config = SteadyConfig {
            initial_field: Some(InitialField {
                u: vec![0.0; 3],
                v: vec![0.0; 3],
                p: vec![0.0; 3],
                turbulence: None,
            }),
            ..config
        };
        assert!(solve_steady(&mesh, &bad_config, &SolveControl::new()).is_err());
        Ok(())
    }

    #[test]
    fn pseudo_transient_converges_to_same_steady_solution() -> CoreResult<()> {
        let mesh = cavity_mesh(16, 16)?;
        let base = SteadyConfig {
            viscosity: 0.01,
            max_iterations: 3000,
            residual_tolerance: 1.0e-6,
            ..SteadyConfig::default()
        };
        let classic = solve_steady(&mesh, &base, &SolveControl::new())?;
        let pseudo = solve_steady(
            &mesh,
            &SteadyConfig {
                pseudo_transient_cfl: Some(2.0),
                ..base.clone()
            },
            &SolveControl::new(),
        )?;
        assert!(classic.converged && pseudo.converged);
        // Same steady solution up to the Rhie-Chow d_cell dependence
        // on the (vanishing at convergence) pseudo-transient diagonal:
        // mean difference is tiny, the max sits at the lid-corner
        // singularity.
        let (max_diff, mean_diff) = classic
            .u
            .iter()
            .zip(pseudo.u.iter())
            .fold((0.0_f64, 0.0_f64), |(mx, sum), (a, b)| {
                (mx.max((a - b).abs()), sum + (a - b).abs())
            });
        let mean_diff = mean_diff / classic.u.len() as f64;
        assert!(mean_diff < 1.0e-3, "mean u diff {mean_diff}");
        assert!(max_diff < 0.02, "max u diff {max_diff}");
        // Illegal CFL is a structured error.
        assert!(solve_steady(
            &mesh,
            &SteadyConfig {
                pseudo_transient_cfl: Some(0.0),
                ..base
            },
            &SolveControl::new()
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn cancellation_is_honoured() -> CoreResult<()> {
        let mesh = cavity_mesh(8, 8)?;
        let control = SolveControl::new();
        control.cancel();
        let config = SteadyConfig::default();
        assert!(matches!(
            solve_steady(&mesh, &config, &control),
            Err(CoreError::Cancelled)
        ));
        Ok(())
    }

    #[test]
    fn dual_inlets_with_distinct_profiles_keep_flow_ratio() -> CoreResult<()> {
        // 2x1 channel fed from the west (parabolic, mean 1.2 over
        // height 1 -> Q_west = 1.2) and from the north (parabolic,
        // mean downward 0.3 over width 2 -> Q_north = 0.6); east is a
        // pressure outlet, south a wall. Distinct per-patch profiles
        // must both be honoured (Phase 6 multi-inlet).
        let patches = [
            Patch::new(
                "inlet_west",
                BoundaryCondition::Inlet {
                    velocity: [1.2, 0.0],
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
                "inlet_north",
                BoundaryCondition::Inlet {
                    velocity: [0.0, -0.3],
                },
            ),
        ];
        let mesh = UnstructuredMesh::quad_grid(40, 20, patches, |x, y| [2.0 * x, y])?;
        let case = CaseDefinition {
            dynamic_viscosity: 0.05,
            boundaries: vec![
                crate::case::BoundaryPatchDefinition {
                    name: "inlet_west".to_owned(),
                    kind: BoundaryKind::Inlet,
                    velocity: [1.2, 0.0],
                    profile: InletProfileKind::ParabolicY {
                        y_min: 0.0,
                        y_max: 1.0,
                    },
                    ..Default::default()
                },
                crate::case::BoundaryPatchDefinition {
                    name: "inlet_north".to_owned(),
                    kind: BoundaryKind::Inlet,
                    velocity: [0.0, -0.3],
                    profile: InletProfileKind::ParabolicX {
                        x_min: 0.0,
                        x_max: 2.0,
                    },
                    ..Default::default()
                },
            ],
            ..CaseDefinition::default()
        };
        let mut config = SteadyConfig {
            viscosity: 0.05,
            max_iterations: 3000,
            initial_velocity: [0.5, 0.0],
            ..SteadyConfig::default()
        };
        config.attach_inlet_profiles(&mesh, &case);
        assert!(config.inlet_profiles[0].is_some());
        assert!(config.inlet_profiles[3].is_some());
        let result = solve_steady(&mesh, &config, &SolveControl::new())?;
        assert!(result.converged, "{:?}", result.final_residuals());
        let patch_flow = |name: &str| -> f64 {
            let patch = mesh.patch_index(name).unwrap_or(usize::MAX);
            mesh.patch_faces(patch)
                .iter()
                .map(|&fi| result.face_flux[fi])
                .sum()
        };
        // Inlet mass fluxes are negative (into the domain), rho = 1.
        let q_west = -patch_flow("inlet_west");
        let q_north = -patch_flow("inlet_north");
        let q_out = patch_flow("outlet");
        assert!((q_west - 1.2).abs() < 0.02, "Q_west {q_west}");
        assert!((q_north - 0.6).abs() < 0.02, "Q_north {q_north}");
        assert!(
            (q_west / q_north - 2.0).abs() < 0.05,
            "flow ratio {}",
            q_west / q_north
        );
        assert!((q_out - 1.8).abs() < 0.02, "Q_out {q_out}");
        let mb = crate::postprocess::mass_balance(&mesh, &result.face_flux);
        assert!(mb.relative_imbalance < 1.0e-6, "{mb:?}");
        Ok(())
    }
}
