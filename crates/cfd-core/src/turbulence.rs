//! Menter k-omega SST turbulence model (Phase 9).
//!
//! Two-equation eddy-viscosity closure on the unstructured face-based
//! mesh path, segregated inside the steady SIMPLE outer iteration:
//! momentum sees the effective viscosity `mu + mu_t`, then the `k` and
//! `omega` transport equations are solved with the same face mass
//! fluxes (upwind-implicit convection, deferred limited second-order
//! correction, over-relaxed non-orthogonal diffusion), and the eddy
//! viscosity is refreshed with the Bradshaw limiter.
//!
//! Model (Menter 1994/2003 constants):
//! - transport diffusion `mu + sigma_k mu_t` / `mu + sigma_omega mu_t`
//!   with `F1`-blended coefficients,
//! - blending functions `F1`, `F2` from the exact wall distance `d_w`
//!   (point-to-segment distance to the nearest wall face, precomputed
//!   once through a BVH spatial index, Phase 10; exact branch and
//!   bound, bitwise identical to the brute-force scan),
//! - cross-diffusion source `(1 - F1) * 2 rho sigma_omega2 / omega *
//!   grad(k) . grad(omega)`,
//! - production limiter `P_k = min(mu_t S^2, 10 beta* rho k omega)`
//!   in both equations; omega production in the SST-2003 form
//!   `alpha P_k / (rho nu_t)` (Phase 10: the algebraically
//!   equivalent-when-unlimited `alpha (omega/k) P_k` form lets omega
//!   collapse to a degenerate zero fixed point where the Bradshaw
//!   limiter is active, spiking `nu_t` in low-strain cells),
//! - Bradshaw eddy-viscosity limiter
//!   `nu_t = a1 k / max(a1 omega, S F2)`,
//! - positivity: destruction terms are linearised implicitly into the
//!   diagonal (`beta* rho omega` for `k`, `beta rho omega` for
//!   `omega`) and both fields are floored after each solve.
//!
//! Automatic wall treatment: the wall shear follows Spalding's law of
//! the wall (viscous sublayer `u+ = y+` blending smoothly into
//! `u+ = (1/kappa) ln y+ + 5.0`), so one formulation covers low-Re
//! meshes (`y+ < 5`, where it reduces to the exact viscous shear and
//! `omega_w = 6 nu / (beta1 y1^2)`) and wall-function meshes
//! (`y+ in [30, 300]`). The wall `omega` blends the viscous value with
//! the log-layer value `u_tau / (sqrt(beta*) kappa y)` in quadrature
//! (Menter's blending). `k` takes a Dirichlet zero wall value.

use rayon::prelude::*;

use crate::case::{CaseDefinition, TurbulenceModel};
use crate::error::{CoreError, CoreResult};
use crate::gradient::compute_limiter2_par;
use crate::linalg::bicgstab_par;
use crate::mesh::{BoundaryCondition, UnstructuredMesh};
use crate::mrf::relative_flux;
use crate::parallel::ParallelContext;
use crate::simple::{boundary_velocity, SteadyConfig, Workspace};

/// von Karman constant.
pub const KAPPA: f64 = 0.41;
/// Log-law intercept `B` in `u+ = (1/kappa) ln y+ + B`.
pub const LOG_LAW_B: f64 = 5.0;
/// `beta*` (k destruction coefficient).
pub const BETA_STAR: f64 = 0.09;
/// Bradshaw constant `a1`.
pub const A1: f64 = 0.31;
/// Inner (k-omega) set: sigma_k1.
pub const SIGMA_K1: f64 = 0.85;
/// Outer (k-epsilon transformed) set: sigma_k2.
pub const SIGMA_K2: f64 = 1.0;
/// Inner set: sigma_omega1.
pub const SIGMA_OMEGA1: f64 = 0.5;
/// Outer set: sigma_omega2.
pub const SIGMA_OMEGA2: f64 = 0.856;
/// Inner set: beta1.
pub const BETA1: f64 = 0.075;
/// Outer set: beta2.
pub const BETA2: f64 = 0.0828;
/// Inner set: alpha1 (gamma1). Menter-Kuntz-Langtry (2003)
/// redefined the 1994 value 0.553 to exactly 5/9.
pub const ALPHA1: f64 = 5.0 / 9.0;
/// Outer set: alpha2.
pub const ALPHA2: f64 = 0.44;
/// Production limiter constant `c1` in `P_k <= c1 beta* rho k omega`.
pub const PRODUCTION_LIMITER_C1: f64 = 10.0;
/// Floor for `k` [m^2/s^2] (positivity safeguard).
pub const K_FLOOR: f64 = 1.0e-14;
/// Floor for `omega` [1/s] (positivity safeguard).
pub const OMEGA_FLOOR: f64 = 1.0e-10;
/// Cap on `mu_t / mu` (runaway safeguard; physical values are far
/// below this in the validated cases and the cap is reported via
/// `nut_ratio_max` when approached).
pub const NUT_RATIO_CAP: f64 = 1.0e6;

/// SST solver settings resolved from a case definition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SstConfig {
    /// Inlet turbulence intensity `I`.
    pub intensity: f64,
    /// Inlet turbulent-to-molecular viscosity ratio `mu_t / mu`.
    pub viscosity_ratio: f64,
    /// Velocity scale for the inlet `k` [m/s]: the largest inlet speed
    /// in the case (falling back to the reference velocity).
    pub inlet_velocity_scale: f64,
    /// Under-relaxation of the k/omega equations.
    pub under_relaxation: f64,
}

impl SstConfig {
    /// Resolve from a case definition; `None` for laminar cases.
    pub fn from_case(case: &CaseDefinition) -> Option<Self> {
        if case.turbulence_model != TurbulenceModel::KOmegaSst {
            return None;
        }
        let mut scale = (case.inlet_velocity[0].powi(2) + case.inlet_velocity[1].powi(2)).sqrt();
        for boundary in &case.boundaries {
            if boundary.kind == crate::case::BoundaryKind::Inlet {
                let speed = (boundary.velocity[0].powi(2) + boundary.velocity[1].powi(2)).sqrt();
                scale = scale.max(speed);
            }
        }
        if scale <= 0.0 {
            scale = case.effective_reference_velocity();
        }
        Some(Self {
            intensity: case.turbulence_intensity,
            viscosity_ratio: case.turbulent_viscosity_ratio,
            inlet_velocity_scale: scale,
            under_relaxation: 0.8,
        })
    }

    /// Inlet turbulent kinetic energy `k_in = 1.5 (I U)^2`.
    pub fn inlet_k(&self) -> f64 {
        1.5 * (self.intensity * self.inlet_velocity_scale).powi(2)
    }

    /// Inlet specific dissipation from the viscosity ratio:
    /// `omega_in = rho k_in / (ratio * mu)`.
    pub fn inlet_omega(&self, density: f64, viscosity: f64) -> f64 {
        density * self.inlet_k() / (self.viscosity_ratio * viscosity)
    }
}

/// Wall `y+` statistics over all wall faces.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct YPlusStats {
    /// Number of wall faces.
    pub faces: usize,
    /// Minimum face `y+`.
    pub min: f64,
    /// Area-weighted mean face `y+`.
    pub mean: f64,
    /// Maximum face `y+`.
    pub max: f64,
}

/// Turbulence fields and diagnostics of a converged steady solve.
#[derive(Debug, Clone)]
pub struct TurbulenceResult {
    /// Cell-centred turbulent kinetic energy `k` [m^2/s^2].
    pub k: Vec<f64>,
    /// Cell-centred specific dissipation `omega` [1/s].
    pub omega: Vec<f64>,
    /// Cell-centred kinematic eddy viscosity `nu_t` [m^2/s].
    pub nut: Vec<f64>,
    /// Wall `y+` statistics (automatic wall treatment).
    pub yplus: YPlusStats,
    /// Per-face wall `y+` (0 on non-wall faces), for rendering.
    pub wall_yplus: Vec<f64>,
    /// Maximum `mu_t / mu` in the domain.
    pub nut_ratio_max: f64,
    /// Area-weighted mean `mu_t / mu` over wall-adjacent cells is not
    /// tracked; this is the volume-weighted domain mean.
    pub nut_ratio_mean: f64,
    /// Final normalised k-equation residual.
    pub k_residual: f64,
    /// Final normalised omega-equation residual.
    pub omega_residual: f64,
    /// Per-outer-iteration `[k_residual, omega_residual]` history.
    pub residual_history: Vec<[f64; 2]>,
}

/// Exact distance from a point to a segment.
fn point_segment_distance(point: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [point[0] - a[0], point[1] - a[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if len2 > 0.0 {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = ap[0] - t * ab[0];
    let dy = ap[1] - t * ab[1];
    (dx * dx + dy * dy).sqrt()
}

/// Wall face segments (solid walls incl. rotating walls and MRF
/// rotating-wall patches).
fn wall_segments(mesh: &UnstructuredMesh, config: &SteadyConfig) -> Vec<[[f64; 2]; 2]> {
    let mut segments = Vec::new();
    for face in mesh.faces() {
        if let Some(patch) = face.patch {
            let is_wall = mesh.patches()[patch].bc.is_wall()
                || config
                    .mrf
                    .as_ref()
                    .map(|mrf| mrf.patch_rotates(patch))
                    .unwrap_or(false);
            if is_wall {
                segments.push([mesh.nodes()[face.nodes[0]], mesh.nodes()[face.nodes[1]]]);
            }
        }
    }
    segments
}

/// One BVH node over wall segments (Phase 10 spatial index).
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    /// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]`.
    bbox: [f64; 4],
    /// Left child node index (`usize::MAX` for a leaf).
    left: usize,
    /// Right child node index (`usize::MAX` for a leaf).
    right: usize,
    /// Leaf segment range start in the reordered segment array.
    start: usize,
    /// Leaf segment range end (exclusive).
    end: usize,
}

/// Bounding-volume hierarchy over wall segments for exact
/// nearest-segment queries (Phase 10). Branch and bound: a node is
/// pruned only when the point-to-AABB distance exceeds the best exact
/// point-to-segment distance found so far, so the result is the exact
/// minimum (bitwise the same `f64` as the brute-force scan, which
/// takes the minimum of the same per-segment values). Build is a
/// top-down median split on segment centroids along the longest
/// centroid axis; leaves hold at most 8 segments.
#[derive(Debug, Clone)]
pub struct WallDistanceIndex {
    /// Segments reordered by the BVH build.
    segments: Vec<[[f64; 2]; 2]>,
    /// BVH nodes (node 0 is the root).
    nodes: Vec<BvhNode>,
}

impl WallDistanceIndex {
    /// Build the index over `segments` (must be non-empty for queries
    /// to be meaningful; an empty index returns `f64::INFINITY`).
    pub fn new(mut segments: Vec<[[f64; 2]; 2]>) -> Self {
        let mut nodes = Vec::new();
        if !segments.is_empty() {
            let end = segments.len();
            Self::build(&mut segments, 0, end, &mut nodes);
        }
        Self { segments, nodes }
    }

    fn build(
        segments: &mut [[[f64; 2]; 2]],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut bbox = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut centroid_box = bbox;
        for segment in &segments[start..end] {
            for point in segment {
                bbox[0] = bbox[0].min(point[0]);
                bbox[1] = bbox[1].min(point[1]);
                bbox[2] = bbox[2].max(point[0]);
                bbox[3] = bbox[3].max(point[1]);
            }
            let centroid = [
                0.5 * (segment[0][0] + segment[1][0]),
                0.5 * (segment[0][1] + segment[1][1]),
            ];
            centroid_box[0] = centroid_box[0].min(centroid[0]);
            centroid_box[1] = centroid_box[1].min(centroid[1]);
            centroid_box[2] = centroid_box[2].max(centroid[0]);
            centroid_box[3] = centroid_box[3].max(centroid[1]);
        }
        let index = nodes.len();
        nodes.push(BvhNode {
            bbox,
            left: usize::MAX,
            right: usize::MAX,
            start,
            end,
        });
        const LEAF_SIZE: usize = 8;
        if end - start > LEAF_SIZE {
            let extent_x = centroid_box[2] - centroid_box[0];
            let extent_y = centroid_box[3] - centroid_box[1];
            if extent_x > 0.0 || extent_y > 0.0 {
                let axis = if extent_x >= extent_y { 0 } else { 1 };
                let mid = start + (end - start) / 2;
                segments[start..end].select_nth_unstable_by(mid - start, |a, b| {
                    let ca = 0.5 * (a[0][axis] + a[1][axis]);
                    let cb = 0.5 * (b[0][axis] + b[1][axis]);
                    ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
                });
                let left = Self::build(segments, start, mid, nodes);
                let right = Self::build(segments, mid, end, nodes);
                nodes[index].left = left;
                nodes[index].right = right;
            }
        }
        index
    }

    /// Number of indexed segments.
    pub fn n_segments(&self) -> usize {
        self.segments.len()
    }

    /// Number of BVH nodes.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Heap footprint estimate [bytes] (segments + nodes).
    pub fn memory_bytes(&self) -> usize {
        self.segments.len() * std::mem::size_of::<[[f64; 2]; 2]>()
            + self.nodes.len() * std::mem::size_of::<BvhNode>()
    }

    /// Exact distance from `point` to the nearest indexed segment.
    pub fn nearest_distance(&self, point: [f64; 2]) -> f64 {
        if self.nodes.is_empty() {
            return f64::INFINITY;
        }
        let mut best = f64::INFINITY;
        // Fixed-size traversal stack: tree depth is O(log n), far
        // below this bound for any mesh that fits in memory.
        let mut stack = [0_usize; 128];
        let mut depth = 1_usize;
        while depth > 0 {
            depth -= 1;
            let node = &self.nodes[stack[depth]];
            // Point-to-AABB distance (lower bound on segment distance).
            let dx = (node.bbox[0] - point[0])
                .max(point[0] - node.bbox[2])
                .max(0.0);
            let dy = (node.bbox[1] - point[1])
                .max(point[1] - node.bbox[3])
                .max(0.0);
            if dx * dx + dy * dy > best * best {
                continue;
            }
            if node.left == usize::MAX {
                for segment in &self.segments[node.start..node.end] {
                    let d = point_segment_distance(point, segment[0], segment[1]);
                    if d < best {
                        best = d;
                    }
                }
            } else if depth + 2 <= stack.len() {
                stack[depth] = node.left;
                stack[depth + 1] = node.right;
                depth += 2;
            } else {
                // Unreachable for balanced median-split trees; fall
                // back to scanning this node's whole range exactly.
                for segment in &self.segments[node.start..node.end] {
                    let d = point_segment_distance(point, segment[0], segment[1]);
                    if d < best {
                        best = d;
                    }
                }
            }
        }
        best
    }
}

/// Exact wall distance `d_w` of every cell centre: minimum
/// point-to-segment distance to any wall face, evaluated once before
/// the iteration loop (parallel over cells) through the BVH spatial
/// index ([`WallDistanceIndex`], Phase 10). The index returns the
/// exact minimum, bitwise identical to the brute-force scan
/// ([`wall_distance_brute_force`]).
pub fn wall_distance(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    par: &ParallelContext,
) -> CoreResult<Vec<f64>> {
    let segments = wall_segments(mesh, config);
    if segments.is_empty() {
        return Err(CoreError::Numerical(
            "k-omega SST needs at least one wall patch for the wall distance".to_owned(),
        ));
    }
    let index = WallDistanceIndex::new(segments);
    let mut distance = vec![0.0; mesh.n_cells()];
    let eval = |centre: [f64; 2]| -> f64 { index.nearest_distance(centre).max(1.0e-14) };
    if par.enabled_for(distance.len()) {
        distance
            .par_iter_mut()
            .zip(mesh.cell_centres().par_iter())
            .with_min_len(1024)
            .for_each(|(out, centre)| *out = eval(*centre));
    } else {
        for (out, centre) in distance.iter_mut().zip(mesh.cell_centres().iter()) {
            *out = eval(*centre);
        }
    }
    Ok(distance)
}

/// Brute-force exact wall distance `O(n_cells * n_wall_faces)`, kept
/// as the reference implementation the BVH index is validated
/// against (Phase 10) and for small-mesh benchmarking.
pub fn wall_distance_brute_force(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    par: &ParallelContext,
) -> CoreResult<Vec<f64>> {
    let segments = wall_segments(mesh, config);
    if segments.is_empty() {
        return Err(CoreError::Numerical(
            "k-omega SST needs at least one wall patch for the wall distance".to_owned(),
        ));
    }
    let mut distance = vec![0.0; mesh.n_cells()];
    let eval = |centre: [f64; 2]| -> f64 {
        let mut best = f64::INFINITY;
        for segment in &segments {
            let d = point_segment_distance(centre, segment[0], segment[1]);
            if d < best {
                best = d;
            }
        }
        best.max(1.0e-14)
    };
    if par.enabled_for(distance.len()) {
        distance
            .par_iter_mut()
            .zip(mesh.cell_centres().par_iter())
            .with_min_len(1024)
            .for_each(|(out, centre)| *out = eval(*centre));
    } else {
        for (out, centre) in distance.iter_mut().zip(mesh.cell_centres().iter()) {
            *out = eval(*centre);
        }
    }
    Ok(distance)
}

/// Spalding law of the wall: `y+` as a function of `u+`
/// (`u+ = y+` in the viscous sublayer,
/// `u+ = (1/kappa) ln y+ + B` in the log layer).
pub fn spalding_y_plus(u_plus: f64) -> f64 {
    let ku = KAPPA * u_plus;
    u_plus + (-KAPPA * LOG_LAW_B).exp() * (ku.exp() - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0)
}

/// Invert Spalding's law: `u+` for a given `y+` (Newton, safeguarded).
pub fn spalding_u_plus(y_plus: f64) -> f64 {
    if y_plus <= 0.0 {
        return 0.0;
    }
    // Initial guess: viscous or log law, whichever is smaller.
    let mut u = y_plus.min((1.0 / KAPPA) * y_plus.max(1.0).ln() + LOG_LAW_B);
    for _ in 0..50 {
        let ku = KAPPA * u;
        let e = (-KAPPA * LOG_LAW_B).exp();
        let f = spalding_y_plus(u) - y_plus;
        let df = 1.0 + e * (KAPPA * ku.exp() - KAPPA - KAPPA * ku - 0.5 * KAPPA * ku * ku);
        let step = f / df;
        u -= step;
        if u < 0.0 {
            u = 0.5 * (u + step);
        }
        if step.abs() < 1.0e-13 * (1.0 + u) {
            break;
        }
    }
    u.max(0.0)
}

/// Automatic wall treatment at one wall face.
///
/// Given the tangential relative speed `|U_t|` of the wall-adjacent
/// cell centre at wall-normal distance `y`, solve Spalding's law for
/// the friction velocity `u_tau`. Returns
/// `(u_tau, y_plus, omega_w, mu_wall)` where `mu_wall` is the
/// effective dynamic viscosity that makes the wall-normal finite
/// difference `mu_wall |U_t| / y` reproduce `tau_w = rho u_tau^2`
/// exactly (molecular `mu` in the viscous sublayer).
pub fn wall_treatment(
    tangential_speed: f64,
    y: f64,
    density: f64,
    viscosity: f64,
) -> (f64, f64, f64, f64) {
    let nu = viscosity / density;
    let y = y.max(1.0e-14);
    let omega_viscous = 6.0 * nu / (BETA1 * y * y);
    if tangential_speed <= 0.0 {
        return (0.0, 0.0, omega_viscous, viscosity);
    }
    // Bracket: laminar estimate is a lower bound (u+ <= y+), double
    // until the Spalding velocity overshoots.
    let mut lo = (nu * tangential_speed / y).sqrt();
    let mut hi = lo * 2.0;
    let velocity = |u_tau: f64| u_tau * spalding_u_plus(u_tau * y / nu);
    for _ in 0..80 {
        if velocity(hi) >= tangential_speed {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if velocity(mid) < tangential_speed {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u_tau = 0.5 * (lo + hi);
    let y_plus = u_tau * y / nu;
    let omega_log = u_tau / (BETA_STAR.sqrt() * KAPPA * y);
    let omega_w = (omega_viscous * omega_viscous + omega_log * omega_log).sqrt();
    let mu_wall = density * u_tau * u_tau * y / tangential_speed;
    (u_tau, y_plus, omega_w, mu_wall.max(viscosity))
}

/// Blending function `F1` (1 = inner k-omega set, 0 = outer set).
pub fn blending_f1(k: f64, omega: f64, distance: f64, nu: f64, rho: f64, cd_komega: f64) -> f64 {
    let d = distance.max(1.0e-14);
    let cd = cd_komega.max(1.0e-20);
    let arg1 = (k.max(0.0).sqrt() / (BETA_STAR * omega.max(OMEGA_FLOOR) * d))
        .max(500.0 * nu / (d * d * omega.max(OMEGA_FLOOR)))
        .min(4.0 * rho * SIGMA_OMEGA2 * k.max(0.0) / (cd * d * d));
    (arg1.powi(4)).tanh()
}

/// Blending function `F2` (Bradshaw limiter activation).
pub fn blending_f2(k: f64, omega: f64, distance: f64, nu: f64) -> f64 {
    let d = distance.max(1.0e-14);
    let arg2 = (2.0 * k.max(0.0).sqrt() / (BETA_STAR * omega.max(OMEGA_FLOOR) * d))
        .max(500.0 * nu / (d * d * omega.max(OMEGA_FLOOR)));
    (arg2 * arg2).tanh()
}

/// `F1`-blended coefficient `phi = F1 phi1 + (1 - F1) phi2`.
pub fn blend(f1: f64, phi1: f64, phi2: f64) -> f64 {
    f1 * phi1 + (1.0 - f1) * phi2
}

/// Bradshaw-limited kinematic eddy viscosity
/// `nu_t = a1 k / max(a1 omega, S F2)`.
pub fn eddy_viscosity(k: f64, omega: f64, strain: f64, f2: f64) -> f64 {
    A1 * k.max(0.0) / (A1 * omega.max(OMEGA_FLOOR)).max(strain * f2)
}

/// Limited production per unit volume
/// `P_k = min(mu_t S^2, c1 beta* rho k omega)`.
pub fn production(mu_t: f64, strain: f64, rho: f64, k: f64, omega: f64) -> f64 {
    (mu_t * strain * strain).min(PRODUCTION_LIMITER_C1 * BETA_STAR * rho * k.max(0.0) * omega)
}

/// Strain-rate magnitude `S = sqrt(2 S_ij S_ij)` from velocity gradients.
pub fn strain_magnitude(grad_u: [f64; 2], grad_v: [f64; 2]) -> f64 {
    let sxx = grad_u[0];
    let syy = grad_v[1];
    let sxy = 0.5 * (grad_u[1] + grad_v[0]);
    (2.0 * (sxx * sxx + syy * syy + 2.0 * sxy * sxy)).sqrt()
}

/// Pre-allocated SST state (fields + scratch), created once per solve.
pub(crate) struct SstState {
    pub(crate) config: SstConfig,
    pub(crate) wall_distance: Vec<f64>,
    pub(crate) k: Vec<f64>,
    pub(crate) omega: Vec<f64>,
    pub(crate) nut: Vec<f64>,
    pub(crate) mu_eff: Vec<f64>,
    /// Effective wall viscosity per face (wall faces only).
    pub(crate) wall_mu: Vec<f64>,
    pub(crate) wall_yplus: Vec<f64>,
    pub(crate) grad_k: Vec<[f64; 2]>,
    pub(crate) grad_omega: Vec<[f64; 2]>,
    pub(crate) limiter_k: Vec<f64>,
    pub(crate) limiter_omega: Vec<f64>,
    pub(crate) bnd_k: Vec<f64>,
    pub(crate) bnd_omega: Vec<f64>,
    pub(crate) strain: Vec<f64>,
    pub(crate) f1: Vec<f64>,
    pub(crate) gamma: Vec<f64>,
    pub(crate) source_diag: Vec<f64>,
    pub(crate) source_rhs: Vec<f64>,
    pub(crate) k_residual: f64,
    pub(crate) omega_residual: f64,
    pub(crate) residual_history: Vec<[f64; 2]>,
}

impl SstState {
    pub(crate) fn new(
        mesh: &UnstructuredMesh,
        config: &SteadyConfig,
        sst: SstConfig,
        par: &ParallelContext,
        initial: Option<&(Vec<f64>, Vec<f64>)>,
    ) -> CoreResult<Self> {
        let n = mesh.n_cells();
        let k_in = sst.inlet_k().max(K_FLOOR);
        let omega_in = sst
            .inlet_omega(config.density, config.viscosity)
            .max(OMEGA_FLOOR);
        let nut_cap = NUT_RATIO_CAP * config.viscosity / config.density;
        let (k, omega) = match initial {
            Some((k0, omega0)) => {
                if k0.len() != n || omega0.len() != n {
                    return Err(CoreError::Numerical(format!(
                        "initial turbulence field has {}/{} cells, mesh has {n}",
                        k0.len(),
                        omega0.len()
                    )));
                }
                if k0.iter().chain(omega0.iter()).any(|v| !v.is_finite()) {
                    return Err(CoreError::Numerical(
                        "initial turbulence field contains non-finite values".to_owned(),
                    ));
                }
                (
                    k0.iter().map(|v| v.max(K_FLOOR)).collect::<Vec<_>>(),
                    omega0
                        .iter()
                        .map(|v| v.max(OMEGA_FLOOR))
                        .collect::<Vec<_>>(),
                )
            }
            None => (vec![k_in; n], vec![omega_in; n]),
        };
        let nut: Vec<f64> = k
            .iter()
            .zip(omega.iter())
            .map(|(ki, oi)| (ki / oi).min(nut_cap))
            .collect();
        let mu_eff: Vec<f64> = nut
            .iter()
            .map(|nut_i| config.viscosity + config.density * nut_i)
            .collect();
        Ok(Self {
            config: sst,
            wall_distance: wall_distance(mesh, config, par)?,
            k,
            omega,
            nut,
            mu_eff,
            wall_mu: vec![config.viscosity; mesh.n_faces()],
            wall_yplus: vec![0.0; mesh.n_faces()],
            grad_k: vec![[0.0, 0.0]; n],
            grad_omega: vec![[0.0, 0.0]; n],
            limiter_k: vec![1.0; n],
            limiter_omega: vec![1.0; n],
            bnd_k: vec![0.0; mesh.n_faces()],
            bnd_omega: vec![0.0; mesh.n_faces()],
            strain: vec![0.0; n],
            f1: vec![1.0; n],
            gamma: vec![0.0; n],
            source_diag: vec![0.0; n],
            source_rhs: vec![0.0; n],
            k_residual: 1.0,
            omega_residual: 1.0,
            residual_history: Vec::new(),
        })
    }

    /// Refresh strain, blending, eddy viscosity, effective viscosity
    /// and per-face wall treatment from the current fields/gradients.
    pub(crate) fn refresh(
        &mut self,
        mesh: &UnstructuredMesh,
        config: &SteadyConfig,
        ws: &Workspace,
        u: &[f64],
        v: &[f64],
    ) {
        let rho = config.density;
        let mu = config.viscosity;
        let nu = mu / rho;
        // Cross-diffusion needs grad(k), grad(omega); they are computed
        // in solve_scalars, so F1 here uses the latest gradients.
        for i in 0..mesh.n_cells() {
            self.strain[i] = strain_magnitude(ws.grad_u[i], ws.grad_v[i]);
            let cd = cross_diffusion(rho, self.omega[i], self.grad_k[i], self.grad_omega[i]);
            self.f1[i] = blending_f1(self.k[i], self.omega[i], self.wall_distance[i], nu, rho, cd);
            let f2 = blending_f2(self.k[i], self.omega[i], self.wall_distance[i], nu);
            let nut = eddy_viscosity(self.k[i], self.omega[i], self.strain[i], f2)
                .min(NUT_RATIO_CAP * nu);
            // NOTE: eddy-viscosity under-relaxation was tried for
            // the segregated coupling and rejected on measurement:
            // in the high-Re impeller the Bradshaw limiter collapses
            // the initial nut in high-strain cells before k grows,
            // and relaxing nut then starves production so turbulence
            // never develops (nut_ratio_mean 0.3-0.8 vs 25-50
            // unrelaxed, backflow returning to the laminar value).
            self.nut[i] = nut;
            self.mu_eff[i] = mu + rho * nut;
        }
        // Per-face automatic wall treatment.
        for (fi, face) in mesh.faces().iter().enumerate() {
            let Some(patch) = face.patch else { continue };
            let is_wall = mesh.patches()[patch].bc.is_wall()
                || config
                    .mrf
                    .as_ref()
                    .map(|mrf| mrf.patch_rotates(patch))
                    .unwrap_or(false);
            if !is_wall {
                continue;
            }
            let owner = face.owner;
            let wall_velocity = boundary_velocity(mesh, config, fi).unwrap_or([0.0, 0.0]);
            let rel = [u[owner] - wall_velocity[0], v[owner] - wall_velocity[1]];
            let n = [face.sf[0] / face.area, face.sf[1] / face.area];
            let rel_n = rel[0] * n[0] + rel[1] * n[1];
            let tangential = [rel[0] - rel_n * n[0], rel[1] - rel_n * n[1]];
            let speed = (tangential[0].powi(2) + tangential[1].powi(2)).sqrt();
            let centre = mesh.cell_centres()[owner];
            let d_perp = ((face.centre[0] - centre[0]) * n[0]
                + (face.centre[1] - centre[1]) * n[1])
                .abs()
                .max(1.0e-14);
            let (_u_tau, y_plus, _omega_w, mu_wall) = wall_treatment(speed, d_perp, rho, mu);
            self.wall_mu[fi] = mu_wall;
            self.wall_yplus[fi] = y_plus;
        }
    }

    /// Final diagnostics bundle for the steady result.
    pub(crate) fn result(
        &self,
        mesh: &UnstructuredMesh,
        config: &SteadyConfig,
    ) -> TurbulenceResult {
        let nu = config.viscosity / config.density;
        let mut faces = 0usize;
        let mut min = f64::INFINITY;
        let mut max = 0.0_f64;
        let mut weighted = 0.0;
        let mut area_sum = 0.0;
        for (fi, face) in mesh.faces().iter().enumerate() {
            if let Some(patch) = face.patch {
                let is_wall = mesh.patches()[patch].bc.is_wall()
                    || config
                        .mrf
                        .as_ref()
                        .map(|mrf| mrf.patch_rotates(patch))
                        .unwrap_or(false);
                if is_wall {
                    faces += 1;
                    let y_plus = self.wall_yplus[fi];
                    min = min.min(y_plus);
                    max = max.max(y_plus);
                    weighted += y_plus * face.area;
                    area_sum += face.area;
                }
            }
        }
        let nut_ratio_max = self.nut.iter().map(|nut| nut / nu).fold(0.0, f64::max);
        let total_volume: f64 = mesh.cell_volumes().iter().sum();
        let nut_ratio_mean = if total_volume > 0.0 {
            self.nut
                .iter()
                .zip(mesh.cell_volumes().iter())
                .map(|(nut, vol)| nut / nu * vol)
                .sum::<f64>()
                / total_volume
        } else {
            0.0
        };
        TurbulenceResult {
            k: self.k.clone(),
            omega: self.omega.clone(),
            nut: self.nut.clone(),
            yplus: YPlusStats {
                faces,
                min: if faces > 0 { min } else { 0.0 },
                mean: if area_sum > 0.0 {
                    weighted / area_sum
                } else {
                    0.0
                },
                max,
            },
            wall_yplus: self.wall_yplus.clone(),
            nut_ratio_max,
            nut_ratio_mean,
            k_residual: self.k_residual,
            omega_residual: self.omega_residual,
            residual_history: self.residual_history.clone(),
        }
    }
}

/// Cross-diffusion coefficient
/// `CD = max(2 rho sigma_omega2 / omega * grad(k) . grad(omega), 1e-20)`
/// (Menter's clipped definition).
pub fn cross_diffusion(rho: f64, omega: f64, grad_k: [f64; 2], grad_omega: [f64; 2]) -> f64 {
    // Menter's definition clips CD_k-omega below at 1e-20; the clip is
    // essential, not cosmetic: the unclipped term is singular as
    // omega -> 0 and its negative branch drives omega to the floor,
    // after which 1/omega amplifies the source without bound.
    (2.0 * rho * SIGMA_OMEGA2 / omega.max(OMEGA_FLOOR)
        * (grad_k[0] * grad_omega[0] + grad_k[1] * grad_omega[1]))
        .max(1.0e-20)
}

/// Assemble one scalar transport equation into `ws.mom_matrix` /
/// `ws.rhs_u` (reused scratch; the momentum system is no longer
/// needed when the scalars are solved) and return the normalised
/// residual of the *current* field before the solve.
///
/// `boundary_value[fi]` is the Dirichlet value on wall/inlet faces;
/// `wall_gamma` is the diffusion coefficient used on wall faces
/// (molecular viscosity: `mu_t -> 0` at the wall).
#[allow(clippy::too_many_arguments)]
fn assemble_scalar(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    ws: &mut Workspace,
    face_flux: &[f64],
    gamma: &[f64],
    phi: &[f64],
    grad: &[[f64; 2]],
    limiter: &[f64],
    boundary_value: &[f64],
    wall_gamma: f64,
    backflow_value: f64,
    source_diag: &[f64],
    source_rhs: &[f64],
    reference: f64,
) -> f64 {
    ws.mom_matrix.zero_values();
    for value in ws.rhs_u.iter_mut() {
        *value = 0.0;
    }
    let centres = mesh.cell_centres();
    for (fi, face) in mesh.faces().iter().enumerate() {
        let owner = face.owner;
        let f = face_flux[fi];
        match face.neighbour {
            Some(nb) => {
                let g = face.interp_g;
                let gamma_f = g * gamma[owner] + (1.0 - g) * gamma[nb];
                let diff = gamma_f * face.alpha;
                let [pos_on, pos_no] = ws.face_pos[fi];
                let diag_o = ws.mom_matrix.diag_pos(owner);
                let diag_n = ws.mom_matrix.diag_pos(nb);
                // MRF: scalar convection uses the relative flux
                // F_r = F_abs - rho (omega x r_f) . S_f on the
                // rotating side, exactly as momentum does (Phase 10
                // fix). The steady rotating-frame transport operator
                // is (u - omega x r) . grad(phi); using the absolute
                // flux adds a spurious solid-body-rotation convection
                // inside the rotor and, at blade walls, a swept-flux
                // source -F_abs,w * omega_w that can drive omega to
                // its floor in passage cells (the Phase 9
                // mu_t/mu = 103,983 spike). Continuity keeps F_abs.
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
                ws.mom_matrix.add_at(diag_o, f_owner.max(0.0) + diff);
                ws.mom_matrix.add_at(pos_on, f_owner.min(0.0) - diff);
                ws.mom_matrix.add_at(diag_n, (-f_neigh).max(0.0) + diff);
                ws.mom_matrix.add_at(pos_no, (-f_neigh).min(0.0) - diff);
                // Non-orthogonal diffusion correction (explicit).
                let grad_f = [
                    g * grad[owner][0] + (1.0 - g) * grad[nb][0],
                    g * grad[owner][1] + (1.0 - g) * grad[nb][1],
                ];
                let corr = gamma_f * (face.k[0] * grad_f[0] + face.k[1] * grad_f[1]);
                ws.rhs_u[owner] += corr;
                ws.rhs_u[nb] -= corr;
                // Deferred second-order upwind correction (limited),
                // per side so MRF relative fluxes upwind consistently
                // (mirrors the momentum assembly).
                for (cell, flux, sign) in [(owner, f_owner, -1.0), (nb, f_neigh, 1.0)] {
                    let up = if flux >= 0.0 { owner } else { nb };
                    let dx = face.centre[0] - centres[up][0];
                    let dy = face.centre[1] - centres[up][1];
                    // Boundedness: k/omega are positive scalars, so
                    // the reconstructed face value may not undershoot
                    // zero (an unbounded deferred correction at the
                    // singular leading-edge cell otherwise drives k
                    // negative every iteration and the positivity
                    // floor leaves a constant residual plateau).
                    let dphi = (limiter[up] * (grad[up][0] * dx + grad[up][1] * dy)).max(-phi[up]);
                    ws.rhs_u[cell] += sign * flux * dphi;
                }
            }
            None => {
                let patch = face.patch.unwrap_or(0);
                let diag_o = ws.mom_matrix.diag_pos(owner);
                // Convective flux: relative flux in the rotating
                // zone; exactly zero on a rotating wall (impermeable
                // solid) even though the continuity flux there is
                // the absolute swept flux (mirrors momentum).
                let mrf = config.mrf.as_ref();
                let rotating_wall = matches!(
                    mesh.patches()[patch].bc,
                    BoundaryCondition::RotatingWall { .. }
                ) || mrf.map(|m| m.patch_rotates(patch)).unwrap_or(false);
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
                match mesh.patches()[patch].bc {
                    BoundaryCondition::Wall { .. }
                    | BoundaryCondition::RotatingWall { .. }
                    | BoundaryCondition::Inlet { .. } => {
                        let phi_b = boundary_value[fi];
                        let is_wall = mesh.patches()[patch].bc.is_wall()
                            || config
                                .mrf
                                .as_ref()
                                .map(|mrf| mrf.patch_rotates(patch))
                                .unwrap_or(false);
                        let gamma_b = if is_wall { wall_gamma } else { gamma[owner] };
                        let diff = gamma_b * face.alpha;
                        ws.mom_matrix.add_at(diag_o, diff);
                        ws.rhs_u[owner] += diff * phi_b
                            + gamma_b * (face.k[0] * grad[owner][0] + face.k[1] * grad[owner][1])
                            - f_conv * phi_b;
                    }
                    BoundaryCondition::PressureOutlet { .. } => {
                        if f_conv >= 0.0 {
                            ws.mom_matrix.add_at(diag_o, f_conv);
                            let dx = face.centre[0] - centres[owner][0];
                            let dy = face.centre[1] - centres[owner][1];
                            let dphi = (limiter[owner]
                                * (grad[owner][0] * dx + grad[owner][1] * dy))
                                .max(-phi[owner]);
                            ws.rhs_u[owner] -= f_conv * dphi;
                        } else {
                            // Backflow: prescribe the inlet turbulence
                            // level (inletOutlet for scalars).
                            ws.rhs_u[owner] -= f_conv * backflow_value;
                        }
                    }
                    BoundaryCondition::Symmetry => {}
                }
            }
        }
    }
    for i in 0..mesh.n_cells() {
        let volume = mesh.cell_volumes()[i];
        let diag_pos = ws.mom_matrix.diag_pos(i);
        ws.mom_matrix.add_at(diag_pos, source_diag[i] * volume);
        ws.rhs_u[i] += source_rhs[i] * volume;
    }
    // Normalised residual of the current field. The scale uses the
    // local field magnitude (floored at the inlet reference value),
    // as in OpenFOAM's residual normalisation: scaling by the inlet
    // value alone is meaningless when the boundary layer develops
    // k three orders of magnitude above a low-intensity inlet, and
    // produces a false residual plateau at the positivity floor.
    ws.mom_matrix.matvec_par(phi, &mut ws.tmp, &ws.par);
    let mut residual = 0.0;
    let mut scale = 0.0;
    for i in 0..mesh.n_cells() {
        residual += (ws.tmp[i] - ws.rhs_u[i]).abs();
        scale += ws.mom_matrix.diag(i).abs() * phi[i].abs().max(reference);
    }
    residual / scale.max(1.0e-300)
}

/// Solve the assembled scalar system in `ws` with under-relaxation
/// and positivity flooring.
fn solve_scalar(
    ws: &mut Workspace,
    phi: &mut [f64],
    under_relaxation: f64,
    floor: f64,
) -> CoreResult<()> {
    let n = phi.len();
    for i in 0..n {
        let diag_pos = ws.mom_matrix.diag_pos(i);
        let diag = ws.mom_matrix.value_at(diag_pos);
        ws.mom_matrix.set_at(diag_pos, diag / under_relaxation);
        ws.rhs_u[i] += (1.0 - under_relaxation) / under_relaxation * diag * phi[i];
    }
    ws.jacobi_mom.factorize(&ws.mom_matrix)?;
    let max_inner = (10 * n).max(1000);
    bicgstab_par(
        &ws.mom_matrix,
        &ws.rhs_u,
        phi,
        1.0e-7,
        max_inner,
        &mut ws.bicg_ws,
        &ws.jacobi_mom,
        &ws.par,
    )?;
    for value in phi.iter_mut() {
        if !value.is_finite() {
            return Err(CoreError::Numerical(
                "k-omega SST scalar solve produced a non-finite value".to_owned(),
            ));
        }
        *value = value.max(floor);
    }
    Ok(())
}

/// BDF time term for transient SST (PIMPLE): the scalar equations
/// gain `a0 rho V / dt` on the diagonal and
/// `rho V (b1 phi^n - b2 phi^{n-1}) / dt` on the right-hand side,
/// with the same (variable-step) BDF coefficients as momentum.
pub(crate) struct TransientScalarTerm<'a> {
    /// Time step [s].
    pub dt: f64,
    /// BDF diagonal coefficient.
    pub a0: f64,
    /// BDF old-step coefficient.
    pub b1: f64,
    /// BDF older-step coefficient.
    pub b2: f64,
    /// `k` at the previous time level.
    pub k_old: &'a [f64],
    /// `k` two time levels ago.
    pub k_old2: &'a [f64],
    /// `omega` at the previous time level.
    pub omega_old: &'a [f64],
    /// `omega` two time levels ago.
    pub omega_old2: &'a [f64],
}

/// Solve the `k` and `omega` equations once (one segregated SST sweep
/// inside the SIMPLE/PIMPLE outer iteration) and update residuals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_scalars(
    mesh: &UnstructuredMesh,
    config: &SteadyConfig,
    ws: &mut Workspace,
    state: &mut SstState,
    u: &[f64],
    v: &[f64],
    face_flux: &[f64],
    transient: Option<&TransientScalarTerm<'_>>,
) -> CoreResult<()> {
    let rho = config.density;
    let mu = config.viscosity;
    let nu = mu / rho;
    let k_in = state.config.inlet_k().max(K_FLOOR);
    let omega_in = state.config.inlet_omega(rho, mu).max(OMEGA_FLOOR);

    // Boundary values: wall k = 0, omega = omega_w (automatic wall
    // treatment); inlet k/omega from intensity + viscosity ratio.
    for (fi, face) in mesh.faces().iter().enumerate() {
        let Some(patch) = face.patch else { continue };
        let owner = face.owner;
        match mesh.patches()[patch].bc {
            BoundaryCondition::Inlet { .. } => {
                state.bnd_k[fi] = k_in;
                state.bnd_omega[fi] = omega_in;
            }
            BoundaryCondition::Wall { .. } | BoundaryCondition::RotatingWall { .. } => {
                state.bnd_k[fi] = 0.0;
                let wall_velocity = boundary_velocity(mesh, config, fi).unwrap_or([0.0, 0.0]);
                let rel = [u[owner] - wall_velocity[0], v[owner] - wall_velocity[1]];
                let n = [face.sf[0] / face.area, face.sf[1] / face.area];
                let rel_n = rel[0] * n[0] + rel[1] * n[1];
                let tangential = [rel[0] - rel_n * n[0], rel[1] - rel_n * n[1]];
                let speed = (tangential[0].powi(2) + tangential[1].powi(2)).sqrt();
                let centre = mesh.cell_centres()[owner];
                let d_perp = ((face.centre[0] - centre[0]) * n[0]
                    + (face.centre[1] - centre[1]) * n[1])
                    .abs()
                    .max(1.0e-14);
                state.bnd_omega[fi] = wall_treatment(speed, d_perp, rho, mu).2;
            }
            _ => {
                // MRF rotating-wall patches declared as plain walls.
                let rotating = config
                    .mrf
                    .as_ref()
                    .map(|mrf| mrf.patch_rotates(patch))
                    .unwrap_or(false);
                if rotating {
                    state.bnd_k[fi] = 0.0;
                    let wall_velocity = boundary_velocity(mesh, config, fi).unwrap_or([0.0, 0.0]);
                    let rel = [u[owner] - wall_velocity[0], v[owner] - wall_velocity[1]];
                    let n = [face.sf[0] / face.area, face.sf[1] / face.area];
                    let rel_n = rel[0] * n[0] + rel[1] * n[1];
                    let tangential = [rel[0] - rel_n * n[0], rel[1] - rel_n * n[1]];
                    let speed = (tangential[0].powi(2) + tangential[1].powi(2)).sqrt();
                    let centre = mesh.cell_centres()[owner];
                    let d_perp = ((face.centre[0] - centre[0]) * n[0]
                        + (face.centre[1] - centre[1]) * n[1])
                        .abs()
                        .max(1.0e-14);
                    state.bnd_omega[fi] = wall_treatment(speed, d_perp, rho, mu).2;
                } else {
                    state.bnd_k[fi] = state.k[owner];
                    state.bnd_omega[fi] = state.omega[owner];
                }
            }
        }
    }

    // Scalar gradients + limiters (extended LSQ stencil, as momentum).
    ws.lsq
        .compute_par(&state.k, &state.bnd_k, &mut state.grad_k, &ws.par);
    ws.lsq.compute_par(
        &state.omega,
        &state.bnd_omega,
        &mut state.grad_omega,
        &ws.par,
    );
    compute_limiter2_par(
        mesh,
        [&state.k, &state.omega],
        [&state.bnd_k, &state.bnd_omega],
        [&state.grad_k, &state.grad_omega],
        config.limiter_k,
        [&mut state.limiter_k, &mut state.limiter_omega],
        &ws.par,
    );

    // Refresh blending with the fresh scalar gradients.
    for i in 0..mesh.n_cells() {
        let cd = cross_diffusion(rho, state.omega[i], state.grad_k[i], state.grad_omega[i]);
        state.f1[i] = blending_f1(
            state.k[i],
            state.omega[i],
            state.wall_distance[i],
            nu,
            rho,
            cd,
        );
    }

    let under_relaxation = state.config.under_relaxation;

    // --- k equation: P_k - beta* rho k omega ---
    for i in 0..mesh.n_cells() {
        let mu_t = rho * state.nut[i];
        let sigma_k = blend(state.f1[i], SIGMA_K1, SIGMA_K2);
        state.gamma[i] = mu + sigma_k * mu_t;
        state.source_diag[i] = BETA_STAR * rho * state.omega[i];
        state.source_rhs[i] = production(mu_t, state.strain[i], rho, state.k[i], state.omega[i]);
        if let Some(term) = transient {
            state.source_diag[i] += term.a0 * rho / term.dt;
            state.source_rhs[i] +=
                rho / term.dt * (term.b1 * term.k_old[i] - term.b2 * term.k_old2[i]);
        }
    }
    let k_residual = assemble_scalar(
        mesh,
        config,
        ws,
        face_flux,
        &state.gamma,
        &state.k,
        &state.grad_k,
        &state.limiter_k,
        &state.bnd_k,
        mu,
        k_in,
        &state.source_diag,
        &state.source_rhs,
        k_in,
    );
    solve_scalar(ws, &mut state.k, under_relaxation, K_FLOOR)?;

    // --- omega equation: alpha P_k / (rho nu_t) - beta rho omega^2
    //     + (1 - F1) CD (SST-2003 form) ---
    // The 1994 writing alpha (omega/k) P_k is identical only while
    // nu_t = k/omega. Once the Bradshaw limiter is active
    // (nu_t = a1 k/(S F2) < k/omega) the two forms differ by the
    // factor S F2/(a1 omega), and the (omega/k) form makes omega
    // production proportional to omega itself: omega = 0 becomes a
    // degenerate fixed point, omega collapses in strongly strained
    // cells, and nu_t = k/omega then spikes wherever the strain and
    // F2 are also small (Phase 9 impeller mu_t/mu = 103,983). The
    // SST-2003 form alpha P_k/(rho nu_t) (Menter, Kuntz & Langtry
    // 2003; OpenFOAM's GbyNu) keeps production finite as omega -> 0
    // in strained flow, which is the physical restoring mechanism.
    // In the flat-plate log layer the limiter is inactive
    // (a1 omega/S ~ 1.01), so this change does not move the log law.
    for i in 0..mesh.n_cells() {
        let mu_t = rho * state.nut[i];
        let sigma_omega = blend(state.f1[i], SIGMA_OMEGA1, SIGMA_OMEGA2);
        let alpha = blend(state.f1[i], ALPHA1, ALPHA2);
        let beta = blend(state.f1[i], BETA1, BETA2);
        state.gamma[i] = mu + sigma_omega * mu_t;
        let p_k = production(mu_t, state.strain[i], rho, state.k[i], state.omega[i]);
        let cd = cross_diffusion(rho, state.omega[i], state.grad_k[i], state.grad_omega[i]);
        // Implicit linearisation of the cross-diffusion source
        // (1-F1) CD with CD = A / omega: A/omega ~ 2A/omega_old
        // - A omega / omega_old^2 (Patankar), so the diagonal gains
        // (1-F1) CD / omega_old and the right-hand side
        // 2 (1-F1) CD. Treating this stiff 1/omega source explicitly
        // is unconditionally unstable in the segregated iteration
        // wherever grad(k) . grad(omega) is large (near-wall layer
        // during start-up); the linearisation is exact at
        // omega = omega_old, so the converged solution is unchanged.
        let cd_source = (1.0 - state.f1[i]) * cd;
        state.source_diag[i] =
            beta * rho * state.omega[i] + cd_source / state.omega[i].max(OMEGA_FLOOR);
        state.source_rhs[i] = alpha * p_k / (rho * state.nut[i].max(1.0e-30)) + 2.0 * cd_source;
        if let Some(term) = transient {
            state.source_diag[i] += term.a0 * rho / term.dt;
            state.source_rhs[i] +=
                rho / term.dt * (term.b1 * term.omega_old[i] - term.b2 * term.omega_old2[i]);
        }
    }
    let omega_residual = assemble_scalar(
        mesh,
        config,
        ws,
        face_flux,
        &state.gamma,
        &state.omega,
        &state.grad_omega,
        &state.limiter_omega,
        &state.bnd_omega,
        mu,
        omega_in,
        &state.source_diag,
        &state.source_rhs,
        omega_in,
    );
    solve_scalar(ws, &mut state.omega, under_relaxation, OMEGA_FLOOR)?;
    state.k_residual = k_residual;
    state.omega_residual = omega_residual;
    state.residual_history.push([k_residual, omega_residual]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Patch;

    #[test]
    fn spalding_law_recovers_viscous_and_log_limits() {
        // Viscous sublayer u+ = y+.
        assert!((spalding_u_plus(1.0) - 1.0).abs() < 0.01);
        assert!((spalding_u_plus(3.0) - 3.0).abs() < 0.05);
        // Log layer u+ = (1/kappa) ln y+ + 5.
        for y_plus in [50.0_f64, 100.0, 300.0] {
            let expected = (1.0 / KAPPA) * y_plus.ln() + LOG_LAW_B;
            let got = spalding_u_plus(y_plus);
            assert!(
                (got - expected).abs() < 0.4,
                "y+ {y_plus}: u+ {got} vs log law {expected}"
            );
        }
        // Round trip.
        for u_plus in [0.5, 5.0, 12.0, 20.0] {
            let back = spalding_u_plus(spalding_y_plus(u_plus));
            assert!((back - u_plus).abs() < 1.0e-9, "{u_plus} -> {back}");
        }
    }

    #[test]
    fn wall_treatment_viscous_limit_and_log_layer() {
        // y+ << 5: mu_wall = mu (exact viscous shear), omega_w = 6nu/(beta1 y^2).
        let (rho, mu) = (1.0, 1.0e-5);
        let y = 1.0e-5;
        let speed = 0.5;
        let (u_tau, y_plus, omega_w, mu_wall) = wall_treatment(speed, y, rho, mu);
        assert!(y_plus < 5.0, "y+ {y_plus}");
        assert!((mu_wall / mu - 1.0).abs() < 0.05, "mu_wall {mu_wall}");
        let omega_viscous = 6.0 * (mu / rho) / (BETA1 * y * y);
        assert!(omega_w >= omega_viscous);
        assert!(u_tau > 0.0);
        // Log layer: tau_w from the treatment must satisfy the log law
        // U = u_tau ((1/kappa) ln y+ + 5) approximately at y+ ~ 100.
        let y = 0.005;
        let speed = 5.0;
        let (u_tau, y_plus, _, mu_wall) = wall_treatment(speed, y, rho, mu);
        assert!(y_plus > 30.0 && y_plus < 300.0, "y+ {y_plus}");
        let u_plus = speed / u_tau;
        let log_law = (1.0 / KAPPA) * y_plus.ln() + LOG_LAW_B;
        assert!((u_plus - log_law).abs() < 0.2, "u+ {u_plus} vs {log_law}");
        // mu_wall reproduces tau_w = rho u_tau^2 through the FD form.
        let tau = mu_wall * speed / y;
        assert!((tau - rho * u_tau * u_tau).abs() < 1.0e-12);
    }

    #[test]
    fn blending_functions_have_correct_limits() {
        // Near wall (small d): F1 -> 1, F2 -> 1.
        let f1 = blending_f1(0.01, 100.0, 1.0e-4, 1.0e-5, 1.0, 0.0);
        assert!(f1 > 0.99, "F1 near wall {f1}");
        let f2 = blending_f2(0.01, 100.0, 1.0e-4, 1.0e-5);
        assert!(f2 > 0.99, "F2 near wall {f2}");
        // Far field with weak turbulence: F1 -> 0.
        let f1_far = blending_f1(1.0e-6, 1.0, 1.0, 1.0e-5, 1.0, 1.0e-3);
        assert!(f1_far < 0.01, "F1 far field {f1_far}");
        // Blend endpoints.
        assert_eq!(blend(1.0, SIGMA_K1, SIGMA_K2), SIGMA_K1);
        assert_eq!(blend(0.0, SIGMA_K1, SIGMA_K2), SIGMA_K2);
    }

    #[test]
    fn bradshaw_and_production_limiters_cap_growth() {
        // Without strain: nut = k/omega.
        let nut = eddy_viscosity(0.02, 10.0, 0.0, 1.0);
        assert!((nut - 0.002).abs() < 1.0e-15);
        // Strong strain + F2=1: nut = a1 k / (S) (Bradshaw).
        let nut_limited = eddy_viscosity(0.02, 10.0, 100.0, 1.0);
        assert!((nut_limited - A1 * 0.02 / 100.0).abs() < 1.0e-15);
        // Production cap 10 beta* rho k omega.
        let p = production(1.0, 1.0e4, 1.0, 0.02, 10.0);
        assert!((p - 10.0 * BETA_STAR * 0.02 * 10.0).abs() < 1.0e-12);
        let p_small = production(0.001, 2.0, 1.0, 0.02, 10.0);
        assert!((p_small - 0.004).abs() < 1.0e-15);
    }

    #[test]
    fn wall_distance_is_exact_for_box() -> CoreResult<()> {
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let mesh = UnstructuredMesh::quad_grid(
            4,
            4,
            [
                Patch::new("west", wall),
                Patch::new("east", wall),
                Patch::new("south", wall),
                Patch::new("north", wall),
            ],
            |x, y| [x, y],
        )?;
        let config = SteadyConfig::default();
        let par = ParallelContext::serial();
        let distance = wall_distance(&mesh, &config, &par)?;
        // Corner cell centre (0.125, 0.125): distance 0.125.
        assert!((distance[0] - 0.125).abs() < 1.0e-12, "{}", distance[0]);
        // Interior cell (0.375, 0.375): distance 0.375.
        let idx = 5;
        assert!((distance[idx] - 0.375).abs() < 1.0e-12, "{}", distance[idx]);
        Ok(())
    }

    #[test]
    fn wall_distance_bvh_matches_brute_force_exactly() {
        // Deterministic pseudo-random segment soup (LCG), including
        // degenerate (zero-length) and duplicate segments.
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1_u64 << 31) as f64
        };
        let mut segments: Vec<[[f64; 2]; 2]> = (0..3000)
            .map(|_| {
                [
                    [rand() * 4.0 - 1.0, rand() * 3.0 - 1.0],
                    [rand() * 4.0 - 1.0, rand() * 3.0 - 1.0],
                ]
            })
            .collect();
        segments.push([[0.5, 0.5], [0.5, 0.5]]); // degenerate point segment
        segments.push([[0.0, 0.0], [1.0, 0.0]]);
        segments.push([[0.0, 0.0], [1.0, 0.0]]); // duplicate
        let index = WallDistanceIndex::new(segments.clone());
        assert_eq!(index.n_segments(), segments.len());
        assert!(index.n_nodes() > 1);
        let mut points: Vec<[f64; 2]> = (0..2000)
            .map(|_| [rand() * 5.0 - 1.5, rand() * 4.0 - 1.5])
            .collect();
        points.push([0.5, 0.0]); // on a segment: distance exactly 0
        points.push([0.5, 0.5]); // on the degenerate segment
        points.push([1.0e6, -1.0e6]); // far field
        for point in points {
            let brute = segments
                .iter()
                .map(|segment| point_segment_distance(point, segment[0], segment[1]))
                .fold(f64::INFINITY, f64::min);
            let fast = index.nearest_distance(point);
            assert!(
                (fast - brute).abs() < 1.0e-12,
                "point {point:?}: bvh {fast} vs brute {brute}"
            );
            assert_eq!(fast, brute, "bitwise identical minimum");
        }
        // Empty index is defined (infinity), single segment exact.
        assert_eq!(
            WallDistanceIndex::new(Vec::new()).nearest_distance([0.0, 0.0]),
            f64::INFINITY
        );
        let single = WallDistanceIndex::new(vec![[[0.0, 0.0], [2.0, 0.0]]]);
        assert_eq!(single.nearest_distance([1.0, 3.0]), 3.0);
        assert_eq!(single.nearest_distance([3.0, 4.0]), (17.0_f64).sqrt());
    }

    #[test]
    fn wall_distance_index_agrees_on_mesh() -> CoreResult<()> {
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        // Stretched quad mesh (boundary-layer-like) + tri mesh.
        for mesh in [
            UnstructuredMesh::quad_grid(
                60,
                40,
                [
                    Patch::new("west", wall),
                    Patch::new("east", wall),
                    Patch::new("south", wall),
                    Patch::new("north", wall),
                ],
                |x, y| [2.0 * x, 0.25 * y * y],
            )?,
            UnstructuredMesh::tri_grid(
                30,
                30,
                [
                    Patch::new("west", wall),
                    Patch::new("east", wall),
                    Patch::new("south", wall),
                    Patch::new("north", wall),
                ],
                |x, y| [x + 0.2 * y, y],
            )?,
        ] {
            let config = SteadyConfig::default();
            let par = ParallelContext::serial();
            let fast = wall_distance(&mesh, &config, &par)?;
            let brute = wall_distance_brute_force(&mesh, &config, &par)?;
            assert_eq!(fast.len(), brute.len());
            for (a, b) in fast.iter().zip(brute.iter()) {
                assert!((a - b).abs() < 1.0e-12, "bvh {a} vs brute {b}");
            }
        }
        Ok(())
    }

    #[test]
    fn inlet_turbulence_from_intensity_and_ratio() {
        let sst = SstConfig {
            intensity: 0.05,
            viscosity_ratio: 10.0,
            inlet_velocity_scale: 2.0,
            under_relaxation: 0.8,
        };
        // k = 1.5 (0.05*2)^2 = 0.015; omega = rho k/(10 mu).
        assert!((sst.inlet_k() - 0.015).abs() < 1.0e-15);
        assert!((sst.inlet_omega(1.0, 1.0e-5) - 150.0).abs() < 1.0e-9);
        // nut_in = k/omega = ratio * nu.
        assert!((sst.inlet_k() / sst.inlet_omega(1.0, 1.0e-5) - 10.0 * 1.0e-5).abs() < 1.0e-15);
    }

    #[test]
    fn strain_magnitude_pure_shear() {
        // du/dy = 3 only: S = |du/dy| = 3.
        assert!((strain_magnitude([0.0, 3.0], [0.0, 0.0]) - 3.0).abs() < 1.0e-15);
        assert_eq!(strain_magnitude([0.0, 0.0], [0.0, 0.0]), 0.0);
    }

    #[test]
    fn sst_channel_develops_eddy_viscosity() -> CoreResult<()> {
        use crate::simple::{solve_steady, SteadyConfig};
        use crate::solve_control::SolveControl;
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let mesh = UnstructuredMesh::quad_grid(
            48,
            24,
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
                Patch::new("bottom", wall),
                Patch::new("top", wall),
            ],
            |x, y| [4.0 * x, y],
        )?;
        let config = SteadyConfig {
            viscosity: 1.0e-4,
            max_iterations: 3000,
            residual_tolerance: 1.0e-5,
            initial_velocity: [1.0, 0.0],
            turbulence: Some(SstConfig {
                intensity: 0.05,
                viscosity_ratio: 10.0,
                inlet_velocity_scale: 1.0,
                under_relaxation: 0.8,
            }),
            ..SteadyConfig::default()
        };
        let result = solve_steady(&mesh, &config, &SolveControl::new())?;
        let turbulence = result
            .turbulence
            .as_ref()
            .ok_or_else(|| CoreError::Numerical("SST result missing".to_owned()))?;
        assert!(result.converged, "residuals {:?}", result.final_residuals());
        assert!(turbulence
            .k
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(turbulence
            .omega
            .iter()
            .all(|value| value.is_finite() && *value > 0.0));
        // Developed turbulence: eddy viscosity well above molecular.
        assert!(
            turbulence.nut_ratio_max > 20.0,
            "nut ratio max {}",
            turbulence.nut_ratio_max
        );
        assert!(turbulence.yplus.faces > 0 && turbulence.yplus.max > 0.0);
        Ok(())
    }
}
