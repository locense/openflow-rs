//! Least-squares gradient reconstruction and Venkatakrishnan limiter.
//!
//! The LSQ stencil is the **extended** neighbour template: face neighbours
//! plus neighbours-of-neighbours, plus boundary face centres. On Tri3 meshes
//! using only the three face neighbours makes the gradient error fail to
//! converge; the extended template is therefore mandatory (validated
//! project experience).
//!
//! Stencil coefficients are precomputed once from the geometry:
//! `grad(phi)_P = sum_s c_s (phi_s - phi_P)` with `c_s = w_s A^{-1} d_s`,
//! `A = sum_s w_s d_s d_s^T`, `w_s = 1/|d_s|^2`. Evaluating a gradient is
//! then a fixed-size loop with no allocation.

use rayon::prelude::*;

use crate::error::{CoreError, CoreResult};
use crate::mesh::{BoundaryCondition, UnstructuredMesh};
use crate::parallel::ParallelContext;

/// Source of a stencil value: another cell, or a boundary face whose value
/// is supplied by the caller (Dirichlet value or extrapolated owner value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilSource {
    /// Cell index.
    Cell(usize),
    /// Boundary face index.
    BoundaryFace(usize),
}

/// Precomputed extended-stencil LSQ gradient operator.
#[derive(Debug, Clone)]
pub struct LsqGradient {
    /// Flattened stencil storage (Phase 7 cache optimisation):
    /// cell `p` owns entries `offsets[p]..offsets[p + 1]`;
    /// `sources[k] >= 0` is a cell index, `< 0` encodes boundary
    /// face `-sources[k] - 1`. `grad = sum coeff * (phi_s - phi_P)`.
    offsets: Vec<usize>,
    sources: Vec<i64>,
    coeffs: Vec<[f64; 2]>,
    /// Stencil size statistics for diagnostics.
    min_stencil: usize,
    max_stencil: usize,
}

impl LsqGradient {
    /// Build the extended-stencil operator for `mesh`.
    pub fn new(mesh: &UnstructuredMesh) -> CoreResult<Self> {
        let n = mesh.n_cells();
        let centres = mesh.cell_centres();
        let mut stencils = Vec::with_capacity(n);
        let mut min_stencil = usize::MAX;
        let mut max_stencil = 0usize;
        for p in 0..n {
            // Extended template: face neighbours + their face neighbours.
            let mut cells: Vec<usize> = Vec::new();
            for &nb in mesh.cell_neighbours(p) {
                if !cells.contains(&nb) {
                    cells.push(nb);
                }
                for &nn in mesh.cell_neighbours(nb) {
                    if nn != p && !cells.contains(&nn) {
                        cells.push(nn);
                    }
                }
            }
            let mut sources: Vec<(StencilSource, [f64; 2])> = cells
                .iter()
                .map(|&c| {
                    (
                        StencilSource::Cell(c),
                        [centres[c][0] - centres[p][0], centres[c][1] - centres[p][1]],
                    )
                })
                .collect();
            for &fi in mesh.cell_faces(p) {
                let face = &mesh.faces()[fi];
                if face.neighbour.is_none() {
                    sources.push((
                        StencilSource::BoundaryFace(fi),
                        [
                            face.centre[0] - centres[p][0],
                            face.centre[1] - centres[p][1],
                        ],
                    ));
                }
            }
            // Normal matrix A = sum w d d^T, w = 1/|d|^2.
            let (mut a00, mut a01, mut a11) = (0.0, 0.0, 0.0);
            for (_, d) in &sources {
                let w = 1.0 / (d[0] * d[0] + d[1] * d[1]);
                a00 += w * d[0] * d[0];
                a01 += w * d[0] * d[1];
                a11 += w * d[1] * d[1];
            }
            let det = a00 * a11 - a01 * a01;
            if det <= 0.0 || !det.is_finite() {
                return Err(CoreError::Numerical(format!(
                    "LSQ gradient: singular normal matrix at cell {p}"
                )));
            }
            let inv = [[a11 / det, -a01 / det], [-a01 / det, a00 / det]];
            let stencil: Vec<(StencilSource, [f64; 2])> = sources
                .iter()
                .map(|&(src, d)| {
                    let w = 1.0 / (d[0] * d[0] + d[1] * d[1]);
                    let coeff = [
                        w * (inv[0][0] * d[0] + inv[0][1] * d[1]),
                        w * (inv[1][0] * d[0] + inv[1][1] * d[1]),
                    ];
                    (src, coeff)
                })
                .collect();
            min_stencil = min_stencil.min(stencil.len());
            max_stencil = max_stencil.max(stencil.len());
            stencils.push(stencil);
        }
        let mut offsets = Vec::with_capacity(n + 1);
        let mut sources = Vec::new();
        let mut coeffs = Vec::new();
        offsets.push(0);
        for stencil in &stencils {
            for &(src, coeff) in stencil {
                sources.push(match src {
                    StencilSource::Cell(c) => c as i64,
                    StencilSource::BoundaryFace(f) => -(f as i64) - 1,
                });
                coeffs.push(coeff);
            }
            offsets.push(sources.len());
        }
        Ok(Self {
            offsets,
            sources,
            coeffs,
            min_stencil,
            max_stencil,
        })
    }

    /// `(min, max)` stencil sizes over all cells.
    pub fn stencil_size_range(&self) -> (usize, usize) {
        (self.min_stencil, self.max_stencil)
    }

    /// Evaluate gradients of a cell field.
    ///
    /// `boundary_values[face]` supplies the value at boundary face centres
    /// (only boundary entries are read). `out` is overwritten, no allocation.
    pub fn compute(&self, phi: &[f64], boundary_values: &[f64], out: &mut [[f64; 2]]) {
        self.compute_par(phi, boundary_values, out, &ParallelContext::serial());
    }

    /// [`LsqGradient::compute`], cell-parallel when `par` engages
    /// (Phase 7). Each cell's stencil sum keeps the serial order, so
    /// results are bitwise identical to the serial path.
    pub fn compute_par(
        &self,
        phi: &[f64],
        boundary_values: &[f64],
        out: &mut [[f64; 2]],
        par: &ParallelContext,
    ) {
        let eval = |p: usize| -> [f64; 2] {
            let mut g = [0.0, 0.0];
            for k in self.offsets[p]..self.offsets[p + 1] {
                let src = self.sources[k];
                let value = if src >= 0 {
                    phi[src as usize]
                } else {
                    boundary_values[(-src - 1) as usize]
                };
                let diff = value - phi[p];
                g[0] += self.coeffs[k][0] * diff;
                g[1] += self.coeffs[k][1] * diff;
            }
            g
        };
        if par.enabled_for(out.len()) {
            out.par_iter_mut()
                .enumerate()
                .with_min_len(4096)
                .for_each(|(p, out_p)| *out_p = eval(p));
        } else {
            for (p, out_p) in out.iter_mut().enumerate() {
                *out_p = eval(p);
            }
        }
    }
}

impl LsqGradient {
    /// Fused gradients of three fields sharing the stencil (Phase 7):
    /// the flattened stencil is read once for `u`, `v` and `p`
    /// instead of three times. Bitwise identical to three
    /// [`LsqGradient::compute_par`] calls.
    #[allow(clippy::too_many_arguments)]
    pub fn compute3_par(
        &self,
        phi: [&[f64]; 3],
        boundary_values: [&[f64]; 3],
        out: [&mut [[f64; 2]]; 3],
        par: &ParallelContext,
    ) {
        let eval = |p: usize| -> [[f64; 2]; 3] {
            let mut g = [[0.0, 0.0]; 3];
            for k in self.offsets[p]..self.offsets[p + 1] {
                let src = self.sources[k];
                for field in 0..3 {
                    let value = if src >= 0 {
                        phi[field][src as usize]
                    } else {
                        boundary_values[field][(-src - 1) as usize]
                    };
                    let diff = value - phi[field][p];
                    g[field][0] += self.coeffs[k][0] * diff;
                    g[field][1] += self.coeffs[k][1] * diff;
                }
            }
            g
        };
        let [out0, out1, out2] = out;
        if par.enabled_for(out0.len()) {
            out0.par_chunks_mut(4096)
                .zip(out1.par_chunks_mut(4096))
                .zip(out2.par_chunks_mut(4096))
                .enumerate()
                .for_each(|(chunk, ((rows0, rows1), rows2))| {
                    let start = chunk * 4096;
                    for offset in 0..rows0.len() {
                        let g = eval(start + offset);
                        rows0[offset] = g[0];
                        rows1[offset] = g[1];
                        rows2[offset] = g[2];
                    }
                });
        } else {
            for p in 0..out0.len() {
                let g = eval(p);
                out0[p] = g[0];
                out1[p] = g[1];
                out2[p] = g[2];
            }
        }
    }
}

/// Fused Venkatakrishnan limiters for two fields (Phase 7): neighbour
/// and face lists are traversed once for both velocity components.
/// Bitwise identical to two [`compute_limiter_par`] calls.
#[allow(clippy::too_many_arguments)]
pub fn compute_limiter2_par(
    mesh: &UnstructuredMesh,
    phi: [&[f64]; 2],
    boundary_values: [&[f64]; 2],
    grad: [&[[f64; 2]]; 2],
    limiter_k: f64,
    out: [&mut [f64]; 2],
    par: &ParallelContext,
) {
    let centres = mesh.cell_centres();
    let volumes = mesh.cell_volumes();
    let eval = |p: usize| -> [f64; 2] {
        let mut lo = [phi[0][p], phi[1][p]];
        let mut hi = lo;
        for &nb in mesh.cell_neighbours(p) {
            for field in 0..2 {
                lo[field] = lo[field].min(phi[field][nb]);
                hi[field] = hi[field].max(phi[field][nb]);
            }
        }
        for &fi in mesh.cell_faces(p) {
            let face = &mesh.faces()[fi];
            if face.neighbour.is_none() {
                for field in 0..2 {
                    lo[field] = lo[field].min(boundary_values[field][fi]);
                    hi[field] = hi[field].max(boundary_values[field][fi]);
                }
            }
        }
        let h = volumes[p].sqrt();
        let eps2 = (limiter_k * h).powi(3);
        let mut factor = [1.0_f64; 2];
        for &fi in mesh.cell_faces(p) {
            let face = &mesh.faces()[fi];
            for field in 0..2 {
                let delta = grad[field][p][0] * (face.centre[0] - centres[p][0])
                    + grad[field][p][1] * (face.centre[1] - centres[p][1]);
                let bound = if delta > 0.0 {
                    hi[field] - phi[field][p]
                } else {
                    lo[field] - phi[field][p]
                };
                factor[field] = factor[field].min(venkatakrishnan_factor(delta, bound, eps2));
            }
        }
        factor
    };
    let [out0, out1] = out;
    if par.enabled_for(out0.len()) {
        out0.par_chunks_mut(4096)
            .zip(out1.par_chunks_mut(4096))
            .enumerate()
            .for_each(|(chunk, (rows0, rows1))| {
                let start = chunk * 4096;
                for offset in 0..rows0.len() {
                    let factor = eval(start + offset);
                    rows0[offset] = factor[0];
                    rows1[offset] = factor[1];
                }
            });
    } else {
        for p in 0..out0.len() {
            let factor = eval(p);
            out0[p] = factor[0];
            out1[p] = factor[1];
        }
    }
}

/// Venkatakrishnan limiter factor for one reconstruction.
///
/// `delta` is the unlimited increment `grad . (x_f - x_P)`; `delta_bound` is
/// the allowable increment towards the stencil maximum (if `delta > 0`) or
/// minimum (if `delta < 0`, both negative). `eps2` is the Venkatakrishnan
/// smoothing term `(K h)^3` that prevents limiter chattering at smooth
/// extrema and the resulting steady-state limit cycles.
///
/// The factor tends to 1 for `|delta| << |delta_bound|` and to
/// `delta_bound / delta` (exact clipping) for `|delta| >> |delta_bound|`.
pub fn venkatakrishnan_factor(delta: f64, delta_bound: f64, eps2: f64) -> f64 {
    if delta == 0.0 {
        return 1.0;
    }
    // If the bound has the wrong sign the cell is already at an extremum in
    // the direction of reconstruction: clip fully (smoothed by eps2).
    let bound = if delta > 0.0 {
        delta_bound.max(0.0)
    } else {
        delta_bound.min(0.0)
    };
    let num = (bound * bound + eps2) + 2.0 * delta * bound;
    let den = bound * bound + 2.0 * delta * delta + bound * delta + eps2;
    if den == 0.0 {
        return 0.0;
    }
    (num / den).clamp(0.0, 1.0)
}

/// Compute per-cell Venkatakrishnan limiter factors for one scalar field.
///
/// Neighbour min/max include boundary face values. `h` per cell is
/// `sqrt(volume)`; `eps2 = (limiter_k * h)^3` (velocity-scale units, as in
/// the validated formulation: steady `limiter_k = 5.0`, transient `1.0`).
/// No allocation: `out` is overwritten.
pub fn compute_limiter(
    mesh: &UnstructuredMesh,
    phi: &[f64],
    boundary_values: &[f64],
    grad: &[[f64; 2]],
    limiter_k: f64,
    out: &mut [f64],
) {
    compute_limiter_par(
        mesh,
        phi,
        boundary_values,
        grad,
        limiter_k,
        out,
        &ParallelContext::serial(),
    );
}

/// [`compute_limiter`], cell-parallel when `par` engages (Phase 7;
/// bitwise identical to the serial path).
#[allow(clippy::too_many_arguments)]
pub fn compute_limiter_par(
    mesh: &UnstructuredMesh,
    phi: &[f64],
    boundary_values: &[f64],
    grad: &[[f64; 2]],
    limiter_k: f64,
    out: &mut [f64],
    par: &ParallelContext,
) {
    let centres = mesh.cell_centres();
    let volumes = mesh.cell_volumes();
    let eval = |p: usize| -> f64 {
        let mut lo = phi[p];
        let mut hi = phi[p];
        for &nb in mesh.cell_neighbours(p) {
            lo = lo.min(phi[nb]);
            hi = hi.max(phi[nb]);
        }
        for &fi in mesh.cell_faces(p) {
            let face = &mesh.faces()[fi];
            if face.neighbour.is_none() {
                lo = lo.min(boundary_values[fi]);
                hi = hi.max(boundary_values[fi]);
            }
        }
        let h = volumes[p].sqrt();
        let eps2 = (limiter_k * h).powi(3);
        let mut factor = 1.0_f64;
        for &fi in mesh.cell_faces(p) {
            let face = &mesh.faces()[fi];
            let delta = grad[p][0] * (face.centre[0] - centres[p][0])
                + grad[p][1] * (face.centre[1] - centres[p][1]);
            let bound = if delta > 0.0 {
                hi - phi[p]
            } else {
                lo - phi[p]
            };
            factor = factor.min(venkatakrishnan_factor(delta, bound, eps2));
        }
        factor
    };
    if par.enabled_for(out.len()) {
        out.par_iter_mut()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(p, out_p)| *out_p = eval(p));
    } else {
        for (p, out_p) in out.iter_mut().enumerate() {
            *out_p = eval(p);
        }
    }
}

/// Fill boundary-face values for a velocity component: Dirichlet value on
/// walls/inlets, extrapolated owner value on outlets/symmetry.
pub fn velocity_boundary_values(
    mesh: &UnstructuredMesh,
    component: usize,
    cell_values: &[f64],
    out: &mut [f64],
) {
    for (fi, face) in mesh.faces().iter().enumerate() {
        if let Some(patch) = face.patch {
            out[fi] = match mesh.patches()[patch].bc {
                BoundaryCondition::Wall { velocity } | BoundaryCondition::Inlet { velocity } => {
                    velocity[component]
                }
                BoundaryCondition::RotatingWall { centre, omega } => {
                    let point = face.centre;
                    [
                        -omega * (point[1] - centre[1]),
                        omega * (point[0] - centre[0]),
                    ][component]
                }
                BoundaryCondition::PressureOutlet { .. } | BoundaryCondition::Symmetry => {
                    cell_values[face.owner]
                }
            };
        }
    }
}

/// Fill boundary-face values for pressure: fixed value on pressure outlets,
/// extrapolated owner value elsewhere (zero normal gradient).
pub fn pressure_boundary_values(mesh: &UnstructuredMesh, cell_values: &[f64], out: &mut [f64]) {
    for (fi, face) in mesh.faces().iter().enumerate() {
        if let Some(patch) = face.patch {
            out[fi] = match mesh.patches()[patch].bc {
                BoundaryCondition::PressureOutlet { pressure } => pressure,
                _ => cell_values[face.owner],
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Patch;

    fn patches() -> [Patch; 4] {
        [
            Patch::new(
                "west",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "east",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "south",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "north",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
        ]
    }

    fn gradient_error(mesh: &UnstructuredMesh) -> CoreResult<f64> {
        // phi = x^2 + 2 y^2 + x y ; grad = (2x + y, 4y + x)
        let lsq = LsqGradient::new(mesh)?;
        let phi: Vec<f64> = mesh
            .cell_centres()
            .iter()
            .map(|c| c[0] * c[0] + 2.0 * c[1] * c[1] + c[0] * c[1])
            .collect();
        let mut bnd = vec![0.0; mesh.n_faces()];
        for (fi, face) in mesh.faces().iter().enumerate() {
            if face.neighbour.is_none() {
                let c = face.centre;
                bnd[fi] = c[0] * c[0] + 2.0 * c[1] * c[1] + c[0] * c[1];
            }
        }
        let mut grad = vec![[0.0, 0.0]; mesh.n_cells()];
        lsq.compute(&phi, &bnd, &mut grad);
        let mut err = 0.0;
        for (p, c) in mesh.cell_centres().iter().enumerate() {
            let exact = [2.0 * c[0] + c[1], 4.0 * c[1] + c[0]];
            err += (grad[p][0] - exact[0]).powi(2) + (grad[p][1] - exact[1]).powi(2);
        }
        Ok((err / mesh.n_cells() as f64).sqrt())
    }

    #[test]
    fn lsq_exact_for_linear_field_on_triangles() -> CoreResult<()> {
        let mesh = UnstructuredMesh::tri_grid(6, 6, patches(), |x, y| [x, y])?;
        let lsq = LsqGradient::new(&mesh)?;
        let (min_s, _) = lsq.stencil_size_range();
        assert!(min_s > 3, "extended stencil expected, min {min_s}");
        let phi: Vec<f64> = mesh
            .cell_centres()
            .iter()
            .map(|c| 3.0 * c[0] - 2.0 * c[1] + 1.0)
            .collect();
        let mut bnd = vec![0.0; mesh.n_faces()];
        for (fi, face) in mesh.faces().iter().enumerate() {
            if face.neighbour.is_none() {
                bnd[fi] = 3.0 * face.centre[0] - 2.0 * face.centre[1] + 1.0;
            }
        }
        let mut grad = vec![[0.0, 0.0]; mesh.n_cells()];
        lsq.compute(&phi, &bnd, &mut grad);
        for g in &grad {
            assert!((g[0] - 3.0).abs() < 1.0e-10, "gx {}", g[0]);
            assert!((g[1] + 2.0).abs() < 1.0e-10, "gy {}", g[1]);
        }
        Ok(())
    }

    #[test]
    fn lsq_gradient_error_converges_on_triangles() -> CoreResult<()> {
        // The validated pitfall: 3-neighbour LSQ on Tri3 does not converge.
        // The extended template must show clear error reduction.
        let coarse = UnstructuredMesh::tri_grid(8, 8, patches(), |x, y| [x, y])?;
        let fine = UnstructuredMesh::tri_grid(16, 16, patches(), |x, y| [x, y])?;
        let e_coarse = gradient_error(&coarse)?;
        let e_fine = gradient_error(&fine)?;
        assert!(
            e_fine < 0.6 * e_coarse,
            "coarse {e_coarse:e} fine {e_fine:e}"
        );
        Ok(())
    }

    #[test]
    fn venkatakrishnan_limits() {
        // Small increment relative to bound: almost unlimited.
        let f = venkatakrishnan_factor(0.01, 1.0, 1.0e-6);
        assert!(f > 0.99, "{f}");
        // Large increment: clips towards the bound.
        let f = venkatakrishnan_factor(10.0, 1.0, 1.0e-12);
        assert!((f - 0.1).abs() < 0.01, "{f}");
        // Negative direction symmetric.
        let f = venkatakrishnan_factor(-10.0, -1.0, 1.0e-12);
        assert!((f - 0.1).abs() < 0.01, "{f}");
        // At an extremum (bound = 0) with smoothing, factor is small but
        // non-zero: this is what suppresses steady limit cycles.
        let f = venkatakrishnan_factor(0.1, 0.0, 1.0e-4);
        assert!(f > 0.0 && f < 0.1, "{f}");
    }
}
