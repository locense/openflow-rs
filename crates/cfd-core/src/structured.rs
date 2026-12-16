//! Structured lid-driven cavity solver — internal regression reference only.
//!
//! Deliberately kept lean: uniform collocated grid, SIMPLE pressure
//! coupling with Rhie-Chow interpolation, and Van Leer TVD deferred
//! correction for convection (the default convection scheme of this path).
//! All engineering features live on the unstructured path
//! ([`crate::simple`]); this solver exists so the two discretisations can
//! be cross-checked on the Ghia cavity benchmark.

use crate::error::{CoreError, CoreResult};
use crate::linalg::{
    bicgstab, pcg, AmgPreconditioner, BicgstabWorkspace, CsrMatrix, Ic0Preconditioner,
    JacobiPreconditioner, PcgWorkspace, PreconditionerKind,
};
use crate::parallel::ParallelContext;
use crate::simple::{Residuals, AMG_REBUILD_INTERVAL};
use crate::solve_control::{SolveControl, SolveProgress};

/// Van Leer TVD limiter function `psi(r) = (r + |r|) / (1 + |r|)`.
pub fn van_leer_limiter(r: f64) -> f64 {
    if r <= 0.0 {
        0.0
    } else {
        2.0 * r / (1.0 + r)
    }
}

/// Configuration of the structured cavity solver (unit square, lid on top).
#[derive(Debug, Clone)]
pub struct StructuredCavityConfig {
    /// Cells in x.
    pub nx: usize,
    /// Cells in y.
    pub ny: usize,
    /// Density.
    pub density: f64,
    /// Dynamic viscosity (`mu = rho * U * L / Re`).
    pub viscosity: f64,
    /// Lid velocity.
    pub lid_velocity: f64,
    /// Maximum outer iterations.
    pub max_iterations: usize,
    /// Normalised residual target.
    pub residual_tolerance: f64,
    /// Momentum under-relaxation.
    pub momentum_under_relaxation: f64,
    /// Pressure under-relaxation.
    pub pressure_under_relaxation: f64,
    /// Inner pressure PCG relative tolerance.
    pub pressure_inner_tolerance: f64,
    /// Pressure preconditioner.
    pub preconditioner: PreconditionerKind,
}

impl Default for StructuredCavityConfig {
    fn default() -> Self {
        Self {
            nx: 64,
            ny: 64,
            density: 1.0,
            viscosity: 0.001,
            lid_velocity: 1.0,
            max_iterations: 5000,
            residual_tolerance: 1.0e-6,
            momentum_under_relaxation: 0.7,
            pressure_under_relaxation: 0.3,
            pressure_inner_tolerance: 0.05,
            preconditioner: PreconditionerKind::Ic0,
        }
    }
}

/// Result of the structured cavity solve.
#[derive(Debug, Clone)]
pub struct StructuredCavityResult {
    /// Cell-centred u (row-major, `j * nx + i`).
    pub u: Vec<f64>,
    /// Cell-centred v.
    pub v: Vec<f64>,
    /// Cell-centred pressure.
    pub p: Vec<f64>,
    /// Grid dimensions.
    pub nx: usize,
    /// Grid dimensions.
    pub ny: usize,
    /// Outer iterations performed.
    pub iterations: usize,
    /// Whether the residual target was reached.
    pub converged: bool,
    /// Residual history.
    pub residual_history: Vec<Residuals>,
    /// Total inner PCG iterations.
    pub pressure_inner_iterations: usize,
}

fn pressure_gradient(p: &[f64], nx: usize, ny: usize, dx: f64, dy: f64, out: &mut [[f64; 2]]) {
    for j in 0..ny {
        for i in 0..nx {
            let id = j * nx + i;
            let gx = if nx == 1 {
                0.0
            } else if i == 0 {
                (p[id + 1] - p[id]) / dx
            } else if i + 1 == nx {
                (p[id] - p[id - 1]) / dx
            } else {
                (p[id + 1] - p[id - 1]) / (2.0 * dx)
            };
            let gy = if ny == 1 {
                0.0
            } else if j == 0 {
                (p[id + nx] - p[id]) / dy
            } else if j + 1 == ny {
                (p[id] - p[id - nx]) / dy
            } else {
                (p[id + nx] - p[id - nx]) / (2.0 * dy)
            };
            out[id] = [gx, gy];
        }
    }
}

/// TVD face value increment over the upwind value:
/// `phi_f - phi_U = 0.5 psi(r) (phi_D - phi_U)`,
/// `r = (phi_U - phi_UU) / (phi_D - phi_U)`.
fn tvd_increment(phi_uu: f64, phi_u: f64, phi_d: f64) -> f64 {
    let denom = phi_d - phi_u;
    if denom == 0.0 {
        return 0.0;
    }
    let r = (phi_u - phi_uu) / denom;
    0.5 * van_leer_limiter(r) * denom
}

/// Solve the unit-square lid-driven cavity on a structured grid.
pub fn solve_structured_cavity(
    config: &StructuredCavityConfig,
    control: &SolveControl,
) -> CoreResult<StructuredCavityResult> {
    let (nx, ny) = (config.nx, config.ny);
    if nx < 2 || ny < 2 {
        return Err(CoreError::Numerical(
            "structured cavity needs at least 2x2 cells".to_owned(),
        ));
    }
    let n = nx * ny;
    let dx = 1.0 / nx as f64;
    let dy = 1.0 / ny as f64;
    let vol = dx * dy;
    let rho = config.density;
    let mu = config.viscosity;

    // Sparsity pattern (5-point) and face entry positions.
    let mut rows: Vec<Vec<usize>> = Vec::with_capacity(n);
    for j in 0..ny {
        for i in 0..nx {
            let id = j * nx + i;
            let mut row = vec![id];
            if i > 0 {
                row.push(id - 1);
            }
            if i + 1 < nx {
                row.push(id + 1);
            }
            if j > 0 {
                row.push(id - nx);
            }
            if j + 1 < ny {
                row.push(id + nx);
            }
            rows.push(row);
        }
    }
    let mut mom = CsrMatrix::from_row_columns(&rows)?;
    let mut pmat = CsrMatrix::from_row_columns(&rows)?;
    let mut ic0 = Ic0Preconditioner::new(&pmat);
    let mut jac_mom = JacobiPreconditioner::new(n);
    let mut jac_p = JacobiPreconditioner::new(n);
    let mut bicg_ws = BicgstabWorkspace::new(n);
    let mut pcg_ws = PcgWorkspace::new(n);
    let mut amg: Option<AmgPreconditioner> = None;
    let mut amg_age = 0_usize;

    let mut u = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut p_corr = vec![0.0; n];
    let mut rhs_u = vec![0.0; n];
    let mut rhs_v = vec![0.0; n];
    let mut rhs_p = vec![0.0; n];
    let mut d_cell = vec![0.0; n];
    let mut grad_p = vec![[0.0, 0.0]; n];
    let mut grad_pcorr = vec![[0.0, 0.0]; n];
    let mut tmp = vec![0.0; n];
    // Face fluxes: east faces of each cell (nx*ny, boundary column unused
    // for flux storage but kept for indexing simplicity) and north faces.
    let mut flux_e: Vec<f64> = vec![0.0; n];
    let mut flux_n: Vec<f64> = vec![0.0; n];

    // Pre-resolved matrix positions for east/north faces (hot-loop path).
    let mut pos_e = vec![[usize::MAX, usize::MAX]; n];
    let mut pos_n = vec![[usize::MAX, usize::MAX]; n];
    for j in 0..ny {
        for i in 0..nx {
            let id = j * nx + i;
            if i + 1 < nx {
                if let (Some(a), Some(b)) =
                    (mom.entry_index(id, id + 1), mom.entry_index(id + 1, id))
                {
                    pos_e[id] = [a, b];
                }
            }
            if j + 1 < ny {
                if let (Some(a), Some(b)) =
                    (mom.entry_index(id, id + nx), mom.entry_index(id + nx, id))
                {
                    pos_n[id] = [a, b];
                }
            }
        }
    }
    let mut imbalance = vec![0.0; n];
    let diff_x = mu * dy / dx; // interior east/west diffusion coefficient
    let diff_y = mu * dx / dy;
    let mut history = Vec::new();
    let mut pressure_inner_total = 0usize;
    let mut converged = false;
    let mut iterations_done = 0usize;

    for iteration in 1..=config.max_iterations {
        control.check_cancelled()?;
        iterations_done = iteration;
        pressure_gradient(&p, nx, ny, dx, dy, &mut grad_p);

        // --- Assemble momentum ---
        mom.zero_values();
        for i in 0..n {
            rhs_u[i] = 0.0;
            rhs_v[i] = 0.0;
        }
        // Interior east faces.
        for j in 0..ny {
            for i in 0..nx - 1 {
                let id = j * nx + i;
                let nb = id + 1;
                let f = flux_e[id];
                let p_f = 0.5 * (p[id] + p[nb]);
                rhs_u[id] -= p_f * dy;
                rhs_u[nb] += p_f * dy;
                let diag = mom.diag_pos(id);
                let diag_nb = mom.diag_pos(nb);
                mom.add_at(diag, f.max(0.0) + diff_x);
                mom.add_at(pos_e[id][0], f.min(0.0) - diff_x);
                mom.add_at(diag_nb, (-f).max(0.0) + diff_x);
                mom.add_at(pos_e[id][1], (-f).min(0.0) - diff_x);
                // Van Leer TVD deferred correction.
                let (du, dv) = if f >= 0.0 {
                    let uu = if i > 0 { id - 1 } else { id };
                    // Ghost value mirrors the wall value 0: phi_ghost=-phi_P
                    // when the far-upwind cell is the boundary ghost.
                    let (gu, gv) = if i > 0 {
                        (u[uu], v[uu])
                    } else {
                        (-u[id], -v[id])
                    };
                    (
                        tvd_increment(gu, u[id], u[nb]),
                        tvd_increment(gv, v[id], v[nb]),
                    )
                } else {
                    let (gu, gv) = if i + 2 < nx {
                        (u[nb + 1], v[nb + 1])
                    } else {
                        (-u[nb], -v[nb])
                    };
                    (
                        tvd_increment(gu, u[nb], u[id]),
                        tvd_increment(gv, v[nb], v[id]),
                    )
                };
                rhs_u[id] -= f * du;
                rhs_v[id] -= f * dv;
                rhs_u[nb] += f * du;
                rhs_v[nb] += f * dv;
            }
        }
        // Interior north faces.
        for j in 0..ny - 1 {
            for i in 0..nx {
                let id = j * nx + i;
                let nb = id + nx;
                let f = flux_n[id];
                let p_f = 0.5 * (p[id] + p[nb]);
                rhs_v[id] -= p_f * dx;
                rhs_v[nb] += p_f * dx;
                let diag = mom.diag_pos(id);
                let diag_nb = mom.diag_pos(nb);
                mom.add_at(diag, f.max(0.0) + diff_y);
                mom.add_at(pos_n[id][0], f.min(0.0) - diff_y);
                mom.add_at(diag_nb, (-f).max(0.0) + diff_y);
                mom.add_at(pos_n[id][1], (-f).min(0.0) - diff_y);
                let (du, dv) = if f >= 0.0 {
                    let (gu, gv) = if j > 0 {
                        (u[id - nx], v[id - nx])
                    } else {
                        (-u[id], -v[id])
                    };
                    (
                        tvd_increment(gu, u[id], u[nb]),
                        tvd_increment(gv, v[id], v[nb]),
                    )
                } else {
                    let (gu, gv) = if j + 2 < ny {
                        (u[nb + nx], v[nb + nx])
                    } else {
                        // Far-upwind ghost above the lid: u_ghost = 2 U_lid - u_N.
                        (2.0 * config.lid_velocity - u[nb], -v[nb])
                    };
                    (
                        tvd_increment(gu, u[nb], u[id]),
                        tvd_increment(gv, v[nb], v[id]),
                    )
                };
                rhs_u[id] -= f * du;
                rhs_v[id] -= f * dv;
                rhs_u[nb] += f * du;
                rhs_v[nb] += f * dv;
            }
        }
        // Boundary faces: pressure source + Dirichlet diffusion.
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                let diag = mom.diag_pos(id);
                if i == 0 {
                    rhs_u[id] += p[id] * dy; // -p_f * Sf, Sf=(-dy,0)
                    mom.add_at(diag, 2.0 * diff_x);
                }
                if i + 1 == nx {
                    rhs_u[id] -= p[id] * dy;
                    mom.add_at(diag, 2.0 * diff_x);
                }
                if j == 0 {
                    rhs_v[id] += p[id] * dx;
                    mom.add_at(diag, 2.0 * diff_y);
                }
                if j + 1 == ny {
                    rhs_v[id] -= p[id] * dx;
                    mom.add_at(diag, 2.0 * diff_y);
                    rhs_u[id] += 2.0 * diff_y * config.lid_velocity;
                }
            }
        }

        // --- Residuals ---
        for val in imbalance.iter_mut() {
            *val = 0.0;
        }
        let mut sum_abs_flux = 0.0;
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                if i + 1 < nx {
                    imbalance[id] += flux_e[id];
                    imbalance[id + 1] -= flux_e[id];
                    sum_abs_flux += flux_e[id].abs();
                }
                if j + 1 < ny {
                    imbalance[id] += flux_n[id];
                    imbalance[id + nx] -= flux_n[id];
                    sum_abs_flux += flux_n[id].abs();
                }
            }
        }
        let continuity =
            imbalance.iter().map(|x| x.abs()).sum::<f64>() / sum_abs_flux.max(1.0e-300);
        mom.matvec(&u, &mut tmp);
        let mut res_u = 0.0;
        let mut scale = 0.0;
        for i in 0..n {
            res_u += (tmp[i] - rhs_u[i]).abs();
            scale += mom.diag(i).abs() * config.lid_velocity.abs().max(1.0e-12);
        }
        mom.matvec(&v, &mut tmp);
        let mut res_v = 0.0;
        for i in 0..n {
            res_v += (tmp[i] - rhs_v[i]).abs();
        }
        let residuals = Residuals {
            iteration,
            continuity,
            momentum_u: res_u / scale.max(1.0e-300),
            momentum_v: res_v / scale.max(1.0e-300),
            overall: 0.0,
        };
        let overall = residuals
            .continuity
            .max(residuals.momentum_u)
            .max(residuals.momentum_v);
        history.push(Residuals {
            overall,
            ..residuals
        });
        control.report_progress(SolveProgress {
            iteration: iteration as u64,
            residual: Some(overall),
            fraction: None,
        });
        if !overall.is_finite() {
            return Err(CoreError::Numerical(format!(
                "structured cavity diverged at iteration {iteration}"
            )));
        }
        if overall < config.residual_tolerance {
            converged = true;
            break;
        }
        if iteration == config.max_iterations {
            break;
        }

        // --- Momentum solve with under-relaxation ---
        let alpha_u = config.momentum_under_relaxation;
        for i in 0..n {
            let diag_pos = mom.diag_pos(i);
            let diag = mom.value_at(diag_pos);
            d_cell[i] = vol * alpha_u / diag;
            mom.set_at(diag_pos, diag / alpha_u);
            let relax = (1.0 - alpha_u) / alpha_u * diag;
            rhs_u[i] += relax * u[i];
            rhs_v[i] += relax * v[i];
        }
        jac_mom.factorize(&mom)?;
        let max_inner = (10 * n).max(1000);
        bicgstab(
            &mom,
            &rhs_u,
            &mut u,
            1.0e-4,
            max_inner,
            &mut bicg_ws,
            &jac_mom,
        )?;
        bicgstab(
            &mom,
            &rhs_v,
            &mut v,
            1.0e-4,
            max_inner,
            &mut bicg_ws,
            &jac_mom,
        )?;

        // --- Rhie-Chow fluxes ---
        for j in 0..ny {
            for i in 0..nx - 1 {
                let id = j * nx + i;
                let nb = id + 1;
                let d_f = 0.5 * (d_cell[id] + d_cell[nb]);
                let u_f = 0.5 * (u[id] + u[nb])
                    - d_f * ((p[nb] - p[id]) / dx - 0.5 * (grad_p[id][0] + grad_p[nb][0]));
                flux_e[id] = rho * u_f * dy;
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx {
                let id = j * nx + i;
                let nb = id + nx;
                let d_f = 0.5 * (d_cell[id] + d_cell[nb]);
                let v_f = 0.5 * (v[id] + v[nb])
                    - d_f * ((p[nb] - p[id]) / dy - 0.5 * (grad_p[id][1] + grad_p[nb][1]));
                flux_n[id] = rho * v_f * dx;
            }
        }

        // --- Pressure correction ---
        pmat.zero_values();
        rhs_p.fill(0.0);
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                if i + 1 < nx {
                    let nb = id + 1;
                    let coeff = rho * 0.5 * (d_cell[id] + d_cell[nb]) * dy / dx;
                    let diag = pmat.diag_pos(id);
                    let diag_nb = pmat.diag_pos(nb);
                    pmat.add_at(diag, coeff);
                    pmat.add_at(pos_e[id][0], -coeff);
                    pmat.add_at(diag_nb, coeff);
                    pmat.add_at(pos_e[id][1], -coeff);
                    rhs_p[id] -= flux_e[id];
                    rhs_p[nb] += flux_e[id];
                }
                if j + 1 < ny {
                    let nb = id + nx;
                    let coeff = rho * 0.5 * (d_cell[id] + d_cell[nb]) * dx / dy;
                    let diag = pmat.diag_pos(id);
                    let diag_nb = pmat.diag_pos(nb);
                    pmat.add_at(diag, coeff);
                    pmat.add_at(pos_n[id][0], -coeff);
                    pmat.add_at(diag_nb, coeff);
                    pmat.add_at(pos_n[id][1], -coeff);
                    rhs_p[id] -= flux_n[id];
                    rhs_p[nb] += flux_n[id];
                }
            }
        }
        // Anchor pressure level (symmetric penalty, keeps SPD).
        let diag0 = pmat.diag_pos(0);
        let beta = pmat.value_at(diag0).abs().max(1.0e-30);
        pmat.add_at(diag0, beta);
        for val in p_corr.iter_mut() {
            *val = 0.0;
        }
        let rep = match config.preconditioner.resolve(n) {
            PreconditionerKind::Amg => {
                if amg.is_none() || amg_age >= AMG_REBUILD_INTERVAL {
                    amg = Some(AmgPreconditioner::new(&pmat)?);
                    amg_age = 0;
                }
                amg_age += 1;
                let amg_ref = match amg.as_mut() {
                    Some(amg) => amg,
                    None => {
                        return Err(CoreError::Numerical(
                            "AMG hierarchy missing after build".to_owned(),
                        ))
                    }
                };
                pcg(
                    &pmat,
                    &rhs_p,
                    &mut p_corr,
                    config.pressure_inner_tolerance,
                    max_inner,
                    &mut pcg_ws,
                    |r, z| amg_ref.solve(r, z, &ParallelContext::serial()),
                )?
            }
            PreconditionerKind::Ic0 | PreconditionerKind::Auto => {
                ic0.factorize(&pmat)?;
                pcg(
                    &pmat,
                    &rhs_p,
                    &mut p_corr,
                    config.pressure_inner_tolerance,
                    max_inner,
                    &mut pcg_ws,
                    |r, z| ic0.solve(r, z),
                )?
            }
            PreconditionerKind::Jacobi => {
                jac_p.factorize(&pmat)?;
                pcg(
                    &pmat,
                    &rhs_p,
                    &mut p_corr,
                    config.pressure_inner_tolerance,
                    max_inner,
                    &mut pcg_ws,
                    |r, z| jac_p.solve(r, z),
                )?
            }
        };
        pressure_inner_total += rep.iterations;
        // Correct fluxes, velocities, pressure.
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                if i + 1 < nx {
                    let nb = id + 1;
                    flux_e[id] -=
                        rho * 0.5 * (d_cell[id] + d_cell[nb]) * dy / dx * (p_corr[nb] - p_corr[id]);
                }
                if j + 1 < ny {
                    let nb = id + nx;
                    flux_n[id] -=
                        rho * 0.5 * (d_cell[id] + d_cell[nb]) * dx / dy * (p_corr[nb] - p_corr[id]);
                }
            }
        }
        pressure_gradient(&p_corr, nx, ny, dx, dy, &mut grad_pcorr);
        let mut mean_p = 0.0;
        for i in 0..n {
            u[i] -= d_cell[i] * grad_pcorr[i][0];
            v[i] -= d_cell[i] * grad_pcorr[i][1];
            p[i] += config.pressure_under_relaxation * p_corr[i];
            mean_p += p[i];
        }
        mean_p /= n as f64;
        for pi in p.iter_mut() {
            *pi -= mean_p;
        }
    }

    Ok(StructuredCavityResult {
        u,
        v,
        p,
        nx,
        ny,
        iterations: iterations_done,
        converged,
        residual_history: history,
        pressure_inner_iterations: pressure_inner_total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn van_leer_limiter_values() {
        assert_eq!(van_leer_limiter(-1.0), 0.0);
        assert_eq!(van_leer_limiter(0.0), 0.0);
        assert!((van_leer_limiter(1.0) - 1.0).abs() < 1.0e-15);
        assert!((van_leer_limiter(3.0) - 1.5).abs() < 1.0e-15);
    }

    #[test]
    fn structured_cavity_re100() -> CoreResult<()> {
        let config = StructuredCavityConfig {
            nx: 24,
            ny: 24,
            viscosity: 0.01,
            max_iterations: 3000,
            ..StructuredCavityConfig::default()
        };
        let result = solve_structured_cavity(&config, &SolveControl::new())?;
        assert!(result.converged, "{:?}", result.residual_history.last());
        // Centre u vs Ghia -0.20581 (24x24 grid, loose tolerance).
        let id = 12 * 24 + 12;
        assert!((result.u[id] + 0.20581).abs() < 0.04, "u {}", result.u[id]);
        Ok(())
    }
}
