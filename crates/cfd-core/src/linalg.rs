//! Sparse linear algebra: CSR matrices, BiCGSTAB, PCG, Jacobi and IC(0).
//!
//! All solvers operate on pre-allocated workspaces so hot loops perform no
//! heap allocation. The pressure Poisson matrix is symmetric positive
//! definite, therefore it is solved with PCG preconditioned by a CSR
//! incomplete Cholesky factorisation IC(0) that stores only the lower
//! triangle `L` (a non-symmetric ILU(0) must never be fed to PCG). A Jacobi
//! preconditioner is retained for comparison runs.

use crate::error::{CoreError, CoreResult};

/// Compressed sparse row matrix with a fixed sparsity pattern.
///
/// Values are overwritten in place each assembly; the pattern (row pointers,
/// column indices, diagonal positions) is built once.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    diag_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a matrix from per-row column lists (sorted, de-duplicated here).
    /// Every row must contain its diagonal entry.
    pub fn from_row_columns(rows: &[Vec<usize>]) -> CoreResult<Self> {
        let n = rows.len();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut diag_idx = Vec::with_capacity(n);
        row_ptr.push(0);
        for (i, row) in rows.iter().enumerate() {
            let mut cols: Vec<usize> = row.clone();
            cols.sort_unstable();
            cols.dedup();
            let mut diag = None;
            for (k, &c) in cols.iter().enumerate() {
                if c >= n {
                    return Err(CoreError::Numerical(format!(
                        "CSR column {c} out of range for size {n}"
                    )));
                }
                if c == i {
                    diag = Some(row_ptr[i] + k);
                }
            }
            match diag {
                Some(d) => diag_idx.push(d),
                None => {
                    return Err(CoreError::Numerical(format!(
                        "CSR row {i} is missing its diagonal entry"
                    )))
                }
            }
            col_idx.extend_from_slice(&cols);
            row_ptr.push(col_idx.len());
        }
        let values = vec![0.0; col_idx.len()];
        Ok(Self {
            n,
            row_ptr,
            col_idx,
            diag_idx,
            values,
        })
    }

    /// Matrix dimension.
    pub fn size(&self) -> usize {
        self.n
    }

    /// Number of stored non-zeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Zero all values in place (pattern retained, no allocation).
    pub fn zero_values(&mut self) {
        self.values.fill(0.0);
    }

    /// Position of entry `(i, j)` in the values array, if present.
    pub fn entry_index(&self, i: usize, j: usize) -> Option<usize> {
        let (start, end) = (self.row_ptr[i], self.row_ptr[i + 1]);
        self.col_idx[start..end]
            .binary_search(&j)
            .ok()
            .map(|k| start + k)
    }

    /// Add `value` to entry `(i, j)`; the entry must exist in the pattern.
    pub fn add(&mut self, i: usize, j: usize, value: f64) -> CoreResult<()> {
        match self.entry_index(i, j) {
            Some(k) => {
                self.values[k] += value;
                Ok(())
            }
            None => Err(CoreError::Numerical(format!(
                "CSR entry ({i}, {j}) not in sparsity pattern"
            ))),
        }
    }

    /// Add `value` at a pre-resolved position (hot-loop path, no search).
    pub fn add_at(&mut self, pos: usize, value: f64) {
        self.values[pos] += value;
    }

    /// Set the value at a pre-resolved position.
    pub fn set_at(&mut self, pos: usize, value: f64) {
        self.values[pos] = value;
    }

    /// Value at a pre-resolved position.
    pub fn value_at(&self, pos: usize) -> f64 {
        self.values[pos]
    }

    /// Position of the diagonal entry of row `i`.
    pub fn diag_pos(&self, i: usize) -> usize {
        self.diag_idx[i]
    }

    /// Diagonal value of row `i`.
    pub fn diag(&self, i: usize) -> f64 {
        self.values[self.diag_idx[i]]
    }

    /// Row slice `(columns, values)` for row `i`.
    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let (s, e) = (self.row_ptr[i], self.row_ptr[i + 1]);
        (&self.col_idx[s..e], &self.values[s..e])
    }

    /// Row pointer array.
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Column index array.
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Values array.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// `y = A x` (no allocation).
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for i in 0..self.n {
            let (s, e) = (self.row_ptr[i], self.row_ptr[i + 1]);
            let mut sum = 0.0;
            for k in s..e {
                sum += self.values[k] * x[self.col_idx[k]];
            }
            y[i] = sum;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Outcome of an iterative linear solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearSolveReport {
    /// Iterations performed.
    pub iterations: usize,
    /// Initial residual norm `||b - A x0||`.
    pub initial_residual: f64,
    /// Final residual norm.
    pub final_residual: f64,
    /// Whether the relative tolerance was reached.
    pub converged: bool,
}

/// Preconditioner choice for the (SPD) pressure system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreconditionerKind {
    /// Incomplete Cholesky IC(0), lower triangle only (default).
    #[default]
    Ic0,
    /// Diagonal (Jacobi) scaling, retained for comparison.
    Jacobi,
}

/// IC(0) factorisation stored as a lower-triangular CSR matrix `L`
/// (including the diagonal), so the preconditioner is `M = L L^T`.
#[derive(Debug, Clone)]
pub struct Ic0Preconditioner {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    diag_idx: Vec<usize>,
    values: Vec<f64>,
    /// Position of each stored lower entry in the source matrix values
    /// (pre-resolved once; factorisation is a hot loop).
    a_pos: Vec<usize>,
    /// Diagonal shift that was needed to keep all pivots positive
    /// (0.0 when the plain IC(0) succeeded).
    pub diagonal_shift: f64,
}

impl Ic0Preconditioner {
    /// Allocate the lower-triangular pattern of `a` (values filled by
    /// [`Ic0Preconditioner::factorize`]).
    pub fn new(a: &CsrMatrix) -> Self {
        let n = a.size();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut diag_idx = Vec::with_capacity(n);
        let mut a_pos = Vec::new();
        row_ptr.push(0);
        for i in 0..n {
            let (cols, _) = a.row(i);
            let row_start = a.row_ptr()[i];
            for (k, &c) in cols.iter().enumerate() {
                if c <= i {
                    if c == i {
                        diag_idx.push(col_idx.len());
                    }
                    col_idx.push(c);
                    a_pos.push(row_start + k);
                }
            }
            row_ptr.push(col_idx.len());
        }
        let values = vec![0.0; col_idx.len()];
        Self {
            n,
            row_ptr,
            col_idx,
            diag_idx,
            values,
            a_pos,
            diagonal_shift: 0.0,
        }
    }

    /// Factorise `a` in place. If a non-positive pivot appears, retry with a
    /// growing diagonal shift `shift * diag(a)` (the validated fallback).
    pub fn factorize(&mut self, a: &CsrMatrix) -> CoreResult<()> {
        let mut shift = 0.0_f64;
        for _attempt in 0..12 {
            if self.try_factorize(a, shift) {
                self.diagonal_shift = shift;
                return Ok(());
            }
            shift = if shift == 0.0 { 1.0e-4 } else { shift * 10.0 };
        }
        Err(CoreError::Numerical(
            "IC(0) factorisation failed: non-positive pivot persists after diagonal shifts"
                .to_owned(),
        ))
    }

    fn try_factorize(&mut self, a: &CsrMatrix, shift: f64) -> bool {
        for i in 0..self.n {
            let (ls, le) = (self.row_ptr[i], self.row_ptr[i + 1]);
            for lk in ls..le {
                let j = self.col_idx[lk];
                let mut sum = a.value_at(self.a_pos[lk]);
                if i == j {
                    sum += shift * a.diag(i).abs();
                }
                // sum -= sum_{k<j} L[i,k] * L[j,k]
                let (js, je) = (self.row_ptr[j], self.row_ptr[j + 1]);
                let mut p = ls;
                let mut q = js;
                while p < lk && q < je {
                    let cp = self.col_idx[p];
                    let cq = self.col_idx[q];
                    if cp == cq {
                        sum -= self.values[p] * self.values[q];
                        p += 1;
                        q += 1;
                    } else if cp < cq {
                        p += 1;
                    } else {
                        q += 1;
                    }
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return false;
                    }
                    self.values[lk] = sum.sqrt();
                } else {
                    let d = self.values[self.diag_idx[j]];
                    if d == 0.0 {
                        return false;
                    }
                    self.values[lk] = sum / d;
                }
            }
        }
        true
    }

    /// Solve `L L^T z = r` (forward substitution + scatter
    /// back-substitution, O(nnz), no allocation).
    pub fn solve(&self, r: &[f64], z: &mut [f64]) {
        for i in 0..self.n {
            let (s, e) = (self.row_ptr[i], self.row_ptr[i + 1]);
            let mut sum = r[i];
            for k in s..e {
                let j = self.col_idx[k];
                if j < i {
                    sum -= self.values[k] * z[j];
                }
            }
            z[i] = sum / self.values[self.diag_idx[i]];
        }
        for i in (0..self.n).rev() {
            z[i] /= self.values[self.diag_idx[i]];
            let zi = z[i];
            let (s, e) = (self.row_ptr[i], self.row_ptr[i + 1]);
            for k in s..e {
                let j = self.col_idx[k];
                if j < i {
                    z[j] -= self.values[k] * zi;
                }
            }
        }
    }
}

/// Jacobi (diagonal) preconditioner workspace.
#[derive(Debug, Clone)]
pub struct JacobiPreconditioner {
    inv_diag: Vec<f64>,
}

impl JacobiPreconditioner {
    /// Allocate for a system of size `n`.
    pub fn new(n: usize) -> Self {
        Self {
            inv_diag: vec![0.0; n],
        }
    }

    /// Refresh from the diagonal of `a`.
    pub fn factorize(&mut self, a: &CsrMatrix) -> CoreResult<()> {
        for (i, inv) in self.inv_diag.iter_mut().enumerate() {
            let d = a.diag(i);
            if d == 0.0 || !d.is_finite() {
                return Err(CoreError::Numerical(format!(
                    "Jacobi preconditioner: zero diagonal at row {i}"
                )));
            }
            *inv = 1.0 / d;
        }
        Ok(())
    }

    /// `z = D^{-1} r`.
    pub fn solve(&self, r: &[f64], z: &mut [f64]) {
        for i in 0..r.len() {
            z[i] = self.inv_diag[i] * r[i];
        }
    }
}

/// Pre-allocated workspace for PCG.
#[derive(Debug, Clone)]
pub struct PcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl PcgWorkspace {
    /// Allocate for size `n`.
    pub fn new(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }
}

/// Preconditioned conjugate gradients for SPD systems.
///
/// Stops when `||r|| <= rel_tol * ||r0||`. `apply_precond` maps residual to
/// preconditioned residual without allocating.
pub fn pcg<F>(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    mut apply_precond: F,
) -> CoreResult<LinearSolveReport>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = a.size();
    a.matvec(x, &mut ws.ap);
    for i in 0..n {
        ws.r[i] = b[i] - ws.ap[i];
    }
    let r0 = norm(&ws.r);
    if r0 == 0.0 {
        return Ok(LinearSolveReport {
            iterations: 0,
            initial_residual: 0.0,
            final_residual: 0.0,
            converged: true,
        });
    }
    apply_precond(&ws.r, &mut ws.z);
    ws.p.copy_from_slice(&ws.z);
    let mut rz = dot(&ws.r, &ws.z);
    if rz <= 0.0 || rz.is_nan() {
        return Err(CoreError::Numerical(
            "PCG breakdown: r^T z <= 0 (preconditioner not SPD?)".to_owned(),
        ));
    }
    let target = rel_tol * r0;
    let mut iterations = 0;
    let mut r_norm = r0;
    while iterations < max_iter {
        a.matvec(&ws.p, &mut ws.ap);
        let pap = dot(&ws.p, &ws.ap);
        if pap <= 0.0 || pap.is_nan() {
            return Err(CoreError::Numerical(
                "PCG breakdown: p^T A p <= 0 (matrix not SPD)".to_owned(),
            ));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * ws.p[i];
            ws.r[i] -= alpha * ws.ap[i];
        }
        iterations += 1;
        r_norm = norm(&ws.r);
        if r_norm <= target {
            break;
        }
        apply_precond(&ws.r, &mut ws.z);
        let rz_new = dot(&ws.r, &ws.z);
        if rz_new <= 0.0 || rz_new.is_nan() {
            return Err(CoreError::Numerical(
                "PCG breakdown: r^T z <= 0 (preconditioner not SPD?)".to_owned(),
            ));
        }
        let beta = rz_new / rz;
        for i in 0..n {
            ws.p[i] = ws.z[i] + beta * ws.p[i];
        }
        rz = rz_new;
    }
    Ok(LinearSolveReport {
        iterations,
        initial_residual: r0,
        final_residual: r_norm,
        converged: r_norm <= target,
    })
}

/// Pre-allocated workspace for BiCGSTAB.
#[derive(Debug, Clone)]
pub struct BicgstabWorkspace {
    r: Vec<f64>,
    r_hat: Vec<f64>,
    p: Vec<f64>,
    v: Vec<f64>,
    s: Vec<f64>,
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl BicgstabWorkspace {
    /// Allocate for size `n`.
    pub fn new(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            r_hat: vec![0.0; n],
            p: vec![0.0; n],
            v: vec![0.0; n],
            s: vec![0.0; n],
            t: vec![0.0; n],
            y: vec![0.0; n],
            z: vec![0.0; n],
        }
    }
}

/// BiCGSTAB with Jacobi preconditioning for the (non-symmetric) momentum
/// systems. Stops when `||r|| <= rel_tol * ||r0||`.
pub fn bicgstab(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_iter: usize,
    ws: &mut BicgstabWorkspace,
    jacobi: &JacobiPreconditioner,
) -> CoreResult<LinearSolveReport> {
    let n = a.size();
    a.matvec(x, &mut ws.v);
    for i in 0..n {
        ws.r[i] = b[i] - ws.v[i];
        ws.r_hat[i] = ws.r[i];
        ws.p[i] = 0.0;
        ws.v[i] = 0.0;
    }
    let r0 = norm(&ws.r);
    if r0 == 0.0 {
        return Ok(LinearSolveReport {
            iterations: 0,
            initial_residual: 0.0,
            final_residual: 0.0,
            converged: true,
        });
    }
    let target = rel_tol * r0;
    let mut rho_old = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut iterations = 0;
    let mut r_norm = r0;
    while iterations < max_iter {
        let rho = dot(&ws.r_hat, &ws.r);
        if rho == 0.0 || omega == 0.0 {
            return Err(CoreError::Numerical(
                "BiCGSTAB breakdown: rho or omega is zero".to_owned(),
            ));
        }
        let beta = (rho / rho_old) * (alpha / omega);
        for i in 0..n {
            ws.p[i] = ws.r[i] + beta * (ws.p[i] - omega * ws.v[i]);
        }
        jacobi.solve(&ws.p, &mut ws.y);
        a.matvec(&ws.y, &mut ws.v);
        let rhat_v = dot(&ws.r_hat, &ws.v);
        if rhat_v == 0.0 {
            return Err(CoreError::Numerical(
                "BiCGSTAB breakdown: r_hat^T v is zero".to_owned(),
            ));
        }
        alpha = rho / rhat_v;
        for i in 0..n {
            ws.s[i] = ws.r[i] - alpha * ws.v[i];
        }
        r_norm = norm(&ws.s);
        iterations += 1;
        if r_norm <= target {
            for i in 0..n {
                x[i] += alpha * ws.y[i];
                ws.r[i] = ws.s[i];
            }
            break;
        }
        jacobi.solve(&ws.s, &mut ws.z);
        a.matvec(&ws.z, &mut ws.t);
        let tt = dot(&ws.t, &ws.t);
        if tt == 0.0 {
            return Err(CoreError::Numerical(
                "BiCGSTAB breakdown: t^T t is zero".to_owned(),
            ));
        }
        omega = dot(&ws.t, &ws.s) / tt;
        for i in 0..n {
            x[i] += alpha * ws.y[i] + omega * ws.z[i];
            ws.r[i] = ws.s[i] - omega * ws.t[i];
        }
        r_norm = norm(&ws.r);
        rho_old = rho;
        if r_norm <= target {
            break;
        }
    }
    Ok(LinearSolveReport {
        iterations,
        initial_residual: r0,
        final_residual: r_norm,
        converged: r_norm <= target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poisson_2d(nx: usize, ny: usize) -> CoreResult<CsrMatrix> {
        let n = nx * ny;
        let mut rows = vec![Vec::new(); n];
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                rows[id].push(id);
                if i > 0 {
                    rows[id].push(id - 1);
                }
                if i + 1 < nx {
                    rows[id].push(id + 1);
                }
                if j > 0 {
                    rows[id].push(id - nx);
                }
                if j + 1 < ny {
                    rows[id].push(id + nx);
                }
            }
        }
        let mut a = CsrMatrix::from_row_columns(&rows)?;
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                let mut diag = 0.0;
                for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ii = i as isize + di;
                    let jj = j as isize + dj;
                    diag += 1.0;
                    if ii >= 0 && ii < nx as isize && jj >= 0 && jj < ny as isize {
                        a.add(id, (jj as usize) * nx + ii as usize, -1.0)?;
                    }
                }
                let pos = a.diag_pos(id);
                a.set_at(pos, diag);
            }
        }
        Ok(a)
    }

    #[test]
    fn pcg_ic0_solves_poisson_and_beats_jacobi() -> CoreResult<()> {
        let (nx, ny) = (24, 24);
        let a = poisson_2d(nx, ny)?;
        let n = a.size();
        let b = vec![1.0; n];
        let mut ws = PcgWorkspace::new(n);

        let mut ic0 = Ic0Preconditioner::new(&a);
        ic0.factorize(&a)?;
        assert_eq!(ic0.diagonal_shift, 0.0);
        let mut x = vec![0.0; n];
        let rep_ic = pcg(&a, &b, &mut x, 1.0e-10, 1000, &mut ws, |r, z| {
            ic0.solve(r, z)
        })?;
        assert!(rep_ic.converged);

        let mut jac = JacobiPreconditioner::new(n);
        jac.factorize(&a)?;
        let mut x2 = vec![0.0; n];
        let rep_jac = pcg(&a, &b, &mut x2, 1.0e-10, 1000, &mut ws, |r, z| {
            jac.solve(r, z)
        })?;
        assert!(rep_jac.converged);
        assert!(
            rep_ic.iterations < rep_jac.iterations,
            "IC(0) {} should beat Jacobi {}",
            rep_ic.iterations,
            rep_jac.iterations
        );
        for i in 0..n {
            assert!((x[i] - x2[i]).abs() < 1.0e-6);
        }
        Ok(())
    }

    #[test]
    fn ic0_apply_is_symmetric_positive() -> CoreResult<()> {
        // M^{-1} must be SPD for PCG: check r^T M^{-1} r > 0 and symmetry.
        let a = poisson_2d(8, 8)?;
        let n = a.size();
        let mut ic0 = Ic0Preconditioner::new(&a);
        ic0.factorize(&a)?;
        let r: Vec<f64> = (0..n).map(|i| ((i * 37 % 11) as f64) - 5.0).collect();
        let s: Vec<f64> = (0..n).map(|i| ((i * 53 % 7) as f64) - 3.0).collect();
        let mut zr = vec![0.0; n];
        let mut zs = vec![0.0; n];
        ic0.solve(&r, &mut zr);
        ic0.solve(&s, &mut zs);
        assert!(dot(&r, &zr) > 0.0);
        assert!((dot(&s, &zr) - dot(&r, &zs)).abs() < 1.0e-10);
        Ok(())
    }

    #[test]
    fn bicgstab_solves_nonsymmetric_system() -> CoreResult<()> {
        // Convection-diffusion-like non-symmetric M-matrix.
        let (nx, ny) = (20, 20);
        let n = nx * ny;
        let mut rows = vec![Vec::new(); n];
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                rows[id].push(id);
                if i > 0 {
                    rows[id].push(id - 1);
                }
                if i + 1 < nx {
                    rows[id].push(id + 1);
                }
                if j > 0 {
                    rows[id].push(id - nx);
                }
                if j + 1 < ny {
                    rows[id].push(id + nx);
                }
            }
        }
        let mut a = CsrMatrix::from_row_columns(&rows)?;
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                let mut diag = 0.0;
                // west: diffusion + inflow convection, east: diffusion only
                diag += 3.0;
                if i > 0 {
                    a.add(id, id - 1, -3.0)?;
                }
                diag += 1.0;
                if i + 1 < nx {
                    a.add(id, id + 1, -1.0)?;
                }
                diag += 1.0;
                if j > 0 {
                    a.add(id, id - nx, -1.0)?;
                }
                diag += 1.0;
                if j + 1 < ny {
                    a.add(id, id + nx, -1.0)?;
                }
                let pos = a.diag_pos(id);
                a.set_at(pos, diag);
            }
        }
        let x_true: Vec<f64> = (0..n).map(|i| ((i % 13) as f64) * 0.1).collect();
        let mut b = vec![0.0; n];
        a.matvec(&x_true, &mut b);
        let mut jac = JacobiPreconditioner::new(n);
        jac.factorize(&a)?;
        let mut ws = BicgstabWorkspace::new(n);
        let mut x = vec![0.0; n];
        let rep = bicgstab(&a, &b, &mut x, 1.0e-12, 1000, &mut ws, &jac)?;
        assert!(rep.converged);
        for i in 0..n {
            assert!((x[i] - x_true[i]).abs() < 1.0e-8);
        }
        Ok(())
    }
}
