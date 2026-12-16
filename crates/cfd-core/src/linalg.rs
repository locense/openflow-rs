//! Sparse linear algebra: CSR matrices, BiCGSTAB, PCG, Jacobi and IC(0).
//!
//! All solvers operate on pre-allocated workspaces so hot loops perform no
//! heap allocation. The pressure Poisson matrix is symmetric positive
//! definite, therefore it is solved with PCG preconditioned by a CSR
//! incomplete Cholesky factorisation IC(0) that stores only the lower
//! triangle `L` (a non-symmetric ILU(0) must never be fed to PCG). A Jacobi
//! preconditioner is retained for comparison runs.

use rayon::prelude::*;

use crate::error::{CoreError, CoreResult};
use crate::parallel::{dot_par, reduction_partials, ParallelContext};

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
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = self.row_dot(i, x);
        }
    }

    /// `y = A x`, row-parallel when `par` engages (Phase 7). Each row
    /// is summed by one task in the serial order, so the result is
    /// bitwise identical to [`CsrMatrix::matvec`].
    pub fn matvec_par(&self, x: &[f64], y: &mut [f64], par: &ParallelContext) {
        if !par.enabled_for(self.n) {
            self.matvec(x, y);
            return;
        }
        // Coarse chunks: one task per 8192 rows keeps fork/join
        // overhead far below the (memory-bound) SpMV work.
        y.par_chunks_mut(8192)
            .enumerate()
            .for_each(|(chunk, rows)| {
                let start = chunk * 8192;
                for (offset, yi) in rows.iter_mut().enumerate() {
                    *yi = self.row_dot(start + offset, x);
                }
            });
    }

    fn row_dot(&self, i: usize, x: &[f64]) -> f64 {
        let (s, e) = (self.row_ptr[i], self.row_ptr[i + 1]);
        let mut sum = 0.0;
        for k in s..e {
            sum += self.values[k] * x[self.col_idx[k]];
        }
        sum
    }

    /// Approximate heap footprint of the matrix storage [bytes].
    pub fn memory_bytes(&self) -> usize {
        (self.row_ptr.len() + self.col_idx.len() + self.diag_idx.len())
            * std::mem::size_of::<usize>()
            + self.values.len() * std::mem::size_of::<f64>()
    }
}

fn norm_par(a: &[f64], par: &ParallelContext, partials: &mut [f64]) -> f64 {
    dot_par(a, a, par, partials).sqrt()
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
    /// Incomplete Cholesky IC(0), lower triangle only.
    Ic0,
    /// Diagonal (Jacobi) scaling, retained for comparison.
    Jacobi,
    /// Aggregation algebraic multigrid (Phase 7): multi-level V-cycle
    /// with weighted-Jacobi smoothing and a direct coarse solve.
    /// Fully parallelisable, unlike the serial IC(0) triangular solves.
    Amg,
    /// Size-based automatic choice (Phase 7 default): IC(0) below
    /// [`AMG_AUTO_THRESHOLD`] cells, AMG at and above it. The
    /// threshold comes from the Phase 7 three-scale measurements
    /// (see `validation/phase7.json`).
    #[default]
    Auto,
}

/// Cell count at which [`PreconditionerKind::Auto`] switches from
/// IC(0) to AMG.
pub const AMG_AUTO_THRESHOLD: usize = 8_000;

impl PreconditionerKind {
    /// Resolve `Auto` for a system of size `n`; other kinds pass
    /// through unchanged.
    pub fn resolve(self, n: usize) -> Self {
        match self {
            Self::Auto if n >= AMG_AUTO_THRESHOLD => Self::Amg,
            Self::Auto => Self::Ic0,
            other => other,
        }
    }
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

    /// [`JacobiPreconditioner::solve`], row-parallel when `par`
    /// engages (bitwise identical result).
    pub fn solve_par(&self, r: &[f64], z: &mut [f64], par: &ParallelContext) {
        if par.enabled_for(r.len()) {
            z.par_iter_mut()
                .zip(r.par_iter())
                .zip(self.inv_diag.par_iter())
                .with_min_len(4096)
                .for_each(|((zi, &ri), &inv)| *zi = inv * ri);
        } else {
            self.solve(r, z);
        }
    }
}

/// One level of the aggregation AMG hierarchy.
#[derive(Debug, Clone)]
struct AmgLevel {
    /// Galerkin operator on this level (level 0 is the finest matrix,
    /// copied at build time so the hierarchy can be reused while the
    /// solver's pressure matrix drifts slowly between outer
    /// iterations).
    a: CsrMatrix,
    /// Smoothed-aggregation prolongation to the next level (empty on
    /// the coarsest level).
    transfer: Transfer,
    /// Inverse diagonal for weighted-Jacobi smoothing.
    inv_diag: Vec<f64>,
    /// Work vectors: correction, residual, smoothing temporary, A*x.
    x: Vec<f64>,
    r: Vec<f64>,
    tmp: Vec<f64>,
    ax: Vec<f64>,
}

/// Aggregation algebraic multigrid preconditioner for the SPD pressure
/// Poisson system (Phase 7).
///
/// Construction: greedy aggregation over strong connections
/// (`|a_ij| >= 0.1 sqrt(a_ii a_jj)`), aggregates capped at 9 rows,
/// smoothed-aggregation prolongation
/// `P = (I - omega D^-1 A) P_tentative` with
/// `omega = 4 / (3 rho(D^-1 A))` (rho by power iteration), Galerkin
/// coarse operators `A_c = P^T A P`, levels until at most 200 rows
/// or 10 levels. The V-cycle uses one pre- and one post-weighted-
/// Jacobi smoothing sweep (omega = 0.8) and a dense Cholesky
/// direct solve on the coarsest level, so the preconditioner is symmetric positive
/// definite and legal inside PCG. Every operation (SpMV, Jacobi,
/// restriction, prolongation) is row-parallel under rayon, unlike the
/// inherently serial IC(0) forward/back substitution.
///
/// Build cost is O(nnz) per level and the hierarchy is meant to be
/// **reused** across many outer iterations: the pressure matrix only
/// drifts through the Rhie-Chow `d_cell` coefficients, so the solver
/// rebuilds it periodically (see `simple.rs`) rather than every
/// pressure solve. [`AmgPreconditioner::memory_bytes`] reports the
/// hierarchy footprint honestly.
#[derive(Debug, Clone)]
pub struct AmgPreconditioner {
    levels: Vec<AmgLevel>,
    /// Dense Cholesky factor (row-major lower) of the coarsest level.
    coarse_factor: Vec<f64>,
    coarse_n: usize,
}

const AMG_MAX_AGGREGATE: usize = 9;
const AMG_COARSEST: usize = 200;
const AMG_MAX_LEVELS: usize = 10;
const AMG_SMOOTH_OMEGA: f64 = 0.8;
const AMG_SMOOTH_SWEEPS: usize = 1;
/// Drop prolongation entries below this fraction of the row maximum
/// (controls coarse-operator densification on triangular meshes).
const AMG_P_DROP: f64 = 0.01;
/// Drop coarse-operator off-diagonals below this fraction of
/// `sqrt(a_ii a_jj)` (symmetric criterion, keeps A_c symmetric).
const AMG_AC_DROP: f64 = 0.005;

impl AmgPreconditioner {
    /// Build the hierarchy from the SPD matrix `a`.
    pub fn new(a: &CsrMatrix) -> CoreResult<Self> {
        let mut levels: Vec<AmgLevel> = Vec::new();
        let mut current = a.clone();
        loop {
            let n = current.size();
            let inv_diag = inverse_diagonal(&current)?;
            let last = n <= AMG_COARSEST || levels.len() + 1 >= AMG_MAX_LEVELS;
            if last {
                levels.push(AmgLevel {
                    x: vec![0.0; n],
                    r: vec![0.0; n],
                    tmp: vec![0.0; n],
                    ax: vec![0.0; n],
                    a: current,
                    transfer: Transfer::empty(),
                    inv_diag,
                });
                break;
            }
            let (agg, members) = aggregate(&current);
            let n_coarse = members.len();
            drop(members);
            if n_coarse as f64 > 0.85 * n as f64 && n <= 4 * AMG_COARSEST {
                // Aggregation barely coarsens and the level is small
                // enough for the dense coarse solve: stop here.
                levels.push(AmgLevel {
                    x: vec![0.0; n],
                    r: vec![0.0; n],
                    tmp: vec![0.0; n],
                    ax: vec![0.0; n],
                    a: current,
                    transfer: Transfer::empty(),
                    inv_diag,
                });
                break;
            }
            let (transfer, coarse) = smoothed_transfer(&current, &agg, n_coarse)?;
            levels.push(AmgLevel {
                x: vec![0.0; n],
                r: vec![0.0; n],
                tmp: vec![0.0; n],
                ax: vec![0.0; n],
                a: current,
                transfer,
                inv_diag,
            });
            current = coarse;
        }
        let coarse_n = levels.last().map(|l| l.a.size()).unwrap_or(0);
        let coarse_factor = match levels.last() {
            Some(level) => dense_cholesky(&level.a)?,
            None => Vec::new(),
        };
        Ok(Self {
            levels,
            coarse_factor,
            coarse_n,
        })
    }

    /// Number of levels in the hierarchy (1 = direct solve only).
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// Rows per level, finest first.
    pub fn level_sizes(&self) -> Vec<usize> {
        self.levels.iter().map(|l| l.a.size()).collect()
    }

    /// Approximate heap footprint of the whole hierarchy [bytes].
    pub fn memory_bytes(&self) -> usize {
        let mut bytes = self.coarse_factor.len() * 8;
        for level in &self.levels {
            bytes += level.a.memory_bytes();
            bytes += level.transfer.memory_bytes();
            bytes += (level.inv_diag.len()
                + level.x.len()
                + level.r.len()
                + level.tmp.len()
                + level.ax.len())
                * 8;
        }
        bytes
    }

    /// Apply one V-cycle: `z ~= A^{-1} r` (zero initial guess).
    pub fn solve(&mut self, r: &[f64], z: &mut [f64], par: &ParallelContext) {
        if self.levels.is_empty() {
            z.copy_from_slice(r);
            return;
        }
        self.levels[0].r.copy_from_slice(r);
        for value in self.levels[0].x.iter_mut() {
            *value = 0.0;
        }
        self.vcycle(0, par);
        z.copy_from_slice(&self.levels[0].x);
    }

    fn vcycle(&mut self, level: usize, par: &ParallelContext) {
        if level + 1 == self.levels.len() {
            self.coarse_solve();
            return;
        }
        self.smooth(level, par);
        // Residual r - A x on this level, restricted to the coarse rhs.
        {
            let lvl = &mut self.levels[level];
            std::mem::swap(&mut lvl.x, &mut lvl.ax);
            lvl.a.matvec_par(&lvl.ax, &mut lvl.x, par);
            std::mem::swap(&mut lvl.x, &mut lvl.ax);
            // ax now holds A x; tmp becomes the residual r - A x.
            for i in 0..lvl.r.len() {
                lvl.tmp[i] = lvl.r[i] - lvl.ax[i];
            }
        }
        {
            let (fine, coarse) = self.levels.split_at_mut(level + 1);
            let fine = &fine[level];
            let coarse = &mut coarse[0];
            fine.transfer.restrict(&fine.tmp, &mut coarse.r, par);
            for value in coarse.x.iter_mut() {
                *value = 0.0;
            }
        }
        self.vcycle(level + 1, par);
        // Prolongate and add the coarse correction.
        {
            let (fine, coarse) = self.levels.split_at_mut(level + 1);
            let coarse_x = &coarse[0].x;
            let fine = &mut fine[level];
            fine.transfer.prolong_add(coarse_x, &mut fine.x, par);
        }
        self.smooth(level, par);
    }

    /// Weighted-Jacobi smoothing sweeps on `level` (symmetric: the
    /// same sweeps run before and after the coarse correction).
    fn smooth(&mut self, level: usize, par: &ParallelContext) {
        // Fused weighted-Jacobi sweep: each row computes (A x)_i from
        // the old iterate and writes the new iterate in the same pass
        // (one memory sweep instead of matvec + update).
        for _ in 0..AMG_SMOOTH_SWEEPS {
            let lvl = &mut self.levels[level];
            let a = &lvl.a;
            let x_old = &lvl.x;
            let r = &lvl.r;
            let inv_diag = &lvl.inv_diag;
            if par.enabled_for(lvl.tmp.len()) {
                lvl.tmp
                    .par_chunks_mut(8192)
                    .enumerate()
                    .for_each(|(chunk, rows)| {
                        let start = chunk * 8192;
                        for (offset, out) in rows.iter_mut().enumerate() {
                            let i = start + offset;
                            *out = x_old[i]
                                + AMG_SMOOTH_OMEGA * inv_diag[i] * (r[i] - a.row_dot(i, x_old));
                        }
                    });
            } else {
                for i in 0..lvl.tmp.len() {
                    lvl.tmp[i] =
                        x_old[i] + AMG_SMOOTH_OMEGA * inv_diag[i] * (r[i] - a.row_dot(i, x_old));
                }
            }
            std::mem::swap(&mut lvl.x, &mut lvl.tmp);
        }
    }

    fn coarse_solve(&mut self) {
        let n = self.coarse_n;
        let level = match self.levels.last_mut() {
            Some(level) => level,
            None => return,
        };
        // Forward substitution L y = r into x, then L^T x = y.
        for i in 0..n {
            let mut sum = level.r[i];
            for j in 0..i {
                sum -= self.coarse_factor[i * n + j] * level.x[j];
            }
            level.x[i] = sum / self.coarse_factor[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = level.x[i];
            for j in (i + 1)..n {
                sum -= self.coarse_factor[j * n + i] * level.x[j];
            }
            level.x[i] = sum / self.coarse_factor[i * n + i];
        }
    }
}

fn inverse_diagonal(a: &CsrMatrix) -> CoreResult<Vec<f64>> {
    let mut inv = Vec::with_capacity(a.size());
    for i in 0..a.size() {
        let d = a.diag(i);
        if d == 0.0 || !d.is_finite() {
            return Err(CoreError::Numerical(format!(
                "AMG: zero/non-finite diagonal at row {i}"
            )));
        }
        inv.push(1.0 / d);
    }
    Ok(inv)
}

/// Greedy aggregation over strong connections. Returns the aggregate
/// index per row and the member list per aggregate.
fn aggregate(a: &CsrMatrix) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = a.size();
    let mut agg = vec![usize::MAX; n];
    let mut members: Vec<Vec<usize>> = Vec::new();
    let strong = |i: usize, j: usize, value: f64| -> bool {
        i != j && value.abs() >= 0.1 * (a.diag(i).abs() * a.diag(j).abs()).sqrt()
    };
    for seed in 0..n {
        if agg[seed] != usize::MAX {
            continue;
        }
        let id = members.len();
        let mut group = vec![seed];
        agg[seed] = id;
        // Grow by strong neighbours (two rings) up to the size cap.
        let mut frontier = vec![seed];
        for _ring in 0..2 {
            let mut next = Vec::new();
            for &i in &frontier {
                let (cols, values) = a.row(i);
                for (&j, &value) in cols.iter().zip(values.iter()) {
                    if agg[j] == usize::MAX && strong(i, j, value) {
                        agg[j] = id;
                        group.push(j);
                        next.push(j);
                        if group.len() >= AMG_MAX_AGGREGATE {
                            break;
                        }
                    }
                }
                if group.len() >= AMG_MAX_AGGREGATE {
                    break;
                }
            }
            frontier = next;
            if group.len() >= AMG_MAX_AGGREGATE || frontier.is_empty() {
                break;
            }
        }
        members.push(group);
    }
    (agg, members)
}

/// Smoothed-aggregation transfer operator between two AMG levels:
/// prolongation `P` in CSR (fine rows x coarse columns) plus its
/// transpose in CSR for restriction `r_c = P^T r_f`. Both directions
/// are row-parallel gathers, hence deterministic.
#[derive(Debug, Clone, Default)]
struct Transfer {
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    t_row_ptr: Vec<usize>,
    t_col_idx: Vec<usize>,
    t_values: Vec<f64>,
}

impl Transfer {
    fn empty() -> Self {
        Self::default()
    }

    fn memory_bytes(&self) -> usize {
        (self.row_ptr.len() + self.col_idx.len() + self.t_row_ptr.len() + self.t_col_idx.len())
            * std::mem::size_of::<usize>()
            + (self.values.len() + self.t_values.len()) * 8
    }

    /// `x_fine += P x_coarse`.
    fn prolong_add(&self, coarse_x: &[f64], fine_x: &mut [f64], par: &ParallelContext) {
        let eval = |i: usize| -> f64 {
            let mut sum = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += self.values[k] * coarse_x[self.col_idx[k]];
            }
            sum
        };
        if par.enabled_for(fine_x.len()) {
            fine_x
                .par_chunks_mut(8192)
                .enumerate()
                .for_each(|(chunk, rows)| {
                    let start = chunk * 8192;
                    for (offset, xi) in rows.iter_mut().enumerate() {
                        *xi += eval(start + offset);
                    }
                });
        } else {
            for (i, xi) in fine_x.iter_mut().enumerate() {
                *xi += eval(i);
            }
        }
    }

    /// `r_coarse = P^T r_fine`.
    fn restrict(&self, fine_r: &[f64], coarse_r: &mut [f64], par: &ParallelContext) {
        let eval = |c: usize| -> f64 {
            let mut sum = 0.0;
            for k in self.t_row_ptr[c]..self.t_row_ptr[c + 1] {
                sum += self.t_values[k] * fine_r[self.t_col_idx[k]];
            }
            sum
        };
        if par.enabled_for(fine_r.len()) {
            coarse_r
                .par_chunks_mut(4096)
                .enumerate()
                .for_each(|(chunk, rows)| {
                    let start = chunk * 4096;
                    for (offset, rc) in rows.iter_mut().enumerate() {
                        *rc = eval(start + offset);
                    }
                });
        } else {
            for (c, rc) in coarse_r.iter_mut().enumerate() {
                *rc = eval(c);
            }
        }
    }
}

/// Combine `(column, value)` pairs into a sorted sparse row, dropping
/// exact zeros. Build-time helper (allocation is fine here).
fn combine_row(mut pairs: Vec<(usize, f64)>) -> Vec<(usize, f64)> {
    pairs.sort_unstable_by_key(|&(col, _)| col);
    let mut row: Vec<(usize, f64)> = Vec::with_capacity(pairs.len());
    for (col, value) in pairs {
        match row.last_mut() {
            Some((last_col, last_value)) if *last_col == col => *last_value += value,
            _ => row.push((col, value)),
        }
    }
    row.retain(|&(_, value)| value != 0.0);
    row
}

/// Estimate `rho(D^-1 A)` by deterministic power iteration.
fn spectral_radius_dinv_a(a: &CsrMatrix, inv_diag: &[f64]) -> f64 {
    let n = a.size();
    let mut x: Vec<f64> = (0..n)
        .map(|i| ((i.wrapping_mul(2654435761) % 1000) as f64) / 500.0 - 1.0)
        .collect();
    let mut y = vec![0.0; n];
    let mut rho = 1.0;
    for _ in 0..12 {
        a.matvec(&x, &mut y);
        for i in 0..n {
            y[i] *= inv_diag[i];
        }
        let norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return 2.0;
        }
        rho = norm / x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        for i in 0..n {
            x[i] = y[i] / norm;
        }
    }
    rho
}

/// Build the smoothed prolongation `P = (I - omega D^-1 A) P_t`
/// (`P_t` piecewise constant over aggregates) and the Galerkin
/// coarse operator `A_c = P^T A P`.
fn smoothed_transfer(
    a: &CsrMatrix,
    agg: &[usize],
    n_coarse: usize,
) -> CoreResult<(Transfer, CsrMatrix)> {
    let n = a.size();
    let inv_diag = inverse_diagonal(a)?;
    let rho = spectral_radius_dinv_a(a, &inv_diag);
    let omega = (4.0 / (3.0 * rho.max(1e-12))).clamp(0.3, 1.0);
    // P rows.
    let mut p_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut pairs = vec![(agg[i], 1.0)];
        let (cols, values) = a.row(i);
        for (&j, &value) in cols.iter().zip(values.iter()) {
            pairs.push((agg[j], -omega * inv_diag[i] * value));
        }
        let mut row = combine_row(pairs);
        let max_abs = row.iter().map(|&(_, v)| v.abs()).fold(0.0, f64::max);
        row.retain(|&(_, v)| v.abs() >= AMG_P_DROP * max_abs);
        p_rows.push(row);
    }
    // AP = A * P (sparse rows).
    let mut ap_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut pairs = Vec::new();
        let (cols, values) = a.row(i);
        for (&j, &value) in cols.iter().zip(values.iter()) {
            for &(col, p_value) in &p_rows[j] {
                pairs.push((col, value * p_value));
            }
        }
        ap_rows.push(combine_row(pairs));
    }
    // Transpose lists: coarse -> [(fine, P weight)].
    let mut transpose: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_coarse];
    for (i, row) in p_rows.iter().enumerate() {
        for &(col, value) in row {
            transpose[col].push((i, value));
        }
    }
    // A_c = P^T * AP.
    let mut ac_columns: Vec<Vec<usize>> = Vec::with_capacity(n_coarse);
    let mut ac_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n_coarse);
    for group in &transpose {
        let mut pairs = Vec::new();
        for &(i, weight) in group {
            for &(col, value) in &ap_rows[i] {
                pairs.push((col, weight * value));
            }
        }
        let row = combine_row(pairs);
        ac_columns.push(row.iter().map(|&(col, _)| col).collect());
        ac_rows.push(row);
    }
    // Symmetric dropping of small coarse off-diagonals.
    let ac_diag: Vec<f64> = ac_rows
        .iter()
        .enumerate()
        .map(|(c, row)| {
            row.iter()
                .find(|&&(col, _)| col == c)
                .map(|&(_, v)| v)
                .unwrap_or(0.0)
        })
        .collect();
    for (c, row) in ac_rows.iter_mut().enumerate() {
        row.retain(|&(col, value)| {
            col == c || value.abs() >= AMG_AC_DROP * (ac_diag[c].abs() * ac_diag[col].abs()).sqrt()
        });
    }
    for (c, row) in ac_rows.iter().enumerate() {
        ac_columns[c] = row.iter().map(|&(col, _)| col).collect();
    }
    for (c, cols) in ac_columns.iter_mut().enumerate() {
        if !cols.contains(&c) {
            cols.push(c);
        }
    }
    let mut coarse = CsrMatrix::from_row_columns(&ac_columns)?;
    for (c, row) in ac_rows.iter().enumerate() {
        for &(col, value) in row {
            coarse.add(c, col, value)?;
        }
    }
    // Repair any (near-)zero coarse diagonal: smoothed aggregates on
    // strongly graded triangular meshes can produce a Galerkin
    // diagonal that cancels to ~0. This only affects the
    // preconditioner, never the fine operator.
    for c in 0..n_coarse {
        let max_abs = {
            let (_, values) = coarse.row(c);
            values.iter().map(|v| v.abs()).fold(0.0, f64::max)
        };
        let diag = coarse.diag(c);
        if diag.partial_cmp(&(1e-12 * max_abs)) != Some(std::cmp::Ordering::Greater) {
            let replacement = if max_abs > 0.0 { max_abs } else { 1.0 };
            let pos = coarse.diag_pos(c);
            coarse.set_at(pos, replacement);
        }
    }
    // Flatten P and P^T.
    let mut transfer = Transfer {
        row_ptr: Vec::with_capacity(n + 1),
        t_row_ptr: Vec::with_capacity(n_coarse + 1),
        ..Transfer::default()
    };
    transfer.row_ptr.push(0);
    for row in &p_rows {
        for &(col, value) in row {
            transfer.col_idx.push(col);
            transfer.values.push(value);
        }
        transfer.row_ptr.push(transfer.col_idx.len());
    }
    transfer.t_row_ptr.push(0);
    for row in &transpose {
        for &(i, value) in row {
            transfer.t_col_idx.push(i);
            transfer.t_values.push(value);
        }
        transfer.t_row_ptr.push(transfer.t_col_idx.len());
    }
    Ok((transfer, coarse))
}

/// Dense Cholesky factor (row-major lower triangle) of a small SPD
/// CSR matrix, with the same diagonal-shift fallback as IC(0).
fn dense_cholesky(a: &CsrMatrix) -> CoreResult<Vec<f64>> {
    let n = a.size();
    let mut shift = 0.0_f64;
    for _attempt in 0..12 {
        let mut factor = vec![0.0; n * n];
        for i in 0..n {
            let (cols, values) = a.row(i);
            for (&j, &value) in cols.iter().zip(values.iter()) {
                factor[i * n + j] = value;
            }
            factor[i * n + i] += shift * a.diag(i).abs();
        }
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = factor[i * n + j];
                for k in 0..j {
                    sum -= factor[i * n + k] * factor[j * n + k];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    factor[i * n + j] = sum.sqrt();
                } else {
                    factor[i * n + j] = sum / factor[j * n + j];
                }
            }
            if !ok {
                break;
            }
            for j in (i + 1)..n {
                factor[i * n + j] = 0.0;
            }
        }
        if ok {
            return Ok(factor);
        }
        shift = if shift == 0.0 { 1.0e-4 } else { shift * 10.0 };
    }
    Err(CoreError::Numerical(
        "AMG coarse Cholesky failed after diagonal shifts".to_owned(),
    ))
}

/// Pre-allocated workspace for PCG.
#[derive(Debug, Clone)]
pub struct PcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    partials: Vec<f64>,
}

impl PcgWorkspace {
    /// Allocate for size `n`.
    pub fn new(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
            partials: vec![0.0; reduction_partials(n)],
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
    apply_precond: F,
) -> CoreResult<LinearSolveReport>
where
    F: FnMut(&[f64], &mut [f64]),
{
    pcg_par(
        a,
        b,
        x,
        rel_tol,
        max_iter,
        ws,
        &ParallelContext::serial(),
        apply_precond,
    )
}

/// [`pcg`] with rayon-parallel SpMV, dot products and vector updates
/// (Phase 7). Deterministic fixed-chunk reductions; element updates
/// are bitwise identical to the serial path.
#[allow(clippy::too_many_arguments)]
pub fn pcg_par<F>(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    par: &ParallelContext,
    mut apply_precond: F,
) -> CoreResult<LinearSolveReport>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = a.size();
    a.matvec_par(x, &mut ws.ap, par);
    if par.enabled_for(n) {
        ws.r.par_iter_mut()
            .zip(b.par_iter())
            .zip(ws.ap.par_iter())
            .with_min_len(4096)
            .for_each(|((ri, &bi), &api)| *ri = bi - api);
    } else {
        for i in 0..n {
            ws.r[i] = b[i] - ws.ap[i];
        }
    }
    let r0 = norm_par(&ws.r, par, &mut ws.partials);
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
    let mut rz = dot_par(&ws.r, &ws.z, par, &mut ws.partials);
    if rz <= 0.0 || rz.is_nan() {
        return Err(CoreError::Numerical(
            "PCG breakdown: r^T z <= 0 (preconditioner not SPD?)".to_owned(),
        ));
    }
    let target = rel_tol * r0;
    let mut iterations = 0;
    let mut r_norm = r0;
    while iterations < max_iter {
        a.matvec_par(&ws.p, &mut ws.ap, par);
        let pap = dot_par(&ws.p, &ws.ap, par, &mut ws.partials);
        if pap <= 0.0 || pap.is_nan() {
            return Err(CoreError::Numerical(
                "PCG breakdown: p^T A p <= 0 (matrix not SPD)".to_owned(),
            ));
        }
        let alpha = rz / pap;
        if par.enabled_for(n) {
            x.par_iter_mut()
                .zip(ws.p.par_iter())
                .with_min_len(4096)
                .for_each(|(xi, &pi)| *xi += alpha * pi);
            ws.r.par_iter_mut()
                .zip(ws.ap.par_iter())
                .with_min_len(4096)
                .for_each(|(ri, &api)| *ri -= alpha * api);
        } else {
            for i in 0..n {
                x[i] += alpha * ws.p[i];
                ws.r[i] -= alpha * ws.ap[i];
            }
        }
        iterations += 1;
        r_norm = norm_par(&ws.r, par, &mut ws.partials);
        if r_norm <= target {
            break;
        }
        apply_precond(&ws.r, &mut ws.z);
        let rz_new = dot_par(&ws.r, &ws.z, par, &mut ws.partials);
        if rz_new <= 0.0 || rz_new.is_nan() {
            return Err(CoreError::Numerical(
                "PCG breakdown: r^T z <= 0 (preconditioner not SPD?)".to_owned(),
            ));
        }
        let beta = rz_new / rz;
        if par.enabled_for(n) {
            ws.p.par_iter_mut()
                .zip(ws.z.par_iter())
                .with_min_len(4096)
                .for_each(|(pi, &zi)| *pi = zi + beta * *pi);
        } else {
            for i in 0..n {
                ws.p[i] = ws.z[i] + beta * ws.p[i];
            }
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
    partials: Vec<f64>,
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
            partials: vec![0.0; reduction_partials(n)],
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
    bicgstab_par(
        a,
        b,
        x,
        rel_tol,
        max_iter,
        ws,
        jacobi,
        &ParallelContext::serial(),
    )
}

/// [`bicgstab`] with rayon-parallel SpMV and reductions (Phase 7).
#[allow(clippy::too_many_arguments)]
pub fn bicgstab_par(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_iter: usize,
    ws: &mut BicgstabWorkspace,
    jacobi: &JacobiPreconditioner,
    par: &ParallelContext,
) -> CoreResult<LinearSolveReport> {
    let n = a.size();
    a.matvec_par(x, &mut ws.v, par);
    for i in 0..n {
        ws.r[i] = b[i] - ws.v[i];
        ws.r_hat[i] = ws.r[i];
        ws.p[i] = 0.0;
        ws.v[i] = 0.0;
    }
    let r0 = norm_par(&ws.r, par, &mut ws.partials);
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
        let rho = dot_par(&ws.r_hat, &ws.r, par, &mut ws.partials);
        if rho == 0.0 || omega == 0.0 {
            return Err(CoreError::Numerical(
                "BiCGSTAB breakdown: rho or omega is zero".to_owned(),
            ));
        }
        let beta = (rho / rho_old) * (alpha / omega);
        if par.enabled_for(n) {
            ws.p.par_chunks_mut(8192)
                .zip(ws.r.par_chunks(8192))
                .zip(ws.v.par_chunks(8192))
                .for_each(|((p_chunk, r_chunk), v_chunk)| {
                    for i in 0..p_chunk.len() {
                        p_chunk[i] = r_chunk[i] + beta * (p_chunk[i] - omega * v_chunk[i]);
                    }
                });
        } else {
            for i in 0..n {
                ws.p[i] = ws.r[i] + beta * (ws.p[i] - omega * ws.v[i]);
            }
        }
        jacobi.solve_par(&ws.p, &mut ws.y, par);
        a.matvec_par(&ws.y, &mut ws.v, par);
        let rhat_v = dot_par(&ws.r_hat, &ws.v, par, &mut ws.partials);
        if rhat_v == 0.0 {
            return Err(CoreError::Numerical(
                "BiCGSTAB breakdown: r_hat^T v is zero".to_owned(),
            ));
        }
        alpha = rho / rhat_v;
        if par.enabled_for(n) {
            ws.s.par_chunks_mut(8192)
                .zip(ws.r.par_chunks(8192))
                .zip(ws.v.par_chunks(8192))
                .for_each(|((s_chunk, r_chunk), v_chunk)| {
                    for i in 0..s_chunk.len() {
                        s_chunk[i] = r_chunk[i] - alpha * v_chunk[i];
                    }
                });
        } else {
            for i in 0..n {
                ws.s[i] = ws.r[i] - alpha * ws.v[i];
            }
        }
        r_norm = norm_par(&ws.s, par, &mut ws.partials);
        iterations += 1;
        if r_norm <= target {
            for i in 0..n {
                x[i] += alpha * ws.y[i];
                ws.r[i] = ws.s[i];
            }
            break;
        }
        jacobi.solve_par(&ws.s, &mut ws.z, par);
        a.matvec_par(&ws.z, &mut ws.t, par);
        let tt = dot_par(&ws.t, &ws.t, par, &mut ws.partials);
        if tt == 0.0 {
            return Err(CoreError::Numerical(
                "BiCGSTAB breakdown: t^T t is zero".to_owned(),
            ));
        }
        omega = dot_par(&ws.t, &ws.s, par, &mut ws.partials) / tt;
        if par.enabled_for(n) {
            x.par_chunks_mut(8192)
                .zip(ws.r.par_chunks_mut(8192))
                .zip(ws.y.par_chunks(8192))
                .zip(ws.z.par_chunks(8192))
                .zip(ws.s.par_chunks(8192))
                .zip(ws.t.par_chunks(8192))
                .for_each(|(((((x_c, r_c), y_c), z_c), s_c), t_c)| {
                    for i in 0..x_c.len() {
                        x_c[i] += alpha * y_c[i] + omega * z_c[i];
                        r_c[i] = s_c[i] - omega * t_c[i];
                    }
                });
        } else {
            for i in 0..n {
                x[i] += alpha * ws.y[i] + omega * ws.z[i];
                ws.r[i] = ws.s[i] - omega * ws.t[i];
            }
        }
        r_norm = norm_par(&ws.r, par, &mut ws.partials);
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
    use crate::parallel::dot;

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
    #[test]
    fn amg_hierarchy_and_pcg_beat_jacobi() -> CoreResult<()> {
        let a = poisson_2d(64, 64)?;
        let n = a.size();
        let b = vec![1.0; n];
        let mut amg = AmgPreconditioner::new(&a)?;
        assert!(amg.n_levels() >= 3, "levels {:?}", amg.level_sizes());
        let sizes = amg.level_sizes();
        assert_eq!(sizes[0], n);
        assert!(*sizes.last().unwrap_or(&0) <= AMG_COARSEST);
        assert!(amg.memory_bytes() > 0);
        let mut ws = PcgWorkspace::new(n);
        let mut x = vec![0.0; n];
        let par = ParallelContext::serial();
        let rep_amg = pcg_par(&a, &b, &mut x, 1.0e-10, 1000, &mut ws, &par, |r, z| {
            amg.solve(r, z, &par)
        })?;
        assert!(rep_amg.converged);
        let mut jac = JacobiPreconditioner::new(n);
        jac.factorize(&a)?;
        let mut x2 = vec![0.0; n];
        let rep_jac = pcg(&a, &b, &mut x2, 1.0e-10, 1000, &mut ws, |r, z| {
            jac.solve(r, z)
        })?;
        assert!(rep_jac.converged);
        assert!(
            rep_amg.iterations * 2 < rep_jac.iterations,
            "AMG {} should strongly beat Jacobi {}",
            rep_amg.iterations,
            rep_jac.iterations
        );
        for i in 0..n {
            assert!((x[i] - x2[i]).abs() < 1.0e-6);
        }
        Ok(())
    }

    #[test]
    fn amg_apply_is_symmetric_positive() -> CoreResult<()> {
        let a = poisson_2d(32, 32)?;
        let n = a.size();
        let mut amg = AmgPreconditioner::new(&a)?;
        let par = ParallelContext::serial();
        let r: Vec<f64> = (0..n).map(|i| ((i * 37 % 11) as f64) - 5.0).collect();
        let s: Vec<f64> = (0..n).map(|i| ((i * 53 % 7) as f64) - 3.0).collect();
        let mut zr = vec![0.0; n];
        let mut zs = vec![0.0; n];
        amg.solve(&r, &mut zr, &par);
        amg.solve(&s, &mut zs, &par);
        assert!(dot(&r, &zr) > 0.0);
        let scale = dot(&s, &zr).abs().max(1.0);
        assert!(
            (dot(&s, &zr) - dot(&r, &zs)).abs() < 1.0e-9 * scale,
            "AMG apply must be symmetric for PCG"
        );
        Ok(())
    }

    #[test]
    fn parallel_operators_match_serial() -> CoreResult<()> {
        // 128x128 = 16384 rows, above the parallel threshold.
        let a = poisson_2d(128, 128)?;
        let n = a.size();
        let x: Vec<f64> = (0..n).map(|i| ((i * 29 % 17) as f64) * 0.1 - 0.8).collect();
        let mut y_serial = vec![0.0; n];
        a.matvec(&x, &mut y_serial);
        let mut amg = AmgPreconditioner::new(&a)?;
        let mut z_serial = vec![0.0; n];
        amg.solve(&x, &mut z_serial, &ParallelContext::serial());
        crate::parallel::with_thread_pool(4, n, |par| {
            assert!(par.enabled_for(n));
            let mut y_par = vec![0.0; n];
            a.matvec_par(&x, &mut y_par, &par);
            // Row-parallel SpMV is bitwise identical to serial.
            assert_eq!(y_par, y_serial);
            let mut z_par = vec![0.0; n];
            amg.solve(&x, &mut z_par, &par);
            let max_diff = z_par
                .iter()
                .zip(z_serial.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(max_diff < 1.0e-12, "AMG par/serial diff {max_diff:e}");
            Ok(())
        })
    }

    #[test]
    fn preconditioner_auto_resolves_by_size() {
        assert_eq!(
            PreconditionerKind::Auto.resolve(AMG_AUTO_THRESHOLD - 1),
            PreconditionerKind::Ic0
        );
        assert_eq!(
            PreconditionerKind::Auto.resolve(AMG_AUTO_THRESHOLD),
            PreconditionerKind::Amg
        );
        assert_eq!(
            PreconditionerKind::Ic0.resolve(10 * AMG_AUTO_THRESHOLD),
            PreconditionerKind::Ic0
        );
    }
}
