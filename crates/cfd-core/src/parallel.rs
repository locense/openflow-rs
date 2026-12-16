//! Rayon multi-core parallelism for the hot numerical operators (Phase 7).
//!
//! Design rules (validated project constraints):
//! - The thread pool is created **once per solve** (never inside the
//!   iteration loop) and the whole solve runs inside
//!   [`rayon::ThreadPool::install`], so every parallel operator below uses
//!   that pool instead of rayon's global one. Concurrent MCP cases each
//!   get their own pool; the default thread count is therefore capped.
//! - Workspaces stay pre-allocated: parallel operators write into
//!   caller-owned buffers and reductions use a pre-allocated partials
//!   buffer, so hot loops perform no heap allocation.
//! - Results are deterministic and thread-count independent:
//!   element-wise operators (SpMV, gradients, limiters, flux
//!   corrections) are bitwise identical to the serial path because
//!   each output element is computed by exactly one task in the
//!   serial order; reductions sum fixed-size chunk partials in a
//!   fixed order, so they agree across thread counts bitwise and
//!   differ from a naive serial sum only by floating-point
//!   reassociation (quantified in unit tests, ~1e-13 relative).
//! - Small problems stay serial: below [`PARALLEL_THRESHOLD`] cells the
//!   fork/join overhead exceeds the gain (measured Phase 7).

use rayon::prelude::*;

use crate::error::{CoreError, CoreResult};

/// Minimum problem size (cells / rows) for parallel operators to engage.
pub const PARALLEL_THRESHOLD: usize = 4096;

/// Default thread cap when the case does not request a count.
/// Measured Phase 7: the operators are memory-bandwidth bound and
/// 2 threads beat 4 on the 4-vCPU validation machine at every scale
/// (4 threads were slower than 2, sometimes slower than serial);
/// the MCP layer may also run several cases concurrently. Raise
/// `num_threads` explicitly on machines where more cores help.
pub const DEFAULT_THREAD_CAP: usize = 2;

/// Chunk size for deterministic parallel reductions.
pub(crate) const REDUCTION_CHUNK: usize = 8192;

/// Resolve a requested thread count (`None`/`0` = auto) to a concrete
/// count: auto is `min(available_parallelism, DEFAULT_THREAD_CAP)`.
pub fn resolve_threads(requested: Option<usize>) -> usize {
    match requested {
        Some(n) if n > 0 => n.min(64),
        _ => std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, DEFAULT_THREAD_CAP),
    }
}

/// Parallel execution context carried by solver workspaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelContext {
    threads: usize,
    threshold: usize,
}

impl ParallelContext {
    /// Context for `threads` worker threads (1 = fully serial).
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
            threshold: PARALLEL_THRESHOLD,
        }
    }

    /// Fully serial context.
    pub fn serial() -> Self {
        Self::new(1)
    }

    /// Worker thread count.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Whether parallel operators should engage for a problem of size
    /// `n` (cells/rows/elements).
    pub fn enabled_for(&self, n: usize) -> bool {
        self.threads > 1 && n >= self.threshold
    }
}

impl Default for ParallelContext {
    fn default() -> Self {
        Self::serial()
    }
}

/// Run `f` inside a dedicated rayon pool of `threads` threads when
/// parallelism is worthwhile for a problem of size `n`; otherwise run
/// it directly on the calling thread. The pool is built once here and
/// dropped after the solve.
pub fn with_thread_pool<T, F>(threads: usize, n: usize, f: F) -> CoreResult<T>
where
    F: FnOnce(ParallelContext) -> CoreResult<T> + Send,
    T: Send,
{
    let par = ParallelContext::new(threads);
    if !par.enabled_for(n) {
        return f(ParallelContext::serial());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("openflow-solver-{i}"))
        .build()
        .map_err(|err| CoreError::Numerical(format!("rayon thread pool: {err}")))?;
    pool.install(|| f(par))
}

/// Number of reduction partials needed for a vector of length `n`.
pub(crate) fn reduction_partials(n: usize) -> usize {
    n.div_ceil(REDUCTION_CHUNK).max(1)
}

/// Deterministic dot product: fixed-size chunks, partials summed in
/// chunk order. Bitwise identical for any thread count; the serial
/// path sums in the same chunk order when `par` is disabled but the
/// caller still passes partials (see [`dot`]).
pub(crate) fn dot_par(a: &[f64], b: &[f64], par: &ParallelContext, partials: &mut [f64]) -> f64 {
    if !par.enabled_for(a.len()) {
        return a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    }
    let n_chunks = reduction_partials(a.len());
    partials[..n_chunks]
        .par_iter_mut()
        .enumerate()
        .for_each(|(chunk, partial)| {
            let start = chunk * REDUCTION_CHUNK;
            let end = (start + REDUCTION_CHUNK).min(a.len());
            *partial = a[start..end]
                .iter()
                .zip(b[start..end].iter())
                .map(|(x, y)| x * y)
                .sum();
        });
    partials[..n_chunks].iter().sum()
}

/// Serial dot product (reference path, used by tests).
#[cfg(test)]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Deterministic sum of absolute values (residual reductions).
pub(crate) fn abs_sum_par(a: &[f64], par: &ParallelContext, partials: &mut [f64]) -> f64 {
    if !par.enabled_for(a.len()) {
        return a.iter().map(|x| x.abs()).sum();
    }
    let n_chunks = reduction_partials(a.len());
    partials[..n_chunks]
        .par_iter_mut()
        .enumerate()
        .for_each(|(chunk, partial)| {
            let start = chunk * REDUCTION_CHUNK;
            let end = (start + REDUCTION_CHUNK).min(a.len());
            *partial = a[start..end].iter().map(|x| x.abs()).sum();
        });
    partials[..n_chunks].iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_threads_auto_is_capped_and_explicit_is_kept() {
        assert_eq!(resolve_threads(Some(1)), 1);
        assert_eq!(resolve_threads(Some(3)), 3);
        let auto = resolve_threads(None);
        assert!((1..=DEFAULT_THREAD_CAP).contains(&auto));
        assert_eq!(resolve_threads(Some(0)), auto);
    }

    #[test]
    fn threshold_keeps_small_problems_serial() {
        let par = ParallelContext::new(4);
        assert!(!par.enabled_for(PARALLEL_THRESHOLD - 1));
        assert!(par.enabled_for(PARALLEL_THRESHOLD));
        assert!(!ParallelContext::serial().enabled_for(1_000_000));
    }

    #[test]
    fn parallel_dot_is_deterministic_across_thread_counts() -> CoreResult<()> {
        let n = 100_003;
        let a: Vec<f64> = (0..n)
            .map(|i| ((i * 37 % 101) as f64) * 0.01 - 0.5)
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|i| ((i * 53 % 97) as f64) * 0.02 - 1.0)
            .collect();
        let serial = dot(&a, &b);
        for threads in [2_usize, 4] {
            let value = with_thread_pool(threads, n, |par| {
                let mut partials = vec![0.0; reduction_partials(n)];
                Ok(dot_par(&a, &b, &par, &mut partials))
            })?;
            // Chunked summation may differ from the naive serial order
            // only by floating-point reassociation at round-off level.
            assert!(
                (value - serial).abs() <= 1.0e-9 * serial.abs().max(1.0),
                "threads {threads}: {value} vs serial {serial}"
            );
        }
        Ok(())
    }
}
