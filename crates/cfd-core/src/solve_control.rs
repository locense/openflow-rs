//! Cancellation + progress contract between solvers and their drivers.
//!
//! The kernel stays zero-I/O: drivers (CLI, MCP runner) hand the solver a
//! [`SolveControl`]; the solver polls [`SolveControl::check_cancelled`] and
//! reports progress through the callback. No logging happens here.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::error::{CoreError, CoreResult};

/// A single progress report from a running solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveProgress {
    /// Outer iteration (steady) or time-step index (transient), 1-based.
    pub iteration: u64,
    /// Current normalised residual, when available.
    pub residual: Option<f64>,
    /// Completion fraction in `[0, 1]`, when it can be estimated.
    pub fraction: Option<f64>,
}

/// Progress callback supplied by the driver (e.g. MCP progress notifications).
pub type ProgressCallback = Arc<dyn Fn(SolveProgress) + Send + Sync>;

/// Shared cancellation token + optional progress callback.
///
/// Cloning shares the same underlying token, so a driver can cancel a solve
/// running on a background thread while read-only queries stay unblocked.
#[derive(Clone, Default)]
pub struct SolveControl {
    cancelled: Arc<AtomicBool>,
    on_progress: Option<ProgressCallback>,
}

impl SolveControl {
    /// Create a control with no progress callback.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a control that forwards progress to `callback`.
    pub fn with_progress(callback: ProgressCallback) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            on_progress: Some(callback),
        }
    }

    /// Request cancellation. Idempotent and safe from any thread.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Return [`CoreError::Cancelled`] if cancellation was requested.
    pub fn check_cancelled(&self) -> CoreResult<()> {
        if self.is_cancelled() {
            Err(CoreError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Report progress to the driver, if a callback was supplied.
    pub fn report_progress(&self, progress: SolveProgress) {
        if let Some(callback) = &self.on_progress {
            callback(progress);
        }
    }
}

impl std::fmt::Debug for SolveControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SolveControl")
            .field("cancelled", &self.is_cancelled())
            .field("has_progress_callback", &self.on_progress.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn cancellation_is_shared_across_clones() -> CoreResult<()> {
        let control = SolveControl::new();
        let clone = control.clone();
        clone.check_cancelled()?;
        control.cancel();
        assert!(clone.is_cancelled());
        assert!(matches!(clone.check_cancelled(), Err(CoreError::Cancelled)));
        Ok(())
    }

    #[test]
    fn progress_callback_receives_reports() {
        let seen = Arc::new(AtomicU64::new(0));
        let seen_in_callback = Arc::clone(&seen);
        let control = SolveControl::with_progress(Arc::new(move |progress| {
            seen_in_callback.store(progress.iteration, Ordering::SeqCst);
        }));
        control.report_progress(SolveProgress {
            iteration: 42,
            residual: Some(1.0e-6),
            fraction: Some(0.5),
        });
        assert_eq!(seen.load(Ordering::SeqCst), 42);
    }
}
