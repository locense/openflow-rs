//! Background solve execution: `spawn_blocking` + cancellation + timeout.
//!
//! Solvers run off the async runtime so read-only MCP queries never block.
//! On timeout the shared [`SolveControl`] token is cancelled before the
//! structured [`McpError::Timeout`] is returned. Progress notifications
//! (`notifications/progress`) are wired to the callback in Phase 3.

use std::time::Duration;

use cfd_core::SolveControl;

use crate::{McpError, McpResult};

/// Default per-solve timeout when the client does not specify one [s].
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 1800;

/// Run a blocking solve closure on a background thread with timeout +
/// cooperative cancellation through `control`.
pub async fn run_blocking<T, F>(
    control: SolveControl,
    timeout_seconds: u64,
    solve: F,
) -> McpResult<T>
where
    T: Send + 'static,
    F: FnOnce(&SolveControl) -> McpResult<T> + Send + 'static,
{
    if timeout_seconds == 0 {
        return Err(McpError::InvalidConfig(
            "timeout_seconds must be > 0".to_owned(),
        ));
    }
    let task_control = control.clone();
    let handle = tokio::task::spawn_blocking(move || solve(&task_control));
    match tokio::time::timeout(Duration::from_secs(timeout_seconds), handle).await {
        Ok(Ok(result)) => result,
        Ok(Err(join_error)) => Err(McpError::TaskFailed(join_error.to_string())),
        Err(_elapsed) => {
            control.cancel();
            Err(McpError::Timeout {
                seconds: timeout_seconds,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn blocking_solve_returns_its_result() -> McpResult<()> {
        let value = run_blocking(SolveControl::new(), 10, |control| {
            control.check_cancelled()?;
            Ok(7_u32)
        })
        .await?;
        assert_eq!(value, 7);
        Ok(())
    }

    #[tokio::test]
    async fn timeout_cancels_the_token() {
        let control = SolveControl::new();
        let result: McpResult<()> = run_blocking(control.clone(), 1, |control| {
            // Cooperative solver loop: exits via the cancellation token.
            loop {
                control.check_cancelled()?;
                std::thread::sleep(Duration::from_millis(5));
            }
        })
        .await;
        assert!(matches!(result, Err(McpError::Timeout { seconds: 1 })));
        assert!(control.is_cancelled());
    }
}
