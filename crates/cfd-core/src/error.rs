//! Structured errors for the numerical kernel (thiserror, no panics).

use thiserror::Error;

/// Result alias for kernel operations.
pub type CoreResult<T> = Result<T, CoreError>;

/// Errors returned by `cfd-core`.
#[derive(Debug, Error)]
pub enum CoreError {
    /// A case-definition field failed validation.
    #[error("invalid case definition: field `{field}` {message}")]
    InvalidCase {
        /// Name of the offending field.
        field: &'static str,
        /// Human-readable explanation of the constraint.
        message: String,
    },
    /// The solve was cancelled through its [`crate::SolveControl`] token.
    #[error("solve cancelled by request")]
    Cancelled,
    /// A numerical operation failed (divergence, singular system, ...).
    #[error("numerical failure: {0}")]
    Numerical(String),
}

impl CoreError {
    /// Convenience constructor for [`CoreError::InvalidCase`].
    pub fn invalid_case(field: &'static str, message: impl Into<String>) -> Self {
        Self::InvalidCase {
            field,
            message: message.into(),
        }
    }
}
