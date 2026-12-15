//! Structured I/O errors.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for I/O operations.
pub type IoResult<T> = Result<T, IoError>;

/// Errors returned by `cfd-io`.
#[derive(Debug, Error)]
pub enum IoError {
    /// Filesystem failure with the offending path attached.
    #[error("I/O error on {path}: {source}")]
    Fs {
        /// Path that could not be read/written.
        path: PathBuf,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// `case.toml` did not parse.
    #[error("failed to parse case TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// Case JSON did not parse.
    #[error("failed to parse case JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Parsed case failed kernel validation.
    #[error(transparent)]
    Core(#[from] cfd_core::CoreError),
    /// Unsupported file extension / format.
    #[error("unsupported format for {path}: expected .toml or .json")]
    UnsupportedFormat {
        /// Path with the unsupported extension.
        path: PathBuf,
    },
    /// Feature scheduled for a later phase; never silently faked.
    #[error("{feature} is not implemented yet (scheduled for {phase})")]
    NotImplemented {
        /// Feature name.
        feature: &'static str,
        /// Phase that delivers it.
        phase: &'static str,
    },
}
