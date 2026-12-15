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
    /// Malformed Gmsh `.msh` content (1-based line number when known).
    #[error("Gmsh .msh parse error at line {line}: {message}")]
    GmshParse {
        /// 1-based line number in the `.msh` file (0 when not line-specific).
        line: usize,
        /// What is wrong and, where useful, how to fix it.
        message: String,
    },
    /// Gmsh element type this 2D solver does not support.
    #[error("unsupported Gmsh element type {element_type} ({detail}); supported: 1 (Line2), 2 (Tri3), 3 (Quad4), 15 (Point1)")]
    UnsupportedElement {
        /// Gmsh element type id.
        element_type: i64,
        /// Context (entity dimension/tag).
        detail: String,
    },
    /// Field arrays do not match the mesh they are written with.
    #[error("field data mismatch: {0}")]
    FieldMismatch(String),
    /// Feature scheduled for a later phase; never silently faked.
    #[error("{feature} is not implemented yet (scheduled for {phase})")]
    NotImplemented {
        /// Feature name.
        feature: &'static str,
        /// Phase that delivers it.
        phase: &'static str,
    },
}
