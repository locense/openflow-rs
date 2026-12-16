//! MCP control layer for openflow-rs (SolidCraft-style closed loop).
//!
//! Real stdio MCP server (rmcp + tokio + schemars): Phase 3 steady
//! closed loop, Phase 4 transient PIMPLE (force history, snapshots
//! / PVD, force-history and animation-GIF renders) and Phase 5 MRF
//! rotating-zone cases (multi-region zones, impeller template, wall
//! torque):
//!
//! - [`config`] — cases directory + Python interpreter resolution
//!   (`OPENFLOW_PYTHON` → local `.venv/bin/python` → `python3`).
//! - [`state`] — multi-case [`state::CaseManager`] state machine
//!   (no single-slot `last_*` state), mesh registry, on-disk
//!   `case.toml` / `summary.json` persistence.
//! - [`runner`] — background `spawn_blocking` solves with cancellation,
//!   timeout and progress callbacks, plus the Python subprocess helper
//!   (180 s timeout, process termination, structured errors).
//! - [`tools`] — the 14 MCP tools (incl. Phase 6 `compare_cases`) and
//!   the rmcp server handler.
//! - [`mesh_gen`] — Gmsh mesh templates via a Python subprocess.
//! - [`render`] — headless matplotlib rendering via a Python subprocess.
//!
//! Protocol red line: stdout carries only legal JSON-RPC frames; all
//! diagnostics go to stderr (see `main.rs`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod config;
pub mod mesh_gen;
pub mod render;
pub mod runner;
pub mod state;
pub mod tools;

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for MCP-layer operations.
pub type McpResult<T> = Result<T, McpError>;

/// Errors returned by `cfd-mcp`. Always structured; raw subprocess stack
/// traces are never surfaced to MCP clients.
#[derive(Debug, Error)]
pub enum McpError {
    /// Referenced case does not exist.
    #[error("unknown case id: {0}")]
    UnknownCase(String),
    /// Referenced mesh does not exist.
    #[error("unknown mesh id: {0}")]
    UnknownMesh(String),
    /// Illegal case-state transition.
    #[error("invalid case state transition: {from} -> {to}")]
    InvalidTransition {
        /// Current state.
        from: state::CaseState,
        /// Requested state.
        to: state::CaseState,
    },
    /// Invalid MCP-layer configuration or argument.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// The requested result is not available (case not completed yet).
    #[error("result not available: {0}")]
    ResultNotAvailable(String),
    /// An external tool (Python gmsh/matplotlib) is missing or unusable.
    #[error("{tool} is unavailable: {hint}")]
    ExternalToolMissing {
        /// Tool name, e.g. `python gmsh`.
        tool: &'static str,
        /// Actionable remediation hint.
        hint: String,
    },
    /// An external subprocess ran but failed (sanitised detail, no stack).
    #[error("{tool} failed: {detail}")]
    ExternalToolFailed {
        /// Tool name, e.g. `python gmsh`.
        tool: &'static str,
        /// Sanitised one-line detail.
        detail: String,
    },
    /// The background solve exceeded its timeout and was cancelled.
    #[error("simulation timed out after {seconds} s and was cancelled")]
    Timeout {
        /// Configured timeout in seconds.
        seconds: u64,
    },
    /// The background task failed to join.
    #[error("background task failed: {0}")]
    TaskFailed(String),
    /// Filesystem failure with the offending path attached.
    #[error("I/O error on {path}: {source}")]
    Fs {
        /// Path that could not be read/written.
        path: PathBuf,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// Kernel error propagated from a solve.
    #[error(transparent)]
    Core(#[from] cfd_core::CoreError),
    /// Mesh/case file I/O error.
    #[error(transparent)]
    Io(#[from] cfd_io::IoError),
    /// Feature scheduled for a later phase; never silently faked.
    #[error("{feature} is not implemented yet (scheduled for {phase})")]
    NotImplemented {
        /// Feature name.
        feature: &'static str,
        /// Phase that delivers it.
        phase: &'static str,
    },
}

impl McpError {
    /// Short machine-readable error kind for structured MCP error data.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::UnknownCase(_) => "unknown_case",
            Self::UnknownMesh(_) => "unknown_mesh",
            Self::InvalidTransition { .. } => "invalid_transition",
            Self::InvalidConfig(_) => "invalid_configuration",
            Self::ResultNotAvailable(_) => "result_not_available",
            Self::ExternalToolMissing { .. } => "external_tool_missing",
            Self::ExternalToolFailed { .. } => "external_tool_failed",
            Self::Timeout { .. } => "timeout",
            Self::TaskFailed(_) => "task_failed",
            Self::Fs { .. } => "io_error",
            Self::Core(_) => "core_error",
            Self::Io(_) => "io_error",
            Self::NotImplemented { .. } => "not_implemented",
        }
    }

    /// Structured JSON representation (`{error, message, ...}`) used as MCP
    /// error data and in `summary.json` failure records.
    pub fn to_json(&self) -> serde_json::Value {
        let mut value = serde_json::json!({
            "error": self.kind(),
            "message": self.to_string(),
        });
        match self {
            Self::ExternalToolMissing { tool, hint } => {
                value["tool"] = serde_json::json!(tool);
                value["hint"] = serde_json::json!(hint);
            }
            Self::ExternalToolFailed { tool, detail } => {
                value["tool"] = serde_json::json!(tool);
                value["detail"] = serde_json::json!(detail);
            }
            Self::NotImplemented { feature, phase } => {
                value["feature"] = serde_json::json!(feature);
                value["phase"] = serde_json::json!(phase);
            }
            _ => {}
        }
        value
    }
}
