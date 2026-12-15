//! MCP control layer for openflow-rs (SolidCraft-style closed loop).
//!
//! Phase 0 fixes the module split and the real contracts that later phases
//! build on:
//!
//! - [`config`] — cases directory + Python interpreter resolution
//!   (`OPENFLOW_PYTHON` → `./.venv/bin/python` → `python3`).
//! - [`state`] — multi-case [`state::CaseManager`] state machine
//!   (no single-slot `last_*` state).
//! - [`runner`] — background execution with cancellation + timeout.
//! - [`tools`] — the full MCP tool catalogue (13 tools, phased delivery).
//! - [`mesh_gen`] — Gmsh mesh templates (Python subprocess, Phase 3).
//! - [`render`] — headless matplotlib rendering kinds (Phase 3/4).
//!
//! The stdio JSON-RPC server itself (rmcp + tokio + schemars) is wired up in
//! Phase 3; tokio/schemars are already real dependencies used by
//! [`runner`]/[`tools`]. Protocol red line for that phase: stdout carries
//! only legal JSON-RPC frames, all diagnostics go to stderr.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod config;
pub mod mesh_gen;
pub mod render;
pub mod runner;
pub mod state;
pub mod tools;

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
    /// An external tool (Python gmsh/matplotlib) is missing or unusable.
    #[error("{tool} is unavailable: {hint}")]
    ExternalToolMissing {
        /// Tool name, e.g. `python gmsh`.
        tool: &'static str,
        /// Actionable remediation hint.
        hint: String,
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
    /// Kernel error propagated from a solve.
    #[error(transparent)]
    Core(#[from] cfd_core::CoreError),
    /// Feature scheduled for a later phase; never silently faked.
    #[error("{feature} is not implemented yet (scheduled for {phase})")]
    NotImplemented {
        /// Feature name.
        feature: &'static str,
        /// Phase that delivers it.
        phase: &'static str,
    },
}
