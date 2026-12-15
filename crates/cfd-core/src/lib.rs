//! Pure numerical kernel for openflow-rs.
//!
//! Hard boundary: this crate performs **zero I/O**. It never reads or writes
//! files, spawns subprocesses, or prints/logs. Interaction with the outside
//! world happens only through data types ([`CaseDefinition`]) and callbacks /
//! cancellation tokens ([`SolveControl`]).
//!
//! Phase 0 provides the shared case definition, structured errors and the
//! solve-control contract. The steady/transient solvers land in Phase 1/4 on
//! the unstructured face-based mesh path (plus a structured cavity solver kept
//! only as an internal regression reference).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod case;
pub mod error;
pub mod solve_control;

pub use case::{CaseDefinition, MrfSettings, SolverKind, TimeScheme};
pub use error::{CoreError, CoreResult};
pub use solve_control::{ProgressCallback, SolveControl, SolveProgress};
