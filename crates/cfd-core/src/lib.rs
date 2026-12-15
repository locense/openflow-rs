//! Pure numerical kernel for openflow-rs.
//!
//! Hard boundary: this crate performs **zero I/O**. It never reads or writes
//! files, spawns subprocesses, or prints/logs. Interaction with the outside
//! world happens only through data types ([`CaseDefinition`]) and callbacks /
//! cancellation tokens ([`SolveControl`]).
//!
//! Phase 1 provides the steady SIMPLE solver on the unstructured face-based
//! mesh path (extended-stencil LSQ gradients, Venkatakrishnan-limited
//! second-order upwind deferred correction, Rhie-Chow interpolation,
//! BiCGSTAB momentum, PCG + IC(0) pressure, inletOutlet outlet
//! stabilisation), Fluent-aligned post-processing, and a lean structured
//! Van Leer TVD cavity solver kept only as an internal regression
//! reference. Transient PIMPLE lands in Phase 4 on the same mesh path.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod case;
pub mod error;
pub mod gradient;
pub mod linalg;
pub mod mesh;
pub mod postprocess;
pub mod simple;
pub mod solve_control;
pub mod structured;

pub use case::{
    BoundaryKind, BoundaryPatchDefinition, CaseDefinition, InletProfileKind, MrfSettings,
    SolverKind, TimeScheme,
};
pub use error::{CoreError, CoreResult};
pub use linalg::PreconditionerKind;
pub use mesh::{BoundaryCondition, Patch, UnstructuredMesh};
pub use simple::{solve_steady, SteadyConfig, SteadyResult};
pub use solve_control::{ProgressCallback, SolveControl, SolveProgress};
pub use structured::{solve_structured_cavity, StructuredCavityConfig, StructuredCavityResult};
