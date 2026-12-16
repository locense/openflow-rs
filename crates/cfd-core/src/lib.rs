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
//! reference. Phase 4 adds transient PIMPLE (BDF1/BDF2, Choi 1999
//! time-consistent Rhie-Chow, force history / snapshot callbacks) on the
//! same unstructured mesh path. Phase 5 adds
//! multi-region cell zones and absolute-velocity MRF (relative convective
//! flux, Coriolis source, non-circular rotating-wall swept flux).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod case;
pub mod error;
pub mod gradient;
pub mod linalg;
pub mod mesh;
pub mod mrf;
pub mod parallel;
pub mod postprocess;
pub mod simple;
pub mod solve_control;
pub mod structured;
pub mod transient;
pub mod turbulence;

pub use case::{
    BoundaryKind, BoundaryPatchDefinition, CaseDefinition, InletProfileKind, MrfSettings,
    SolverKind, TimeScheme, TurbulenceModel,
};
pub use error::{CoreError, CoreResult};
pub use linalg::{AmgPreconditioner, PreconditionerKind, AMG_AUTO_THRESHOLD};
pub use mesh::{BoundaryCondition, CellZone, Patch, UnstructuredMesh};
pub use mrf::MrfConfig;
pub use parallel::{resolve_threads, ParallelContext, PARALLEL_THRESHOLD};
pub use simple::{solve_steady, InitialField, SteadyConfig, SteadyResult};
pub use solve_control::{ProgressCallback, SolveControl, SolveProgress};
pub use structured::{solve_structured_cavity, StructuredCavityConfig, StructuredCavityResult};
pub use transient::{
    bdf_coefficients, bdf_coefficients_variable, solve_transient, BdfCoefficients, ForceSample,
    SnapshotCallback, SnapshotView, StepDiagnostics, TimeAverageFields, TimeAverageResult,
    TransientConfig, TransientResult,
};
pub use turbulence::{SstConfig, TurbulenceResult, WallDistanceIndex, YPlusStats};
