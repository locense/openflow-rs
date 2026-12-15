//! Mesh and field file I/O for openflow-rs.
//!
//! Phase 0 delivers real `case.toml` / JSON parsing on top of the shared
//! [`cfd_core::CaseDefinition`]. Gmsh `.msh` 4.1 parsing (including 2D
//! physical surfaces mapped to cell zones) and VTK/VTU + ParaView `.pvd`
//! writing land in Phase 1/2/4; until then those entry points return a
//! structured [`IoError::NotImplemented`] instead of pretending to work.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod case_file;
pub mod error;
pub mod mesh;
pub mod vtk;

pub use case_file::{load_case_file, parse_case_json, parse_case_toml};
pub use error::{IoError, IoResult};
