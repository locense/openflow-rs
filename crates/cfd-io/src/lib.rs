//! Mesh and field file I/O for openflow-rs.
//!
//! Delivers real `case.toml` / JSON parsing on top of the shared
//! [`cfd_core::CaseDefinition`], Gmsh `.msh` 4.1 ASCII parsing (physical
//! curves -> boundary patches, physical surfaces -> cell zones, ready for
//! Phase 5 multi-region MRF), and steady VTU writing. ParaView `.pvd`
//! time-series export lands in Phase 4 and returns a structured
//! [`IoError::NotImplemented`] until then.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod case_file;
pub mod error;
pub mod mesh;
pub mod vtk;

pub use case_file::{load_case_file, parse_case_json, parse_case_toml};
pub use error::{IoError, IoResult};
pub use mesh::{
    boundary_condition_for, parse_gmsh_msh_str, read_gmsh_msh, CellZone, GmshImport, MeshFormat,
};
pub use vtk::{
    render_vtk_legacy, render_vtu, snapshot_file_name, write_pvd, write_vtk_legacy, write_vtu,
};
