//! Mesh and field file I/O for openflow-rs.
//!
//! Delivers real `case.toml` / JSON parsing on top of the shared
//! [`cfd_core::CaseDefinition`], Gmsh `.msh` 4.1 ASCII + binary parsing (physical
//! curves -> boundary patches, physical surfaces -> cell zones, multi-region MRF cell zones), steady VTU writing, and ParaView `.pvd`
//! time-series export over transient `step_XXXX.vtu` snapshots.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod case_file;
pub mod error;
pub mod mesh;
pub mod vtk;

pub use case_file::{load_case_file, parse_case_json, parse_case_toml};
pub use cfd_core::CellZone;
pub use error::{IoError, IoResult};
pub use mesh::{
    boundary_condition_for, parse_gmsh_msh_bytes, parse_gmsh_msh_str, read_gmsh_msh, GmshImport,
    MeshFormat,
};
pub use vtk::{
    render_pvd, render_vtk_legacy, render_vtk_legacy_with_fields, render_vtu,
    render_vtu_with_fields, snapshot_file_name, write_pvd, write_vtk_legacy,
    write_vtk_legacy_with_fields, write_vtu, write_vtu_with_fields, PvdEntry,
};
