//! Gmsh mesh input (`.msh` 4.1) — delivered in Phase 1/2.
//!
//! The parser will map 2D physical surfaces to co-node multi-region cell
//! zones (full coverage, no overlap) while staying compatible with legacy
//! single-region meshes. Phase 0 only fixes the format-detection contract.

use std::path::Path;

use crate::error::{IoError, IoResult};

/// Mesh file formats recognised by openflow-rs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshFormat {
    /// Gmsh `.msh` (4.1).
    GmshMsh,
}

impl MeshFormat {
    /// Detect the mesh format from a path extension, if recognised.
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|ext| ext.to_str()) {
            Some("msh") => Some(Self::GmshMsh),
            _ => None,
        }
    }
}

/// Read a Gmsh `.msh` file. Not implemented until Phase 1.
pub fn read_gmsh_msh(_path: &Path) -> IoResult<()> {
    Err(IoError::NotImplemented {
        feature: "Gmsh .msh 4.1 parsing",
        phase: "Phase 1",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_gmsh_extension() {
        assert_eq!(
            MeshFormat::from_path(Path::new("cylinder.msh")),
            Some(MeshFormat::GmshMsh)
        );
        assert_eq!(MeshFormat::from_path(Path::new("cylinder.vtu")), None);
    }

    #[test]
    fn gmsh_parser_is_honestly_unimplemented_in_phase0() {
        assert!(matches!(
            read_gmsh_msh(Path::new("x.msh")),
            Err(IoError::NotImplemented { .. })
        ));
    }
}
