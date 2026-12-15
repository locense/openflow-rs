//! VTK/VTU field output and ParaView `.pvd` time-series export.
//!
//! Delivered with the solvers (steady VTU in Phase 1/2, `.pvd` + `step_XXXX.vtu`
//! sequences in Phase 4). Phase 0 fixes the naming contract only.

use std::path::{Path, PathBuf};

use crate::error::{IoError, IoResult};

/// Canonical transient snapshot file name, e.g. `step_0042.vtu`.
pub fn snapshot_file_name(step: u64) -> PathBuf {
    PathBuf::from(format!("step_{step:04}.vtu"))
}

/// Write a VTU field file. Not implemented until Phase 1.
pub fn write_vtu(_path: &Path) -> IoResult<()> {
    Err(IoError::NotImplemented {
        feature: "VTU field writing",
        phase: "Phase 1",
    })
}

/// Write a ParaView `.pvd` time-series collection. Not implemented until Phase 4.
pub fn write_pvd(_path: &Path) -> IoResult<()> {
    Err(IoError::NotImplemented {
        feature: "ParaView .pvd time-series export",
        phase: "Phase 4",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_names_are_zero_padded() {
        assert_eq!(snapshot_file_name(42), PathBuf::from("step_0042.vtu"));
        assert_eq!(snapshot_file_name(12345), PathBuf::from("step_12345.vtu"));
    }
}
