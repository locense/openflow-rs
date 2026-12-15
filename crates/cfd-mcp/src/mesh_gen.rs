//! Mesh generation via a Python Gmsh subprocess (Phase 3).
//!
//! Meshing deliberately uses the Python `gmsh` package (not Rust bindings),
//! with a 180 s timeout and process-termination protection. Missing gmsh or
//! `libGLU.so.1` must surface as a structured error with a remediation hint,
//! never a raw traceback.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::config::PythonInterpreter;
use crate::McpError;

/// Subprocess timeout for mesh generation [s].
pub const MESH_GEN_TIMEOUT_SECONDS: u64 = 180;

/// Built-in mesh templates plus user-supplied `.geo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MeshTemplate {
    /// Straight channel.
    Channel,
    /// Backward-facing step (1:2 sudden expansion).
    BackwardStep,
    /// Cylinder in cross-flow.
    Cylinder,
    /// 2D centrifugal impeller (Phase 5).
    Impeller,
    /// User-supplied Gmsh `.geo` script.
    CustomGeo,
}

impl MeshTemplate {
    /// Parse a template name as used by the `generate_mesh` tool.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "channel" => Some(Self::Channel),
            "backward_step" => Some(Self::BackwardStep),
            "cylinder" => Some(Self::Cylinder),
            "impeller" => Some(Self::Impeller),
            "custom_geo" => Some(Self::CustomGeo),
            _ => None,
        }
    }
}

/// Structured error for an unusable Python gmsh installation.
///
/// `detail` summarises the probe failure (e.g. `libGLU.so.1` missing); the
/// hint tells the user exactly how to fix it, including that installing the
/// system package needs their approval.
pub fn gmsh_unavailable_error(python: &PythonInterpreter, detail: &str) -> McpError {
    McpError::ExternalToolMissing {
        tool: "python gmsh",
        hint: format!(
            "interpreter {} could not import gmsh ({detail}). \
             Install the Python package into the project venv \
             (`python -m pip install gmsh matplotlib`); if the failure is a \
             missing libGLU.so.1, the system package libglu1-mesa must be \
             installed with administrator approval.",
            python.path.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PythonSource;
    use std::path::PathBuf;

    #[test]
    fn template_names_round_trip() {
        assert_eq!(
            MeshTemplate::from_name("backward_step"),
            Some(MeshTemplate::BackwardStep)
        );
        assert_eq!(MeshTemplate::from_name("nope"), None);
    }

    #[test]
    fn gmsh_error_is_structured_with_hint() {
        let python = PythonInterpreter {
            path: PathBuf::from(".venv/bin/python"),
            source: PythonSource::ProjectVenv,
        };
        let err = gmsh_unavailable_error(&python, "libGLU.so.1: cannot open shared object file");
        let text = err.to_string();
        assert!(text.contains("libglu1-mesa"), "{text}");
        assert!(text.contains("libGLU.so.1"), "{text}");
    }
}
