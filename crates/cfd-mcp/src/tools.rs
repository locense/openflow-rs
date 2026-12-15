//! The MCP tool catalogue.
//!
//! All 13 tools are named here from Phase 0 so clients and tests can pin the
//! surface; implementations arrive per phase (mesh/case/post/render in
//! Phase 3, transient in Phase 4, MRF torque in Phase 5). Calling a tool
//! before its phase returns a structured [`McpError::NotImplemented`].

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{McpError, McpResult};

/// Static description of one MCP tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ToolDefinition {
    /// Tool name as exposed over MCP.
    pub name: &'static str,
    /// One-line purpose.
    pub description: &'static str,
    /// Phase that delivers the implementation.
    pub phase: &'static str,
}

/// The complete planned tool surface, in delivery order.
pub const TOOLS: &[ToolDefinition] = &[
    ToolDefinition {
        name: "generate_mesh",
        description: "Generate a mesh from a template (channel/backward_step/cylinder/impeller) or custom .geo",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "inspect_mesh",
        description: "Report cell counts, type distribution, patches, cell zones, max non-orthogonality and aspect ratio",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "create_or_update_case",
        description: "Create or update a steady/transient/MRF case from a mesh id or path",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "start_simulation",
        description: "Start a case asynchronously (timeout, cancellation, progress)",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "get_case_status",
        description: "Query a case state and latest progress without blocking",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "cancel_simulation",
        description: "Cancel a running case through its SolveControl token",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "list_cases",
        description: "List all known cases and their states",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "query_wall_forces",
        description: "Wall force on a patch (fluid-on-wall sign convention, Fx > 0 is drag)",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "query_wall_torque",
        description: "Wall torque incl. cylindrical curvature correction (-mu*omega)",
        phase: "Phase 5",
    },
    ToolDefinition {
        name: "sample_line",
        description: "Sample field values along a line segment",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "get_centerline_profile",
        description: "Centreline velocity profile of a case",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "export_case_result",
        description: "Export VTK/VTU/PVD results for a case",
        phase: "Phase 3",
    },
    ToolDefinition {
        name: "render_case_result",
        description: "Headless matplotlib render (velocity/pressure/streamlines/residuals/centerline/vorticity/force_history/animation)",
        phase: "Phase 3",
    },
];

/// Look up a tool definition by name.
pub fn tool_definition(name: &str) -> Option<&'static ToolDefinition> {
    TOOLS.iter().find(|tool| tool.name == name)
}

/// Dispatch guard used until each tool's phase lands.
pub fn ensure_implemented(name: &str) -> McpResult<&'static ToolDefinition> {
    match tool_definition(name) {
        Some(tool) => Err(McpError::NotImplemented {
            feature: tool.name,
            phase: tool.phase,
        }),
        None => Err(McpError::InvalidConfig(format!("unknown MCP tool: {name}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn catalogue_is_complete_and_unique() {
        assert_eq!(TOOLS.len(), 13);
        let names: BTreeSet<&str> = TOOLS.iter().map(|tool| tool.name).collect();
        assert_eq!(names.len(), TOOLS.len());
        for expected in [
            "generate_mesh",
            "inspect_mesh",
            "create_or_update_case",
            "start_simulation",
            "get_case_status",
            "cancel_simulation",
            "list_cases",
            "query_wall_forces",
            "query_wall_torque",
            "sample_line",
            "get_centerline_profile",
            "export_case_result",
            "render_case_result",
        ] {
            assert!(tool_definition(expected).is_some(), "missing {expected}");
        }
    }

    #[test]
    fn unimplemented_tools_fail_structured() {
        assert!(matches!(
            ensure_implemented("generate_mesh"),
            Err(McpError::NotImplemented { .. })
        ));
        assert!(matches!(
            ensure_implemented("nope"),
            Err(McpError::InvalidConfig(_))
        ));
    }
}
