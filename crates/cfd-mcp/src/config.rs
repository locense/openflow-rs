//! MCP-layer configuration: cases directory and Python interpreter resolution.
//!
//! Interpreter priority (hard project rule, shared by Gmsh meshing and
//! matplotlib rendering): `OPENFLOW_PYTHON` → local `.venv/bin/python` →
//! `python3`. The local venv is searched in the working directory and its
//! ancestors, so launching the server from a project subdirectory still
//! finds the project environment.

use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Environment variable overriding the Python interpreter.
pub const OPENFLOW_PYTHON_ENV: &str = "OPENFLOW_PYTHON";
/// Environment variable overriding the cases root directory.
pub const OPENFLOW_CASES_DIR_ENV: &str = "OPENFLOW_CASES_DIR";
/// Subprocess timeout for Python Gmsh/matplotlib jobs [s].
pub const PYTHON_SUBPROCESS_TIMEOUT_SECONDS: u64 = 180;

/// Where a resolved Python interpreter came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PythonSource {
    /// `$OPENFLOW_PYTHON`.
    EnvOverride,
    /// Project-local `.venv/bin/python`.
    ProjectVenv,
    /// `python3` from `PATH`.
    PathFallback,
}

/// A resolved Python interpreter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PythonInterpreter {
    /// Interpreter path or command name.
    pub path: PathBuf,
    /// How it was resolved.
    pub source: PythonSource,
}

/// Resolve the Python interpreter from explicit inputs (pure and testable):
/// env override wins, then an existing project venv, then `python3`.
pub fn resolve_python(
    env_override: Option<&str>,
    venv_python: &Path,
    venv_exists: bool,
) -> PythonInterpreter {
    if let Some(path) = env_override.filter(|value| !value.trim().is_empty()) {
        return PythonInterpreter {
            path: PathBuf::from(path),
            source: PythonSource::EnvOverride,
        };
    }
    if venv_exists {
        return PythonInterpreter {
            path: venv_python.to_path_buf(),
            source: PythonSource::ProjectVenv,
        };
    }
    PythonInterpreter {
        path: PathBuf::from("python3"),
        source: PythonSource::PathFallback,
    }
}

/// Find `.venv/bin/python` in `start` or its ancestors.
pub fn find_project_venv_python(start: &Path) -> Option<PathBuf> {
    let mut dir: Option<&Path> = Some(start);
    while let Some(current) = dir {
        let candidate = current.join(".venv").join("bin").join("python");
        if candidate.is_file() {
            return Some(candidate);
        }
        dir = current.parent();
    }
    None
}

/// MCP server configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpConfig {
    /// Root directory holding per-case working directories.
    pub cases_dir: PathBuf,
    /// Resolved Python interpreter for Gmsh/matplotlib subprocesses.
    pub python: PythonInterpreter,
}

impl McpConfig {
    /// Build configuration from the process environment and working directory.
    pub fn from_env() -> Self {
        let cases_dir = std::env::var(OPENFLOW_CASES_DIR_ENV)
            .ok()
            .filter(|value| !value.trim().is_empty())
            .map_or_else(|| PathBuf::from("./cases"), PathBuf::from);
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let venv_python = find_project_venv_python(&cwd);
        let python = resolve_python(
            std::env::var(OPENFLOW_PYTHON_ENV).ok().as_deref(),
            venv_python
                .as_deref()
                .unwrap_or_else(|| Path::new(".venv/bin/python")),
            venv_python.is_some(),
        );
        Self { cases_dir, python }
    }

    /// Directory holding generated meshes (`<cases_dir>/_meshes/`).
    pub fn meshes_dir(&self) -> PathBuf {
        self.cases_dir.join("_meshes")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_resolution_priority_is_env_then_venv_then_path() {
        let venv = Path::new(".venv/bin/python");
        let resolved = resolve_python(Some("/opt/py/bin/python"), venv, true);
        assert_eq!(resolved.source, PythonSource::EnvOverride);
        assert_eq!(resolved.path, PathBuf::from("/opt/py/bin/python"));

        let resolved = resolve_python(None, venv, true);
        assert_eq!(resolved.source, PythonSource::ProjectVenv);

        let resolved = resolve_python(Some("  "), venv, false);
        assert_eq!(resolved.source, PythonSource::PathFallback);
        assert_eq!(resolved.path, PathBuf::from("python3"));
    }

    #[test]
    fn venv_search_walks_ancestors() -> Result<(), Box<dyn std::error::Error>> {
        let root = std::env::temp_dir().join("openflow-rs-venv-search-test");
        let nested = root.join("a").join("b");
        std::fs::create_dir_all(root.join(".venv").join("bin"))?;
        std::fs::create_dir_all(&nested)?;
        std::fs::write(root.join(".venv").join("bin").join("python"), "")?;
        assert_eq!(
            find_project_venv_python(&nested),
            Some(root.join(".venv").join("bin").join("python"))
        );
        assert_eq!(
            find_project_venv_python(Path::new("/nonexistent-xyz")),
            None
        );
        let _ = std::fs::remove_dir_all(&root);
        Ok(())
    }
}
