//! Command-line entry point logic for openflow-rs.
//!
//! The CLI and the MCP layer share [`cfd_core::CaseDefinition`] and its
//! defaults verbatim; case files are parsed through `cfd-io` on both paths.
//! Phase 0 ships `default-case` and `validate-case`; solver commands arrive
//! with the Phase 1 kernel.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::path::Path;

use cfd_core::{CaseDefinition, SolverKind};
use thiserror::Error;

/// Result alias for CLI operations.
pub type CliResult<T> = Result<T, CliError>;

/// Errors returned by the CLI.
#[derive(Debug, Error)]
pub enum CliError {
    /// Unknown or malformed command line.
    #[error("usage error: {0}\n\n{usage}", usage = USAGE)]
    Usage(String),
    /// Case file could not be loaded/validated.
    #[error(transparent)]
    Io(#[from] cfd_io::IoError),
    /// Serialising a case definition failed.
    #[error("failed to serialise case definition: {0}")]
    Serialize(String),
}

/// Usage text (also printed for `--help`).
pub const USAGE: &str = "\
openflow-rs — pure-Rust 2D finite-volume CFD

USAGE:
    cfd-cli <COMMAND>

COMMANDS:
    default-case [--solver steady|transient] [--format toml|json]
        Print the shared default CaseDefinition.
    validate-case <case.toml|case.json>
        Parse + validate a case file and print the normalised definition.
    --help        Show this help.
    --version     Show the version.
";

/// Run the CLI with the given arguments (excluding the program name) and
/// return the text to print on stdout.
pub fn run(args: &[String]) -> CliResult<String> {
    match args.first().map(String::as_str) {
        Some("--help" | "-h") | None => Ok(USAGE.to_owned()),
        Some("--version" | "-V") => Ok(format!("cfd-cli {}", env!("CARGO_PKG_VERSION"))),
        Some("default-case") => default_case(&args[1..]),
        Some("validate-case") => validate_case(&args[1..]),
        Some(other) => Err(CliError::Usage(format!("unknown command `{other}`"))),
    }
}

fn default_case(args: &[String]) -> CliResult<String> {
    let mut solver = SolverKind::Steady;
    let mut format = "toml";
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--solver" => {
                solver = match iter.next().map(String::as_str) {
                    Some("steady") => SolverKind::Steady,
                    Some("transient") => SolverKind::Transient,
                    other => {
                        return Err(CliError::Usage(format!(
                            "--solver expects steady|transient, got {other:?}"
                        )))
                    }
                };
            }
            "--format" => {
                format = match iter.next().map(String::as_str) {
                    Some("toml") => "toml",
                    Some("json") => "json",
                    other => {
                        return Err(CliError::Usage(format!(
                            "--format expects toml|json, got {other:?}"
                        )))
                    }
                };
            }
            other => return Err(CliError::Usage(format!("unknown argument `{other}`"))),
        }
    }
    let mut case = CaseDefinition::for_solver(solver);
    if solver == SolverKind::Transient {
        // Keep the printed transient default self-consistent/validatable.
        case.time_step = Some(0.01);
        case.end_time = Some(1.0);
    }
    case.normalize();
    render_case(&case, format)
}

fn validate_case(args: &[String]) -> CliResult<String> {
    let [path] = args else {
        return Err(CliError::Usage(
            "validate-case expects exactly one case file path".to_owned(),
        ));
    };
    let case = cfd_io::load_case_file(Path::new(path))?;
    render_case(&case, "toml")
}

fn render_case(case: &CaseDefinition, format: &str) -> CliResult<String> {
    match format {
        "json" => {
            serde_json::to_string_pretty(case).map_err(|err| CliError::Serialize(err.to_string()))
        }
        _ => toml::to_string_pretty(case).map_err(|err| CliError::Serialize(err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn default_case_shows_validated_defaults() -> TestResult {
        let out = run(&args(&["default-case"]))?;
        assert!(out.contains("pressure_inner_tolerance = 0.05"), "{out}");
        assert!(out.contains("limiter_k = 5.0"), "{out}");
        Ok(())
    }

    #[test]
    fn transient_default_uses_limiter_k_1() -> TestResult {
        let out = run(&args(&[
            "default-case",
            "--solver",
            "transient",
            "--format",
            "json",
        ]))?;
        let case: CaseDefinition = serde_json::from_str(&out)?;
        assert_eq!(case.solver, SolverKind::Transient);
        assert_eq!(case.limiter_k, Some(1.0));
        case.validate()?;
        Ok(())
    }

    #[test]
    fn unknown_command_is_a_usage_error() {
        assert!(matches!(run(&args(&["solve"])), Err(CliError::Usage(_))));
    }
}
