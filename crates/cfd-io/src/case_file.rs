//! Parsing of the shared declarative case definition (`case.toml` / JSON).
//!
//! Both the CLI and the MCP layer call these functions, guaranteeing identical
//! defaults and validation on every entry path.

use std::path::Path;

use cfd_core::CaseDefinition;

use crate::error::{IoError, IoResult};

/// Parse a case from a TOML string, then normalize + validate it.
pub fn parse_case_toml(text: &str) -> IoResult<CaseDefinition> {
    let mut case: CaseDefinition = toml::from_str(text)?;
    case.normalize();
    case.validate()?;
    Ok(case)
}

/// Parse a case from a JSON string, then normalize + validate it.
pub fn parse_case_json(text: &str) -> IoResult<CaseDefinition> {
    let mut case: CaseDefinition = serde_json::from_str(text)?;
    case.normalize();
    case.validate()?;
    Ok(case)
}

/// Load a case file, dispatching on its `.toml` / `.json` extension.
pub fn load_case_file(path: &Path) -> IoResult<CaseDefinition> {
    let text = std::fs::read_to_string(path).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })?;
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("toml") => parse_case_toml(&text),
        Some("json") => parse_case_json(&text),
        _ => Err(IoError::UnsupportedFormat {
            path: path.to_path_buf(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cfd_core::SolverKind;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn toml_partial_case_gets_shared_defaults() -> TestResult {
        let case = parse_case_toml("name = \"cavity\"\ndynamic_viscosity = 0.001\n")?;
        assert_eq!(case.name, "cavity");
        assert_eq!(case.solver, SolverKind::Steady);
        assert_eq!(case.pressure_inner_tolerance, 0.05);
        // normalize() makes the steady limiter default explicit.
        assert_eq!(case.limiter_k, Some(5.0));
        Ok(())
    }

    #[test]
    fn json_transient_case_gets_transient_limiter() -> TestResult {
        let case = parse_case_json(
            r#"{"name":"karman","solver":"transient","time_step":0.01,"end_time":10.0}"#,
        )?;
        assert_eq!(case.solver, SolverKind::Transient);
        assert_eq!(case.limiter_k, Some(1.0));
        Ok(())
    }

    #[test]
    fn invalid_case_is_rejected_not_defaulted() {
        assert!(parse_case_toml("density = -2.0\n").is_err());
        assert!(parse_case_json("{not json").is_err());
    }
}
