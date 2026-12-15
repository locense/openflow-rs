//! Multi-case state machine (one slot per case; no single `last_*` state).
//!
//! Each case gets a unique `case-0001`-style id and its own working directory
//! under the configured cases root. Phase 3 adds on-disk `case.toml` /
//! `summary.json` persistence and the async lifecycle around this manager.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use cfd_core::CaseDefinition;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{McpError, McpResult};

/// Lifecycle state of one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CaseState {
    /// Created, not yet started.
    Created,
    /// Solve running in the background.
    Running,
    /// Solve finished successfully.
    Completed,
    /// Solve failed.
    Failed,
    /// Solve was cancelled.
    Cancelled,
}

impl fmt::Display for CaseState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Created => "created",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        };
        f.write_str(name)
    }
}

impl CaseState {
    /// Whether `self -> next` is a legal transition.
    pub fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Created, Self::Running | Self::Cancelled)
                | (
                    Self::Running,
                    Self::Completed | Self::Failed | Self::Cancelled
                )
        )
    }
}

/// One managed case.
#[derive(Debug, Clone)]
pub struct CaseRecord {
    /// Unique id, e.g. `case-0001`.
    pub id: String,
    /// Declarative case definition (shared with the CLI).
    pub definition: CaseDefinition,
    /// Current lifecycle state.
    pub state: CaseState,
    /// Per-case working directory (`<cases_dir>/<id>/`).
    pub work_dir: PathBuf,
}

/// Registry of all cases known to the MCP server.
#[derive(Debug)]
pub struct CaseManager {
    cases_dir: PathBuf,
    next_number: u64,
    cases: BTreeMap<String, CaseRecord>,
}

impl CaseManager {
    /// Create an empty manager rooted at `cases_dir`.
    pub fn new(cases_dir: PathBuf) -> Self {
        Self {
            cases_dir,
            next_number: 1,
            cases: BTreeMap::new(),
        }
    }

    /// Register a new case in [`CaseState::Created`] and return its id.
    pub fn create_case(&mut self, definition: CaseDefinition) -> String {
        let id = format!("case-{:04}", self.next_number);
        self.next_number += 1;
        let work_dir = self.cases_dir.join(&id);
        self.cases.insert(
            id.clone(),
            CaseRecord {
                id: id.clone(),
                definition,
                state: CaseState::Created,
                work_dir,
            },
        );
        id
    }

    /// Look up a case by id.
    pub fn get_case(&self, id: &str) -> McpResult<&CaseRecord> {
        self.cases
            .get(id)
            .ok_or_else(|| McpError::UnknownCase(id.to_owned()))
    }

    /// All case ids, in creation order.
    pub fn list_case_ids(&self) -> Vec<String> {
        self.cases.keys().cloned().collect()
    }

    /// Move a case to `next`, enforcing the state machine.
    pub fn transition(&mut self, id: &str, next: CaseState) -> McpResult<CaseState> {
        let record = self
            .cases
            .get_mut(id)
            .ok_or_else(|| McpError::UnknownCase(id.to_owned()))?;
        if !record.state.can_transition_to(next) {
            return Err(McpError::InvalidTransition {
                from: record.state,
                to: next,
            });
        }
        record.state = next;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn cases_get_unique_ids_and_own_directories() -> TestResult {
        let mut manager = CaseManager::new(PathBuf::from("./cases"));
        let first = manager.create_case(CaseDefinition::default());
        let second = manager.create_case(CaseDefinition::default());
        assert_eq!(first, "case-0001");
        assert_eq!(second, "case-0002");
        assert_eq!(
            manager.get_case(&first)?.work_dir,
            PathBuf::from("./cases/case-0001")
        );
        assert_eq!(manager.list_case_ids(), vec![first, second]);
        Ok(())
    }

    #[test]
    fn state_machine_rejects_illegal_transitions() -> TestResult {
        let mut manager = CaseManager::new(PathBuf::from("./cases"));
        let id = manager.create_case(CaseDefinition::default());
        assert!(manager.transition(&id, CaseState::Completed).is_err());
        manager.transition(&id, CaseState::Running)?;
        manager.transition(&id, CaseState::Completed)?;
        assert!(manager.transition(&id, CaseState::Running).is_err());
        assert!(manager.get_case("case-9999").is_err());
        Ok(())
    }
}
