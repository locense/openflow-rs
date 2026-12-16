//! Background execution: `spawn_blocking` solves + Python subprocesses.
//!
//! Solvers run off the async runtime so read-only MCP queries never block.
//! Cancellation flows through the shared [`SolveControl`] token; on timeout
//! the token is cancelled and the blocking thread is given a grace period
//! to observe it before the structured [`McpError::Timeout`] is returned,
//! so no orphan solver keeps running behind a `Failed` state.
//!
//! Python subprocesses (Gmsh meshing, matplotlib rendering) share one
//! helper: script on stdin, JSON result on stdout, 180 s timeout with
//! process termination, and sanitised structured errors — raw tracebacks
//! are never surfaced to MCP clients.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cfd_core::simple::{solve_steady, SteadyConfig};
use cfd_core::transient::{solve_transient, SnapshotCallback, TransientConfig};
use cfd_core::{CaseDefinition, InitialField, SolveControl, SolverKind};
use rmcp::model::{ProgressNotificationParam, ProgressToken};
use rmcp::{Peer, RoleServer};
use serde_json::Value;

use crate::config::PythonInterpreter;
use crate::state::{
    persist_summary, CaseManager, CaseResultData, CaseState, ProgressSnapshot, SnapshotData,
    TransientData,
};
use crate::{McpError, McpResult};

/// Default per-solve timeout when the client does not specify one [s].
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 1800;
/// Progress notifications are throttled to every N solver iterations.
const PROGRESS_NOTIFY_EVERY: u64 = 20;

/// Shared, mutex-guarded case manager used by the server and runners.
/// Locks are held only for short state reads/writes.
pub type SharedCaseManager = Arc<Mutex<CaseManager>>;

/// Lock the manager, mapping poisoning to a structured error.
pub fn lock_manager(
    manager: &SharedCaseManager,
) -> McpResult<std::sync::MutexGuard<'_, CaseManager>> {
    manager
        .lock()
        .map_err(|_| McpError::TaskFailed("case manager lock poisoned".to_owned()))
}

/// Run a blocking solve closure on a background thread with timeout +
/// cooperative cancellation through `control`.
pub async fn run_blocking<T, F>(
    control: SolveControl,
    timeout_seconds: u64,
    solve: F,
) -> McpResult<T>
where
    T: Send + 'static,
    F: FnOnce(&SolveControl) -> McpResult<T> + Send + 'static,
{
    if timeout_seconds == 0 {
        return Err(McpError::InvalidConfig(
            "timeout_seconds must be > 0".to_owned(),
        ));
    }
    let task_control = control.clone();
    let mut handle = tokio::task::spawn_blocking(move || solve(&task_control));
    match tokio::time::timeout(Duration::from_secs(timeout_seconds), &mut handle).await {
        Ok(Ok(result)) => result,
        Ok(Err(join_error)) => Err(McpError::TaskFailed(join_error.to_string())),
        Err(_elapsed) => {
            control.cancel();
            // Grace period for the solver to observe cancellation at its
            // next iteration boundary; prevents an orphan thread.
            let _ = tokio::time::timeout(Duration::from_secs(30), handle).await;
            Err(McpError::Timeout {
                seconds: timeout_seconds,
            })
        }
    }
}

/// `OPENFLOW_THREADS` environment override (Phase 7), applied when
/// the case does not set `num_threads` explicitly.
fn env_threads() -> Option<usize> {
    std::env::var("OPENFLOW_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

/// Solve one case from its definition + mesh file (blocking).
///
/// Steady SIMPLE, transient PIMPLE (Phase 4) and MRF rotating-zone
/// cases (Phase 5, steady or frozen-rotor transient) are solved here.
/// Transient
/// snapshots are written to `<work_dir>/snapshots/step_XXXX.vtu` (plus
/// `<work_dir>/result.pvd`) when a work directory is supplied, and kept
/// in memory for PVD export / GIF animation.
pub fn solve_case_blocking(
    definition: &CaseDefinition,
    mesh_path: &std::path::Path,
    work_dir: Option<&std::path::Path>,
    control: &SolveControl,
) -> McpResult<CaseResultData> {
    solve_case_blocking_with_initial(definition, mesh_path, work_dir, control, None)
}

/// [`solve_case_blocking`] with an optional warm-start initial field
/// (Phase 8 sweep continuation on the same mesh; transient cases
/// warm-start from it too since Phase 10 URANS sweeps).
pub fn solve_case_blocking_with_initial(
    definition: &CaseDefinition,
    mesh_path: &std::path::Path,
    work_dir: Option<&std::path::Path>,
    control: &SolveControl,
    initial_field: Option<InitialField>,
) -> McpResult<CaseResultData> {
    let import = cfd_io::read_gmsh_msh(mesh_path, definition)?;
    if definition.solver == SolverKind::Transient {
        let mut config = TransientConfig::from_case(definition)?;
        if definition.num_threads.is_none() {
            if let Some(threads) = env_threads() {
                config.num_threads = threads;
            }
        }
        config.attach_inlet_profiles(&import.mesh, definition);
        config.attach_mrf(&import.mesh, definition)?;
        config.initial_fields = initial_field;
        let snapshots = Arc::new(Mutex::new(Vec::<SnapshotData>::new()));
        let callback: Option<SnapshotCallback> = if definition.snapshot_interval.is_some() {
            let mesh = import.mesh.clone();
            let collected = Arc::clone(&snapshots);
            let dir = work_dir.map(|path| path.to_path_buf());
            Some(Arc::new(move |view: cfd_core::SnapshotView<'_>| {
                if let Some(dir) = &dir {
                    let path = dir
                        .join("snapshots")
                        .join(cfd_io::snapshot_file_name(view.step as u64));
                    let fields: Vec<(&str, &[f64])> = match (view.k, view.omega, view.nut) {
                        (Some(k), Some(omega), Some(nut)) => {
                            vec![("k", k), ("omega", omega), ("nut", nut)]
                        }
                        _ => Vec::new(),
                    };
                    cfd_io::write_vtu_with_fields(&path, &mesh, view.u, view.v, view.p, &fields)
                        .map_err(|err| {
                            cfd_core::CoreError::Numerical(format!(
                                "write snapshot {}: {err}",
                                path.display()
                            ))
                        })?;
                }
                if let Ok(mut guard) = collected.lock() {
                    guard.push(SnapshotData {
                        step: view.step,
                        time: view.time,
                        u: view.u.to_vec(),
                        v: view.v.to_vec(),
                        p: view.p.to_vec(),
                    });
                }
                Ok(())
            }) as SnapshotCallback)
        } else {
            None
        };
        let started = Instant::now();
        let result = solve_transient(&import.mesh, &config, control, callback.as_ref())?;
        let elapsed_seconds = started.elapsed().as_secs_f64();
        let collected = snapshots
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        if let Some(dir) = work_dir {
            if !collected.is_empty() {
                let entries: Vec<cfd_io::PvdEntry> = collected
                    .iter()
                    .map(|snapshot| cfd_io::PvdEntry {
                        timestep: snapshot.time,
                        file: format!(
                            "snapshots/{}",
                            cfd_io::snapshot_file_name(snapshot.step as u64).display()
                        ),
                    })
                    .collect();
                cfd_io::write_pvd(&dir.join("result.pvd"), &entries)?;
            }
        }
        let transient = TransientData::from_result(&result, collected);
        let final_fields =
            CaseResultData::final_fields_from_transient(definition, &import.mesh, &result);
        return Ok(CaseResultData {
            import,
            result: final_fields,
            transient: Some(transient),
            elapsed_seconds,
        });
    }
    let mut config = SteadyConfig {
        initial_velocity: definition
            .initial_velocity
            .unwrap_or(definition.inlet_velocity),
        ..SteadyConfig::from_case(definition, definition.effective_reference_velocity())
    };
    if definition.num_threads.is_none() {
        if let Some(threads) = env_threads() {
            config.num_threads = threads;
        }
    }
    config.attach_inlet_profiles(&import.mesh, definition);
    config.attach_mrf(&import.mesh, definition)?;
    config.initial_field = initial_field;
    let started = Instant::now();
    let result = solve_steady(&import.mesh, &config, control)?;
    Ok(CaseResultData {
        import,
        result,
        transient: None,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Start a case asynchronously: transition to `Running`, spawn the solve,
/// forward progress (state snapshot + `notifications/progress` when the
/// client supplied a progress token), and record the terminal state.
///
/// Returns immediately; read-only queries stay unblocked while it runs.
pub fn start_case(
    manager: SharedCaseManager,
    case_id: &str,
    timeout_seconds: u64,
    peer: Option<Peer<RoleServer>>,
    progress_token: Option<ProgressToken>,
) -> McpResult<Value> {
    start_case_with_initial(
        manager,
        case_id,
        timeout_seconds,
        peer,
        progress_token,
        None,
    )
}

/// [`start_case`] with a warm-start initial field (Phase 8 sweep
/// continuation; the field must match the case mesh cell count).
pub fn start_case_with_initial(
    manager: SharedCaseManager,
    case_id: &str,
    timeout_seconds: u64,
    peer: Option<Peer<RoleServer>>,
    progress_token: Option<ProgressToken>,
    initial_field: Option<InitialField>,
) -> McpResult<Value> {
    if timeout_seconds == 0 {
        return Err(McpError::InvalidConfig(
            "timeout_seconds must be > 0".to_owned(),
        ));
    }
    let (definition, mesh_path, work_dir, status) = {
        let mut guard = lock_manager(&manager)?;
        let record = guard.get_case(case_id)?;
        if record.state != CaseState::Created {
            return Err(McpError::InvalidTransition {
                from: record.state,
                to: CaseState::Running,
            });
        }
        let definition = record.definition.clone();
        let mesh_path = record.mesh_path.clone();
        let work_dir = record.work_dir.clone();
        guard.transition(case_id, CaseState::Running)?;
        let record = guard.get_case_mut(case_id)?;
        record.error = None;
        record.progress = None;
        record.result = None;
        (definition, mesh_path, work_dir, record.status_json())
    };

    // Progress total: outer iterations (steady) or time steps (transient).
    let max_iterations = match (definition.solver, definition.time_step, definition.end_time) {
        (SolverKind::Transient, Some(dt), Some(end)) if dt > 0.0 => {
            ((end / dt).round() as u64).max(1)
        }
        _ => definition.max_iterations.max(1),
    };
    let progress_manager = Arc::clone(&manager);
    let progress_case_id = case_id.to_owned();
    let runtime = tokio::runtime::Handle::current();
    let control = SolveControl::with_progress(Arc::new(move |progress| {
        if let Ok(mut guard) = progress_manager.lock() {
            if let Ok(record) = guard.get_case_mut(&progress_case_id) {
                record.progress = Some(ProgressSnapshot {
                    iteration: progress.iteration,
                    residual: progress.residual,
                    fraction: progress
                        .fraction
                        .or(Some(progress.iteration as f64 / max_iterations as f64)),
                });
            }
        }
        if let (Some(peer), Some(token)) = (&peer, &progress_token) {
            if progress.iteration == 1
                || progress.iteration % PROGRESS_NOTIFY_EVERY == 0
                || progress.iteration == max_iterations
            {
                let peer = peer.clone();
                let token = token.clone();
                let message = match progress.residual {
                    Some(residual) => {
                        format!("iteration {} residual {residual:.3e}", progress.iteration)
                    }
                    None => format!("iteration {}", progress.iteration),
                };
                runtime.spawn(async move {
                    let _ = peer
                        .notify_progress(
                            ProgressNotificationParam::new(token, progress.iteration as f64)
                                .with_total(max_iterations as f64)
                                .with_message(message),
                        )
                        .await;
                });
            }
        }
    }));
    {
        let mut guard = lock_manager(&manager)?;
        let record = guard.get_case_mut(case_id)?;
        record.control = Some(control.clone());
        let _ = persist_summary(record);
    }

    let task_manager = Arc::clone(&manager);
    let task_case_id = case_id.to_owned();
    tokio::spawn(async move {
        let solve_definition = definition;
        let solve_mesh_path = mesh_path;
        let solve_work_dir = work_dir.clone();
        let outcome = run_blocking(control.clone(), timeout_seconds, move |control| {
            solve_case_blocking_with_initial(
                &solve_definition,
                &solve_mesh_path,
                Some(&solve_work_dir),
                control,
                initial_field,
            )
        })
        .await;
        let mut guard = match task_manager.lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };
        let Ok(record) = guard.get_case_mut(&task_case_id) else {
            return;
        };
        match outcome {
            Ok(data) => {
                // Persist the field next to case.toml/summary.json.
                let vtu_path = work_dir.join("result.vtu");
                let turbulence_fields: Vec<(&str, &[f64])> = match &data.result.turbulence {
                    Some(t) => vec![("k", &t.k), ("omega", &t.omega), ("nut", &t.nut)],
                    None => Vec::new(),
                };
                if let Err(err) = cfd_io::write_vtu_with_fields(
                    &vtu_path,
                    &data.import.mesh,
                    &data.result.u,
                    &data.result.v,
                    &data.result.p,
                    &turbulence_fields,
                ) {
                    eprintln!(
                        "openflow-mcp: failed to write {}: {err}",
                        vtu_path.display()
                    );
                }
                record.result = Some(Arc::new(data));
                record.state = CaseState::Completed;
                record.error = None;
            }
            Err(err) => {
                let cancelled = control.is_cancelled()
                    && matches!(err, McpError::Core(cfd_core::CoreError::Cancelled));
                record.state = if cancelled {
                    CaseState::Cancelled
                } else {
                    CaseState::Failed
                };
                record.error = Some(err.to_json());
            }
        }
        let _ = persist_summary(record);
    });
    Ok(status)
}

/// Request cancellation of a running case (or cancel a created one).
/// A running case transitions to `Cancelled` when the solver observes the
/// token at its next iteration boundary; poll `get_case_status`.
pub fn cancel_case(manager: &SharedCaseManager, case_id: &str) -> McpResult<Value> {
    let mut guard = lock_manager(manager)?;
    let record = guard.get_case(case_id)?;
    match record.state {
        CaseState::Running => {
            if let Some(control) = &record.control {
                control.cancel();
            }
            Ok(record.status_json())
        }
        CaseState::Created => {
            guard.transition(case_id, CaseState::Cancelled)?;
            let record = guard.get_case_mut(case_id)?;
            record.error =
                Some(McpError::InvalidConfig("cancelled before start".to_owned()).to_json());
            let _ = persist_summary(record);
            Ok(record.status_json())
        }
        state => Err(McpError::InvalidTransition {
            from: state,
            to: CaseState::Cancelled,
        }),
    }
}

/// Strip traceback frames / file paths from subprocess stderr, keeping a
/// single sanitised detail line.
fn sanitise_detail(text: &str) -> String {
    for line in text.lines().rev() {
        let line = line.trim();
        if line.is_empty()
            || line.starts_with("Traceback")
            || line.starts_with("File \"")
            || line.starts_with('^')
        {
            continue;
        }
        let mut detail: String = line.chars().take(300).collect();
        if line.chars().count() > 300 {
            detail.push('…');
        }
        return detail;
    }
    "no diagnostic output".to_owned()
}

/// Structured error for an unusable Python package import.
pub fn python_package_unavailable_error(
    python: &PythonInterpreter,
    package: &'static str,
    detail: &str,
) -> McpError {
    let tool: &'static str = match package {
        "gmsh" => "python gmsh",
        "matplotlib" => "python matplotlib",
        _ => "python",
    };
    McpError::ExternalToolMissing {
        tool,
        hint: format!(
            "interpreter {} could not import {package} ({detail}). \
             Install the Python packages into the project venv \
             (`.venv/bin/python -m pip install gmsh matplotlib`) or point \
             OPENFLOW_PYTHON at an interpreter that has them; if the failure \
             is a missing libGLU.so.1, the system package libglu1-mesa must \
             be installed with administrator approval.",
            python.path.display()
        ),
    }
}

/// Run an embedded Python script (stdin) with JSON arguments, returning
/// its single JSON-object stdout. Enforces `timeout_seconds` by killing
/// the child process; failures are structured and traceback-free.
///
/// The script contract: print exactly one JSON object to stdout on
/// success; on a known failure print `{"error": ..., "detail": ...}` to
/// stderr and exit non-zero. Import failures use error codes
/// `gmsh_import_failed` / `matplotlib_import_failed`.
pub fn run_python_script(
    python: &PythonInterpreter,
    tool: &'static str,
    script: &str,
    args: &[String],
    timeout_seconds: u64,
) -> McpResult<Value> {
    let mut command = Command::new(&python.path);
    command
        .arg("-")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|source| McpError::ExternalToolMissing {
            tool,
            hint: format!(
                "could not launch Python interpreter {} ({source}). \
                 Set OPENFLOW_PYTHON to a valid interpreter or create the \
                 project venv (`python3 -m venv .venv && \
                 .venv/bin/python -m pip install gmsh matplotlib`).",
                python.path.display()
            ),
        })?;

    // Feed the script and drain stdout/stderr on side threads so a chatty
    // child cannot deadlock on a full pipe.
    let script_owned = script.to_owned();
    let mut stdin = child.stdin.take();
    let stdin_thread = std::thread::spawn(move || {
        if let Some(mut pipe) = stdin.take() {
            let _ = pipe.write_all(script_owned.as_bytes());
        }
    });
    let mut stdout_pipe = child.stdout.take();
    let stdout_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut pipe) = stdout_pipe.take() {
            let _ = pipe.read_to_string(&mut buf);
        }
        buf
    });
    let mut stderr_pipe = child.stderr.take();
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut pipe) = stderr_pipe.take() {
            let _ = pipe.read_to_string(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_seconds.max(1));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdin_thread.join();
                    let _ = stdout_thread.join();
                    let _ = stderr_thread.join();
                    return Err(McpError::ExternalToolFailed {
                        tool,
                        detail: format!("timed out after {timeout_seconds} s and was terminated"),
                    });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(source) => {
                return Err(McpError::ExternalToolFailed {
                    tool,
                    detail: format!("failed waiting for subprocess: {source}"),
                });
            }
        }
    };
    let _ = stdin_thread.join();
    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();

    if status.success() {
        let line = stdout
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("");
        return serde_json::from_str(line).map_err(|err| McpError::ExternalToolFailed {
            tool,
            detail: format!("subprocess returned non-JSON output ({err})"),
        });
    }

    // Structured failure reported by the script on stderr (last JSON line).
    for line in stderr.lines().rev() {
        if let Ok(value) = serde_json::from_str::<Value>(line.trim()) {
            if let Some(code) = value.get("error").and_then(Value::as_str) {
                let detail = value
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or(code)
                    .to_owned();
                return Err(match code {
                    "gmsh_import_failed" => {
                        python_package_unavailable_error(python, "gmsh", &detail)
                    }
                    "matplotlib_import_failed" => {
                        python_package_unavailable_error(python, "matplotlib", &detail)
                    }
                    _ => McpError::ExternalToolFailed {
                        tool,
                        detail: sanitise_detail(&detail),
                    },
                });
            }
        }
    }
    Err(McpError::ExternalToolFailed {
        tool,
        detail: sanitise_detail(&stderr),
    })
}

/// Absolute-or-relative path display helper for tool outputs.
pub fn path_string(path: &std::path::Path) -> String {
    PathBuf::from(path).display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PythonSource;

    #[tokio::test]
    async fn blocking_solve_returns_its_result() -> McpResult<()> {
        let value = run_blocking(SolveControl::new(), 10, |control| {
            control.check_cancelled()?;
            Ok(7_u32)
        })
        .await?;
        assert_eq!(value, 7);
        Ok(())
    }

    #[tokio::test]
    async fn timeout_cancels_the_token() {
        let control = SolveControl::new();
        let result: McpResult<()> = run_blocking(control.clone(), 1, |control| loop {
            control.check_cancelled()?;
            std::thread::sleep(Duration::from_millis(5));
        })
        .await;
        assert!(matches!(result, Err(McpError::Timeout { seconds: 1 })));
        assert!(control.is_cancelled());
    }

    fn python3() -> PythonInterpreter {
        PythonInterpreter {
            path: PathBuf::from("python3"),
            source: PythonSource::PathFallback,
        }
    }

    #[test]
    fn python_script_returns_json_object() -> McpResult<()> {
        let value = run_python_script(
            &python3(),
            "python test",
            "import json,sys; print(json.dumps({'argv': sys.argv[1:]}))",
            &["a".to_owned()],
            30,
        )?;
        assert_eq!(value["argv"][0], "a");
        Ok(())
    }

    #[test]
    fn python_import_failure_is_structured_without_traceback() {
        let script = "\
import json, sys\n\
try:\n\
    import gmsh_missing_xyz\n\
except Exception as err:\n\
    print(json.dumps({'error': 'gmsh_import_failed', 'detail': str(err)}), file=sys.stderr)\n\
    raise SystemExit(2)\n";
        let result = run_python_script(&python3(), "python gmsh", script, &[], 30);
        match result {
            Err(McpError::ExternalToolMissing { hint, .. }) => {
                assert!(hint.contains("libglu1-mesa"), "{hint}");
                assert!(hint.contains("OPENFLOW_PYTHON"), "{hint}");
                assert!(!hint.contains("Traceback"), "{hint}");
            }
            other => assert!(other.is_err(), "expected structured error, got {other:?}"),
        }
    }

    #[test]
    fn python_script_timeout_terminates_child() {
        let started = Instant::now();
        let result = run_python_script(
            &python3(),
            "python test",
            "import time; time.sleep(60)",
            &[],
            1,
        );
        assert!(matches!(result, Err(McpError::ExternalToolFailed { .. })));
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn mrf_and_transient_solves_need_a_real_mesh() {
        // Transient (Phase 4) and MRF (Phase 5) are implemented: a missing
        // mesh is an I/O error, not a not-implemented error.
        let mut definition = CaseDefinition::for_solver(SolverKind::Transient);
        definition.time_step = Some(0.01);
        definition.end_time = Some(1.0);
        let result = solve_case_blocking(
            &definition,
            std::path::Path::new("nope.msh"),
            None,
            &SolveControl::new(),
        );
        assert!(matches!(result, Err(McpError::Io(_))), "{result:?}");
        let definition = CaseDefinition {
            mrf: Some(cfd_core::MrfSettings {
                zone_name: "rotor".to_owned(),
                omega: 10.0,
                centre: [0.0, 0.0],
                rotating_wall_patches: vec!["blades".to_owned()],
            }),
            ..CaseDefinition::default()
        };
        let result = solve_case_blocking(
            &definition,
            std::path::Path::new("nope.msh"),
            None,
            &SolveControl::new(),
        );
        assert!(matches!(result, Err(McpError::Io(_))), "{result:?}");
    }
}
