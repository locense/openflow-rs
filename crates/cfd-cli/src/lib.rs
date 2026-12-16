//! Command-line entry point logic for openflow-rs.
//!
//! The CLI and the MCP layer share [`cfd_core::CaseDefinition`] and its
//! defaults verbatim; case files are parsed through `cfd-io` on both paths.
//! Commands: `default-case`, `validate-case`, `inspect-mesh` (Gmsh `.msh`
//! 4.1) and `solve` (steady SIMPLE or transient PIMPLE on a Gmsh mesh,
//! JSON summary + VTU; transient snapshots as `.pvd` + `step_XXXX.vtu`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cfd_core::mesh::BoundaryCondition;
use cfd_core::postprocess::{
    mass_balance, wall_force, wall_force_turbulent, wall_torque_turbulent,
};
use cfd_core::simple::{solve_steady, SteadyConfig};
use cfd_core::transient::{solve_transient, SnapshotCallback, TransientConfig, TransientResult};
use cfd_core::{CaseDefinition, SolveControl, SolverKind};
use serde_json::{json, Value};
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
    /// Numerical kernel failure.
    #[error(transparent)]
    Core(#[from] cfd_core::CoreError),
    /// Requested solve is not available in this phase / configuration.
    #[error("{0}")]
    Solve(String),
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
    inspect-mesh <mesh.msh> [--case <case.toml|case.json>]
        Parse a Gmsh .msh 4.1 mesh and print a JSON inspection summary
        (cells, patches, cell zones, mesh quality).
    solve <case.toml|case.json> [--mesh <mesh.msh>] [--output <field.vtu>]
          [--summary <summary.json>] [--output-dir <dir>]
        Steady SIMPLE or transient PIMPLE solve on a Gmsh mesh (mesh from
        --mesh or the case mesh_path, resolved relative to the case file).
        Prints a JSON summary (residuals, wall forces, backflow/mass
        diagnostics; transient: steps, CFLmax, force-history statistics)
        and optionally writes the VTU field and summary file. For
        transient cases --output-dir receives snapshots/step_XXXX.vtu,
        result.pvd and force_history.json.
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
        Some("inspect-mesh") => inspect_mesh(&args[1..]),
        Some("solve") => solve(&args[1..]),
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
        case.snapshot_interval = Some(0.1);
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

fn bc_kind_name(bc: &BoundaryCondition) -> &'static str {
    match bc {
        BoundaryCondition::Wall { .. } => "wall",
        BoundaryCondition::Inlet { .. } => "inlet",
        BoundaryCondition::PressureOutlet { .. } => "pressure_outlet",
        BoundaryCondition::Symmetry => "symmetry",
        BoundaryCondition::RotatingWall { .. } => "rotating_wall",
    }
}

fn mesh_summary_json(import: &cfd_io::GmshImport) -> Value {
    let mesh = &import.mesh;
    let (tri, quad, other) = mesh.cell_type_counts();
    let patches: Vec<Value> = mesh
        .patches()
        .iter()
        .enumerate()
        .map(|(i, patch)| {
            json!({
                "name": patch.name,
                "kind": bc_kind_name(&patch.bc),
                "faces": mesh.patch_faces(i).len(),
            })
        })
        .collect();
    let zones: Vec<Value> = import
        .cell_zones
        .iter()
        .map(|zone| json!({"name": zone.name, "cells": zone.cells.len()}))
        .collect();
    json!({
        "nodes": mesh.n_nodes(),
        "cells": mesh.n_cells(),
        "faces": mesh.n_faces(),
        "cell_types": {"tri3": tri, "quad4": quad, "other": other},
        "patches": patches,
        "cell_zones": zones,
        "total_area": mesh.total_area(),
        "max_non_orthogonality_deg": mesh.max_non_orthogonality_deg(),
        "max_aspect_ratio": mesh.max_aspect_ratio(),
    })
}

fn inspect_mesh(args: &[String]) -> CliResult<String> {
    let mut mesh_path: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--case" => {
                case_path = Some(
                    iter.next()
                        .map(String::as_str)
                        .ok_or_else(|| CliError::Usage("--case expects a path".to_owned()))?,
                );
            }
            other if mesh_path.is_none() && !other.starts_with("--") => {
                mesh_path = Some(other);
            }
            other => return Err(CliError::Usage(format!("unknown argument `{other}`"))),
        }
    }
    let mesh_path =
        mesh_path.ok_or_else(|| CliError::Usage("inspect-mesh expects a mesh path".to_owned()))?;
    let case = match case_path {
        Some(path) => cfd_io::load_case_file(Path::new(path))?,
        None => CaseDefinition::default(),
    };
    let import = cfd_io::read_gmsh_msh(Path::new(mesh_path), &case)?;
    let mut summary = mesh_summary_json(&import);
    summary["mesh_path"] = json!(mesh_path);
    serde_json::to_string_pretty(&summary).map_err(|err| CliError::Serialize(err.to_string()))
}

/// `OPENFLOW_THREADS` environment override (Phase 7), applied when
/// the case does not set `num_threads` explicitly.
fn env_threads() -> Option<usize> {
    std::env::var("OPENFLOW_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

/// Turbulence summary block (Phase 9 SST diagnostics; `null` laminar).
fn turbulence_json(
    case: &CaseDefinition,
    turbulence: Option<&cfd_core::TurbulenceResult>,
) -> Value {
    match turbulence {
        Some(t) => json!({
            "model": "k_omega_sst",
            "turbulence_intensity": case.turbulence_intensity,
            "turbulent_viscosity_ratio": case.turbulent_viscosity_ratio,
            "k_residual": t.k_residual,
            "omega_residual": t.omega_residual,
            "yplus": {
                "faces": t.yplus.faces,
                "min": t.yplus.min,
                "mean": t.yplus.mean,
                "max": t.yplus.max,
            },
            "nut_ratio_max": t.nut_ratio_max,
            "nut_ratio_mean": t.nut_ratio_mean,
        }),
        None => Value::Null,
    }
}

/// Extra VTU cell fields for SST results (`k`/`omega`/`nut`).
fn turbulence_fields(
    turbulence: Option<&cfd_core::TurbulenceResult>,
) -> Vec<(&'static str, &[f64])> {
    match turbulence {
        Some(t) => vec![("k", &t.k), ("omega", &t.omega), ("nut", &t.nut)],
        None => Vec::new(),
    }
}

/// Resolve the mesh path for a case: explicit `--mesh` wins; otherwise the
/// case `mesh_path`, resolved relative to the case file directory.
fn resolve_mesh_path(
    case_path: &Path,
    case: &CaseDefinition,
    mesh_arg: Option<&str>,
) -> CliResult<PathBuf> {
    if let Some(path) = mesh_arg {
        return Ok(PathBuf::from(path));
    }
    let mesh_path = case.mesh_path.as_deref().ok_or_else(|| {
        CliError::Usage("solve needs --mesh <mesh.msh> or mesh_path in the case file".to_owned())
    })?;
    let candidate = Path::new(mesh_path);
    if candidate.is_absolute() {
        return Ok(candidate.to_path_buf());
    }
    let base = case_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(base.join(candidate))
}

/// Outcome of running one steady mesh case (shared by the CLI `solve`
/// command and validation runners).
pub struct SteadyCaseOutcome {
    /// Normalised case definition that was solved.
    pub case: CaseDefinition,
    /// Mesh file that was read.
    pub mesh_path: PathBuf,
    /// Imported mesh with patches/zones.
    pub import: cfd_io::GmshImport,
    /// Steady solver result.
    pub result: cfd_core::simple::SteadyResult,
    /// Wall-clock solve time [s].
    pub elapsed_seconds: f64,
}

/// Load a case file + Gmsh mesh and run the steady SIMPLE solver.
/// `mesh_arg` overrides the case `mesh_path` (resolved relative to the
/// case file directory).
pub fn run_steady_case(case_path: &Path, mesh_arg: Option<&str>) -> CliResult<SteadyCaseOutcome> {
    let case = cfd_io::load_case_file(case_path)?;
    if case.solver == SolverKind::Transient {
        return Err(CliError::Solve(
            "case is transient; use run_transient_case / the solve command".to_owned(),
        ));
    }
    let mesh_path = resolve_mesh_path(case_path, &case, mesh_arg)?;
    let import = cfd_io::read_gmsh_msh(&mesh_path, &case)?;
    let mesh = &import.mesh;

    let reference_velocity = case.effective_reference_velocity();
    let mut config = SteadyConfig {
        initial_velocity: case.initial_velocity.unwrap_or(case.inlet_velocity),
        ..SteadyConfig::from_case(&case, reference_velocity)
    };
    if case.num_threads.is_none() {
        if let Some(threads) = env_threads() {
            config.num_threads = threads;
        }
    }
    config.attach_inlet_profiles(mesh, &case);
    config.attach_mrf(mesh, &case)?;
    let control = SolveControl::new();
    let started = std::time::Instant::now();
    let result = solve_steady(mesh, &config, &control)?;
    let elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(SteadyCaseOutcome {
        case,
        mesh_path,
        import,
        result,
        elapsed_seconds,
    })
}

/// Outcome of running one transient mesh case.
pub struct TransientCaseOutcome {
    /// Normalised case definition that was solved.
    pub case: CaseDefinition,
    /// Mesh file that was read.
    pub mesh_path: PathBuf,
    /// Imported mesh with patches/zones.
    pub import: cfd_io::GmshImport,
    /// Transient solver result (final fields, force/step history).
    pub result: TransientResult,
    /// Wall-clock solve time [s].
    pub elapsed_seconds: f64,
    /// Snapshot entries written under `output_dir` (empty without one).
    pub snapshot_entries: Vec<cfd_io::PvdEntry>,
    /// Directory snapshots/PVD/force history were written to, if any.
    pub output_dir: Option<PathBuf>,
}

/// Load a case file + Gmsh mesh and run the transient PIMPLE solver.
/// When `output_dir` is given and the case sets `snapshot_interval`,
/// snapshots are written to `<output_dir>/snapshots/step_XXXX.vtu` with
/// a `<output_dir>/result.pvd` collection and `force_history.json`.
pub fn run_transient_case(
    case_path: &Path,
    mesh_arg: Option<&str>,
    output_dir: Option<&Path>,
) -> CliResult<TransientCaseOutcome> {
    let case = cfd_io::load_case_file(case_path)?;
    if case.solver != SolverKind::Transient {
        return Err(CliError::Solve(
            "case is steady; use run_steady_case / the solve command".to_owned(),
        ));
    }
    let mesh_path = resolve_mesh_path(case_path, &case, mesh_arg)?;
    let import = cfd_io::read_gmsh_msh(&mesh_path, &case)?;
    let mut config = TransientConfig::from_case(&case)?;
    if case.num_threads.is_none() {
        if let Some(threads) = env_threads() {
            config.num_threads = threads;
        }
    }
    config.attach_inlet_profiles(&import.mesh, &case);
    config.attach_mrf(&import.mesh, &case)?;

    let entries = Arc::new(std::sync::Mutex::new(Vec::<cfd_io::PvdEntry>::new()));
    let callback: Option<SnapshotCallback> = output_dir.map(|dir| {
        let dir = dir.to_path_buf();
        let mesh = import.mesh.clone();
        let entries = Arc::clone(&entries);
        Arc::new(move |view: cfd_core::SnapshotView<'_>| {
            let file_name = cfd_io::snapshot_file_name(view.step as u64);
            let path = dir.join("snapshots").join(&file_name);
            let fields: Vec<(&str, &[f64])> = match (view.k, view.omega, view.nut) {
                (Some(k), Some(omega), Some(nut)) => vec![("k", k), ("omega", omega), ("nut", nut)],
                _ => Vec::new(),
            };
            cfd_io::write_vtu_with_fields(&path, &mesh, view.u, view.v, view.p, &fields).map_err(
                |err| {
                    cfd_core::CoreError::Numerical(format!(
                        "write snapshot {}: {err}",
                        path.display()
                    ))
                },
            )?;
            if let Ok(mut guard) = entries.lock() {
                guard.push(cfd_io::PvdEntry {
                    timestep: view.time,
                    file: format!("snapshots/{}", file_name.display()),
                });
            }
            Ok(())
        }) as SnapshotCallback
    });

    let control = SolveControl::new();
    let started = std::time::Instant::now();
    let result = solve_transient(&import.mesh, &config, &control, callback.as_ref())?;
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let snapshot_entries = entries
        .lock()
        .map(|guard| guard.clone())
        .unwrap_or_default();
    if let Some(dir) = output_dir {
        std::fs::create_dir_all(dir).map_err(|source| {
            CliError::Io(cfd_io::IoError::Fs {
                path: dir.to_path_buf(),
                source,
            })
        })?;
        if !snapshot_entries.is_empty() {
            cfd_io::write_pvd(&dir.join("result.pvd"), &snapshot_entries)?;
        }
        let history: Vec<Value> = result
            .force_history
            .iter()
            .map(|sample| {
                json!({
                    "step": sample.step, "time": sample.time,
                    "fx": sample.fx, "fy": sample.fy,
                    "cd": sample.cd, "cl": sample.cl,
                })
            })
            .collect();
        let history_path = dir.join("force_history.json");
        std::fs::write(
            &history_path,
            serde_json::to_string_pretty(&json!({
                "force_patch": result.force_patch,
                "samples": history,
            }))
            .map_err(|err| CliError::Serialize(err.to_string()))?,
        )
        .map_err(|source| {
            CliError::Io(cfd_io::IoError::Fs {
                path: history_path,
                source,
            })
        })?;
    }
    Ok(TransientCaseOutcome {
        case,
        mesh_path,
        import,
        result,
        elapsed_seconds,
        snapshot_entries,
        output_dir: output_dir.map(Path::to_path_buf),
    })
}

fn solve_transient_command(
    case_path: &str,
    mesh_arg: Option<&str>,
    output: Option<&str>,
    summary_path: Option<&str>,
    output_dir: Option<&str>,
) -> CliResult<String> {
    let outcome = run_transient_case(Path::new(case_path), mesh_arg, output_dir.map(Path::new))?;
    let TransientCaseOutcome {
        case,
        mesh_path,
        import,
        result,
        elapsed_seconds: elapsed,
        snapshot_entries,
        output_dir,
    } = outcome;
    let mesh = &import.mesh;
    let reference_velocity = case.effective_reference_velocity();
    if let Some(path) = output {
        cfd_io::write_vtu_with_fields(
            Path::new(path),
            mesh,
            &result.u,
            &result.v,
            &result.p,
            &turbulence_fields(result.turbulence.as_ref()),
        )?;
    }
    let mass = mass_balance(mesh, &result.face_flux);
    let mut wall_forces = serde_json::Map::new();
    for patch in mesh.patches() {
        if patch.bc.is_wall() {
            let force = if result.turbulence.is_some() {
                wall_force_turbulent(
                    mesh,
                    &patch.name,
                    &result.u,
                    &result.v,
                    &result.p,
                    case.density,
                    case.dynamic_viscosity,
                )?
            } else {
                wall_force(
                    mesh,
                    &patch.name,
                    &result.u,
                    &result.v,
                    &result.p,
                    case.dynamic_viscosity,
                )?
            };
            wall_forces.insert(
                patch.name.clone(),
                json!({
                    "force": force.force,
                    "pressure_force": force.pressure_force,
                    "viscous_force": force.viscous_force,
                    "cd": force.drag_coefficient(
                        case.density, reference_velocity, case.reference_length),
                    "cl": force.lift_coefficient(
                        case.density, reference_velocity, case.reference_length),
                }),
            );
        }
    }
    let fin = result.step_history.last();
    let (cd_mean, cl_min, cl_max) = if result.force_history.is_empty() {
        (None, None, None)
    } else {
        let n = result.force_history.len() as f64;
        (
            Some(result.force_history.iter().map(|s| s.cd).sum::<f64>() / n),
            Some(
                result
                    .force_history
                    .iter()
                    .map(|s| s.cl)
                    .fold(f64::INFINITY, f64::min),
            ),
            Some(
                result
                    .force_history
                    .iter()
                    .map(|s| s.cl)
                    .fold(f64::NEG_INFINITY, f64::max),
            ),
        )
    };
    let time_average_json = result.time_average.as_ref().map(|avg| {
        json!({
            "start": avg.start, "end": avg.end, "midpoint": avg.midpoint,
            "samples": avg.samples, "weight": avg.weight,
            "backflow_fraction_mean": avg.backflow_fraction_mean,
            "first_half_samples": avg.first_half.as_ref().map(|h| h.samples),
            "second_half_samples": avg.second_half.as_ref().map(|h| h.samples),
        })
    });
    let summary = json!({
        "case": case.name,
        "solver": "transient",
        "time_scheme": format!("{:?}", result.time_scheme),
        "mesh_path": mesh_path.display().to_string(),
        "mesh": mesh_summary_json(&import),
        "density": case.density,
        "dynamic_viscosity": case.dynamic_viscosity,
        "inlet_velocity": case.inlet_velocity,
        "reference_velocity": reference_velocity,
        "reference_length": case.reference_length,
        "steps": result.steps,
        "time_step": result.time_step,
        "end_time": result.end_time,
        "converged_steps": result.converged_steps,
        "total_outer_iterations": result.total_outer_iterations,
        "cfl_max": result.cfl_max,
        "residuals": fin.map(|step| json!({
            "continuity": step.residuals.continuity,
            "momentum_u": step.residuals.momentum_u,
            "momentum_v": step.residuals.momentum_v,
            "overall": step.residuals.overall,
        })),
        "pressure_inner_iterations": result.pressure_inner_iterations,
        "momentum_inner_iterations": result.momentum_inner_iterations,
        "non_orthogonal_correctors_used": result.non_orthogonal_correctors_used,
        "performance": {
            "threads_used": result.threads_used,
            "preconditioner_used": format!("{:?}", result.preconditioner_used).to_lowercase(),
            "amg_levels": result.amg_levels,
            "amg_memory_bytes": result.amg_memory_bytes,
            "amg_builds": result.amg_builds,
            "amg_build_seconds": result.amg_build_seconds,
        },
        "adaptive_dt": result.adaptive_dt,
        "dt_min": result.dt_min,
        "dt_max": result.dt_max,
        "dt_history": result.step_history.iter().map(|s| s.dt).collect::<Vec<_>>(),
        "cfl_history": result.step_history.iter().map(|s| s.cfl_max).collect::<Vec<_>>(),
        "backflow": {
            "outlet_faces": result.backflow.outlet_faces,
            "backflow_faces": result.backflow.backflow_faces,
            "backflow_fraction": result.backflow.backflow_fraction,
            "backflow_area_fraction": result.backflow.backflow_area_fraction,
            "max_backflow_fraction": result.max_backflow_fraction,
        },
        "mass_balance": {
            "net_flux": mass.net_flux,
            "gross_flux": mass.gross_flux,
            "relative_imbalance": mass.relative_imbalance,
            "inlet_flow": mass.inlet_flow,
            "outlet_flow": mass.outlet_flow,
        },
        "wall_forces": wall_forces,
        "turbulence": turbulence_json(&case, result.turbulence.as_ref()),
        "force_patch": result.force_patch,
        "force_history": {
            "samples": result.force_history.len(),
            "cd_mean": cd_mean,
            "cl_min": cl_min,
            "cl_max": cl_max,
        },
        "time_average": time_average_json,
        "snapshots_taken": result.snapshots_taken,
        "snapshot_entries": snapshot_entries.iter().map(|e| json!({
            "timestep": e.timestep, "file": e.file,
        })).collect::<Vec<_>>(),
        "output_dir": output_dir.map(|dir| dir.display().to_string()),
        "output_vtu": output,
        "elapsed_seconds": elapsed,
    });
    let text = serde_json::to_string_pretty(&summary)
        .map_err(|err| CliError::Serialize(err.to_string()))?;
    if let Some(path) = summary_path {
        std::fs::write(path, format!("{text}\n")).map_err(|source| {
            CliError::Io(cfd_io::IoError::Fs {
                path: PathBuf::from(path),
                source,
            })
        })?;
    }
    Ok(text)
}

fn solve(args: &[String]) -> CliResult<String> {
    let mut case_path: Option<&str> = None;
    let mut mesh_arg: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut summary_path: Option<&str> = None;
    let mut output_dir: Option<&str> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--mesh" | "--output" | "--summary" | "--output-dir" => {
                let value = iter
                    .next()
                    .map(String::as_str)
                    .ok_or_else(|| CliError::Usage(format!("{arg} expects a path")))?;
                match arg.as_str() {
                    "--mesh" => mesh_arg = Some(value),
                    "--output" => output = Some(value),
                    "--output-dir" => output_dir = Some(value),
                    _ => summary_path = Some(value),
                }
            }
            other if case_path.is_none() && !other.starts_with("--") => {
                case_path = Some(other);
            }
            other => return Err(CliError::Usage(format!("unknown argument `{other}`"))),
        }
    }
    let case_path =
        case_path.ok_or_else(|| CliError::Usage("solve expects a case file path".to_owned()))?;
    let peek = cfd_io::load_case_file(Path::new(case_path))?;
    if peek.solver == SolverKind::Transient {
        return solve_transient_command(case_path, mesh_arg, output, summary_path, output_dir);
    }
    let SteadyCaseOutcome {
        case,
        mesh_path,
        import,
        result,
        elapsed_seconds: elapsed,
    } = run_steady_case(Path::new(case_path), mesh_arg)?;
    let mesh = &import.mesh;
    let reference_velocity = case.effective_reference_velocity();

    if let Some(path) = output {
        cfd_io::write_vtu_with_fields(
            Path::new(path),
            mesh,
            &result.u,
            &result.v,
            &result.p,
            &turbulence_fields(result.turbulence.as_ref()),
        )?;
    }

    let mass = mass_balance(mesh, &result.face_flux);
    let mut wall_forces = serde_json::Map::new();
    for patch in mesh.patches() {
        if patch.bc.is_wall() {
            let force = if result.turbulence.is_some() {
                wall_force_turbulent(
                    mesh,
                    &patch.name,
                    &result.u,
                    &result.v,
                    &result.p,
                    case.density,
                    case.dynamic_viscosity,
                )?
            } else {
                wall_force(
                    mesh,
                    &patch.name,
                    &result.u,
                    &result.v,
                    &result.p,
                    case.dynamic_viscosity,
                )?
            };
            wall_forces.insert(
                patch.name.clone(),
                json!({
                    "force": force.force,
                    "pressure_force": force.pressure_force,
                    "viscous_force": force.viscous_force,
                    "cd": force.drag_coefficient(
                        case.density, reference_velocity, case.reference_length),
                    "cl": force.lift_coefficient(
                        case.density, reference_velocity, case.reference_length),
                }),
            );
        }
    }
    let fin = result.final_residuals();
    let mut wall_torques = serde_json::Map::new();
    for patch in mesh.patches() {
        if patch.bc.is_wall() {
            let rotation = cfd_core::postprocess::WallRotation {
                centre: case.mrf.as_ref().map(|m| m.centre).unwrap_or([0.0, 0.0]),
                omega: 0.0,
            };
            let torque = if result.turbulence.is_some() {
                wall_torque_turbulent(
                    mesh,
                    &patch.name,
                    &result.u,
                    &result.v,
                    &result.p,
                    case.density,
                    case.dynamic_viscosity,
                    rotation,
                )?
            } else {
                cfd_core::postprocess::wall_torque(
                    mesh,
                    &patch.name,
                    &result.u,
                    &result.v,
                    &result.p,
                    case.dynamic_viscosity,
                    rotation,
                )?
            };
            wall_torques.insert(patch.name.clone(), json!(torque));
        }
    }
    let summary = json!({
        "case": case.name,
        "solver": "steady",
        "mrf": case.mrf.as_ref().map(|m| json!({
            "zone_name": m.zone_name, "omega": m.omega, "centre": m.centre,
            "rotating_wall_patches": m.rotating_wall_patches,
        })),
        "wall_torques": wall_torques,
        "mesh_path": mesh_path.display().to_string(),
        "mesh": mesh_summary_json(&import),
        "density": case.density,
        "dynamic_viscosity": case.dynamic_viscosity,
        "inlet_velocity": case.inlet_velocity,
        "reference_velocity": reference_velocity,
        "reference_length": case.reference_length,
        "converged": result.converged,
        "iterations": result.iterations,
        "residuals": fin.map(|r| json!({
            "continuity": r.continuity,
            "momentum_u": r.momentum_u,
            "momentum_v": r.momentum_v,
            "overall": r.overall,
        })),
        "pressure_inner_iterations": result.pressure_inner_iterations,
        "momentum_inner_iterations": result.momentum_inner_iterations,
        "non_orthogonal_correctors_used": result.non_orthogonal_correctors_used,
        "performance": {
            "threads_used": result.threads_used,
            "preconditioner_used": format!("{:?}", result.preconditioner_used).to_lowercase(),
            "amg_levels": result.amg_levels,
            "amg_memory_bytes": result.amg_memory_bytes,
            "amg_builds": result.amg_builds,
            "amg_build_seconds": result.amg_build_seconds,
        },
        "backflow": {
            "outlet_faces": result.backflow.outlet_faces,
            "backflow_faces": result.backflow.backflow_faces,
            "backflow_fraction": result.backflow.backflow_fraction,
            "backflow_area_fraction": result.backflow.backflow_area_fraction,
        },
        "mass_balance": {
            "net_flux": mass.net_flux,
            "gross_flux": mass.gross_flux,
            "relative_imbalance": mass.relative_imbalance,
            "inlet_flow": mass.inlet_flow,
            "outlet_flow": mass.outlet_flow,
        },
        "wall_forces": wall_forces,
        "turbulence": turbulence_json(&case, result.turbulence.as_ref()),
        "output_vtu": output,
        "elapsed_seconds": elapsed,
    });
    let text = serde_json::to_string_pretty(&summary)
        .map_err(|err| CliError::Serialize(err.to_string()))?;
    if let Some(path) = summary_path {
        std::fs::write(path, format!("{text}\n")).map_err(|source| {
            CliError::Io(cfd_io::IoError::Fs {
                path: PathBuf::from(path),
                source,
            })
        })?;
    }
    Ok(text)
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

    const TINY_MSH: &str = "\
$MeshFormat\n4.1 0 8\n$EndMeshFormat\n\
$PhysicalNames\n5\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"top\"\n1 4 \"bottom\"\n2 5 \"fluid\"\n$EndPhysicalNames\n\
$Entities\n4 4 1 0\n1 0 0 0 0\n2 1 0 0 0\n3 1 1 0 0\n4 0 1 0 0\n\
1 0 0 0 0 1 0 1 1 2 1 -4\n2 1 0 0 1 1 0 1 2 2 2 -3\n\
3 0 1 0 1 1 0 1 3 2 3 -2\n4 0 0 0 0 1 0 1 4 2 4 -1\n\
1 0 0 0 1 1 0 1 5 4 1 2 3 4\n$EndEntities\n\
$Nodes\n1 4 1 4\n2 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n$EndNodes\n\
$Elements\n5 6 1 6\n1 1 1 1\n1 4 1\n1 2 1 1\n2 2 3\n1 3 1 1\n3 3 4\n1 4 1 1\n4 1 2\n2 1 2 2\n5 1 2 3\n6 1 3 4\n$EndElements\n";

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
    fn solve_and_inspect_mesh_end_to_end_on_tiny_gmsh() -> TestResult {
        // Real CLI path: case.toml + Gmsh .msh -> summary JSON + VTU.
        let dir = std::env::temp_dir().join("openflow-rs-cli-solve-test");
        std::fs::create_dir_all(&dir)?;
        let mesh = TINY_MSH;
        std::fs::write(dir.join("tiny.msh"), mesh)?;
        std::fs::write(
            dir.join("case.toml"),
            "name = \"tiny\"\nmesh_path = \"tiny.msh\"\nmax_iterations = 5\n",
        )?;
        let case = dir.join("case.toml");
        let case_arg = case.to_string_lossy().into_owned();
        let vtu = dir.join("field.vtu");
        let vtu_arg = vtu.to_string_lossy().into_owned();
        let out = run(&args(&["solve", &case_arg, "--output", &vtu_arg]))?;
        let summary: Value = serde_json::from_str(&out)?;
        assert_eq!(summary["case"], "tiny");
        assert_eq!(summary["mesh"]["cells"], 2);
        assert!(summary["wall_forces"].get("bottom").is_some());
        assert!(summary["backflow"].get("backflow_faces").is_some());
        let vtu_text = std::fs::read_to_string(&vtu)?;
        assert!(vtu_text.contains("NumberOfCells=\"2\""));
        let mesh_arg = dir.join("tiny.msh").to_string_lossy().into_owned();
        let inspected = run(&args(&["inspect-mesh", &mesh_arg]))?;
        let inspected: Value = serde_json::from_str(&inspected)?;
        assert_eq!(inspected["cell_types"]["tri3"], 2);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn transient_solve_writes_pvd_snapshots_and_force_history() -> TestResult {
        // Reuse the tiny Gmsh mesh: transient PIMPLE through the CLI path
        // must produce step_XXXX.vtu snapshots + result.pvd + force history.
        let dir = std::env::temp_dir().join("openflow-rs-cli-transient-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("tiny.msh"), TINY_MSH)?;
        std::fs::write(
            dir.join("case.toml"),
            "name = \"tiny-transient\"\nmesh_path = \"tiny.msh\"\nsolver = \"transient\"\n\
             time_step = 0.1\nend_time = 0.5\nsnapshot_interval = 0.2\n\
             force_patch = \"bottom\"\nmax_iterations = 20\nresidual_tolerance = 1e-4\n",
        )?;
        let case_arg = dir.join("case.toml").to_string_lossy().into_owned();
        let out_dir = dir.join("out");
        let out_arg = out_dir.to_string_lossy().into_owned();
        let out = run(&args(&["solve", &case_arg, "--output-dir", &out_arg]))?;
        let summary: Value = serde_json::from_str(&out)?;
        assert_eq!(summary["solver"], "transient");
        assert_eq!(summary["steps"], 5);
        assert_eq!(summary["force_history"]["samples"], 6);
        assert!(summary["cfl_max"].as_f64().unwrap_or(0.0) > 0.0);
        let pvd = std::fs::read_to_string(out_dir.join("result.pvd"))?;
        assert!(pvd.contains("snapshots/step_0000.vtu"), "{pvd}");
        assert!(out_dir.join("snapshots/step_0005.vtu").is_file());
        assert!(out_dir.join("force_history.json").is_file());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn unknown_command_is_a_usage_error() {
        assert!(matches!(run(&args(&["bogus"])), Err(CliError::Usage(_))));
        assert!(matches!(run(&args(&["solve"])), Err(CliError::Usage(_))));
    }
}
