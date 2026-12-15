//! Command-line entry point logic for openflow-rs.
//!
//! The CLI and the MCP layer share [`cfd_core::CaseDefinition`] and its
//! defaults verbatim; case files are parsed through `cfd-io` on both paths.
//! Commands: `default-case`, `validate-case`, `inspect-mesh` (Gmsh `.msh`
//! 4.1) and `solve` (steady SIMPLE on a Gmsh mesh, JSON summary + VTU).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cfd_core::mesh::BoundaryCondition;
use cfd_core::postprocess::{mass_balance, wall_force};
use cfd_core::simple::{solve_steady, SteadyConfig};
use cfd_core::{BoundaryKind, CaseDefinition, InletProfileKind, SolveControl, SolverKind};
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
          [--summary <summary.json>]
        Steady SIMPLE solve on a Gmsh mesh (mesh from --mesh or the case
        mesh_path, resolved relative to the case file). Prints a JSON
        summary (residuals, wall forces, backflow/mass diagnostics) and
        optionally writes the VTU field and summary file.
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
            "transient PIMPLE solve is not implemented yet (scheduled for Phase 4)".to_owned(),
        ));
    }
    let mesh_path = resolve_mesh_path(case_path, &case, mesh_arg)?;
    let import = cfd_io::read_gmsh_msh(&mesh_path, &case)?;
    let mesh = &import.mesh;

    // Spatially varying inlet profile (single distinct parabolic inlet;
    // the solver profile hook is point-based, so distinct profiles on
    // several inlets cannot be represented yet).
    let profiled: Vec<_> = case
        .boundaries
        .iter()
        .filter(|b| b.kind == BoundaryKind::Inlet && b.profile != InletProfileKind::Uniform)
        .collect();
    let inlet_profile = match profiled.as_slice() {
        [] => None,
        [only] => {
            let patch = (*only).clone();
            Some(Arc::new(move |point: [f64; 2]| patch.velocity_at(point))
                as cfd_core::simple::InletProfile)
        }
        many => {
            if many
                .iter()
                .all(|b| b.profile == many[0].profile && b.velocity == many[0].velocity)
            {
                let patch = many[0].clone();
                Some(Arc::new(move |point: [f64; 2]| patch.velocity_at(point))
                    as cfd_core::simple::InletProfile)
            } else {
                return Err(CliError::Solve(
                    "distinct parabolic profiles on multiple inlets are not supported yet"
                        .to_owned(),
                ));
            }
        }
    };

    let reference_velocity = case.effective_reference_velocity();
    let config = SteadyConfig {
        inlet_profile,
        initial_velocity: case.inlet_velocity,
        ..SteadyConfig::from_case(&case, reference_velocity)
    };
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

fn solve(args: &[String]) -> CliResult<String> {
    let mut case_path: Option<&str> = None;
    let mut mesh_arg: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut summary_path: Option<&str> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--mesh" | "--output" | "--summary" => {
                let value = iter
                    .next()
                    .map(String::as_str)
                    .ok_or_else(|| CliError::Usage(format!("{arg} expects a path")))?;
                match arg.as_str() {
                    "--mesh" => mesh_arg = Some(value),
                    "--output" => output = Some(value),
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
        cfd_io::write_vtu(Path::new(path), mesh, &result.u, &result.v, &result.p)?;
    }

    let mass = mass_balance(mesh, &result.face_flux);
    let mut wall_forces = serde_json::Map::new();
    for patch in mesh.patches() {
        if matches!(patch.bc, BoundaryCondition::Wall { .. }) {
            let force = wall_force(
                mesh,
                &patch.name,
                &result.u,
                &result.v,
                &result.p,
                case.dynamic_viscosity,
            )?;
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
    let summary = json!({
        "case": case.name,
        "solver": "steady",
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
        let mesh = "\
$MeshFormat\n4.1 0 8\n$EndMeshFormat\n\
$PhysicalNames\n5\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"top\"\n1 4 \"bottom\"\n2 5 \"fluid\"\n$EndPhysicalNames\n\
$Entities\n4 4 1 0\n1 0 0 0 0\n2 1 0 0 0\n3 1 1 0 0\n4 0 1 0 0\n\
1 0 0 0 0 1 0 1 1 2 1 -4\n2 1 0 0 1 1 0 1 2 2 2 -3\n\
3 0 1 0 1 1 0 1 3 2 3 -2\n4 0 0 0 0 1 0 1 4 2 4 -1\n\
1 0 0 0 1 1 0 1 5 4 1 2 3 4\n$EndEntities\n\
$Nodes\n1 4 1 4\n2 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n$EndNodes\n\
$Elements\n5 6 1 6\n1 1 1 1\n1 4 1\n1 2 1 1\n2 2 3\n1 3 1 1\n3 3 4\n1 4 1 1\n4 1 2\n2 1 2 2\n5 1 2 3\n6 1 3 4\n$EndElements\n";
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
    fn unknown_command_is_a_usage_error() {
        assert!(matches!(run(&args(&["bogus"])), Err(CliError::Usage(_))));
        assert!(matches!(run(&args(&["solve"])), Err(CliError::Usage(_))));
    }
}
