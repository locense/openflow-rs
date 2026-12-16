//! Phase 7 performance benchmark runner (steady SIMPLE throughput).
//!
//! Usage: phase7_bench <case> <preconditioner> <threads> <max_iter> [tol]
//!   case: cavity128 | cavity256 | cylinder25k | cylinder50k
//!   preconditioner: ic0 | jacobi | amg | auto
//! Prints one JSON line: cells, iterations, inner iterations, seconds,
//! final residual, peak RSS (Linux /proc), threads, preconditioner.

use std::path::{Path, PathBuf};
use std::time::Instant;

use cfd_core::mesh::Patch;
use cfd_core::simple::SteadyConfig;
use cfd_core::{
    solve_steady, BoundaryCondition, CaseDefinition, PreconditionerKind, SolveControl,
    UnstructuredMesh,
};
use serde_json::json;

fn cavity(n: usize) -> Result<UnstructuredMesh, Box<dyn std::error::Error>> {
    let wall = BoundaryCondition::Wall {
        velocity: [0.0, 0.0],
    };
    Ok(UnstructuredMesh::quad_grid(
        n,
        n,
        [
            Patch::new("west", wall),
            Patch::new("east", wall),
            Patch::new("south", wall),
            Patch::new(
                "lid",
                BoundaryCondition::Wall {
                    velocity: [1.0, 0.0],
                },
            ),
        ],
        |x, y| [x, y],
    )?)
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let case_name = args.get(1).map(String::as_str).unwrap_or("cavity128");
    let precond_name = args.get(2).map(String::as_str).unwrap_or("ic0");
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let max_iter: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(200);
    let tol: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1.0e-6);
    let preconditioner = match precond_name {
        "ic0" => PreconditionerKind::Ic0,
        "jacobi" => PreconditionerKind::Jacobi,
        "amg" => PreconditionerKind::Amg,
        "auto" => PreconditionerKind::Auto,
        other => return Err(format!("unknown preconditioner {other}").into()),
    };

    let (mesh, mut config) = match case_name {
        "cavity128" => (
            cavity(128)?,
            SteadyConfig {
                viscosity: 0.001,
                max_iterations: max_iter,
                residual_tolerance: tol,
                preconditioner,
                num_threads: threads,
                ..SteadyConfig::default()
            },
        ),
        "cavity256" => (
            cavity(256)?,
            SteadyConfig {
                viscosity: 0.001,
                max_iterations: max_iter,
                residual_tolerance: tol,
                preconditioner,
                num_threads: threads,
                ..SteadyConfig::default()
            },
        ),
        "cylinder25k" | "cylinder50k" => {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            let (case_file, mesh_file): (PathBuf, PathBuf) = if case_name == "cylinder25k" {
                (
                    root.join("validation/phase4/karman_re100.toml"),
                    root.join("validation/phase4/cylinder_full.msh"),
                )
            } else {
                (
                    root.join("validation/phase7/cylinder50k.toml"),
                    root.join("validation/phase7/cylinder50k.msh"),
                )
            };
            let case: CaseDefinition = cfd_io::load_case_file(&case_file)?;
            let import = cfd_io::read_gmsh_msh(&mesh_file, &case)?;
            // Steady Re=40-style solve on the full-domain mesh: mu = 0.025.
            let mut cfg = SteadyConfig {
                viscosity: 0.025,
                max_iterations: max_iter,
                residual_tolerance: tol,
                preconditioner,
                num_threads: threads,
                initial_velocity: [1.0, 0.0],
                ..SteadyConfig::default()
            };
            cfg.attach_inlet_profiles(&import.mesh, &case);
            (import.mesh, cfg)
        }
        other => return Err(format!("unknown case {other}").into()),
    };
    config.num_threads = threads;

    let started = Instant::now();
    let result = solve_steady(&mesh, &config, &SolveControl::new())?;
    let seconds = started.elapsed().as_secs_f64();
    let fin = result.final_residuals();
    println!(
        "{}",
        json!({
            "case": case_name,
            "cells": mesh.n_cells(),
            "faces": mesh.n_faces(),
            "preconditioner": precond_name,
            "threads": threads,
            "max_iterations": max_iter,
            "tolerance": tol,
            "iterations": result.iterations,
            "converged": result.converged,
            "final_residual": fin.map(|r| r.overall),
            "pressure_inner_iterations": result.pressure_inner_iterations,
            "momentum_inner_iterations": result.momentum_inner_iterations,
            "seconds": seconds,
            "peak_rss_mb": peak_rss_mb(),
            "threads_used": result.threads_used,
            "preconditioner_used": format!("{:?}", result.preconditioner_used).to_lowercase(),
            "amg_levels": result.amg_levels,
            "amg_memory_mb": result.amg_memory_bytes as f64 / 1.0e6,
            "amg_builds": result.amg_builds,
            "amg_build_seconds": result.amg_build_seconds,
            "u_checksum": result.u.iter().sum::<f64>(),
            "p_checksum": result.p.iter().sum::<f64>(),
        })
    );
    Ok(())
}
