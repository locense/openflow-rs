//! Phase 7 quantitative validation runner.
//!
//! Modes:
//! - `couette-var`: startup planar Couette (ny=320, nu=0.1, moving top
//!   wall) with a prescribed genuinely variable dt sequence
//!   (alternating ratios x1.3/x0.85/x1.25/x0.9/x1.15/x0.8 around a
//!   base dt, clamped to [0.5, 2] x base, scaled to sum to t=1) for
//!   base dt = 0.04..0.005. L2 error vs the analytic series; the
//!   fitted order against mean dt must be ~2 for strict variable-step
//!   BDF2.
//! - `adaptive-cylinder --mesh <msh> [--end 10] [--target-cfl 8]`:
//!   full-domain cylinder Re=100 with the adaptive CFL controller;
//!   reports dt/CFL histories and statistics.
//!
//! `scripts/validate_phase7.py` drives this plus `phase7_bench`,
//! checks the gates, writes `validation/phase7.json` and the speedup
//! figure.

use std::path::PathBuf;
use std::sync::Arc;

use cfd_core::mesh::{BoundaryCondition, Patch};
use cfd_core::transient::{solve_transient, TransientConfig};
use cfd_core::{
    BoundaryKind, BoundaryPatchDefinition, CaseDefinition, SolveControl, SolverKind, TimeScheme,
    UnstructuredMesh,
};
use serde_json::{json, Value};

fn couette_analytic(y: f64, t: f64, nu: f64) -> f64 {
    let mut u = y;
    for n in 1..=400 {
        let nf = n as f64;
        u += 2.0 * (-1f64).powi(n) / (nf * std::f64::consts::PI)
            * (nf * std::f64::consts::PI * y).sin()
            * (-nf * nf * std::f64::consts::PI.powi(2) * nu * t).exp();
    }
    u
}

fn variable_sequence(base_dt: f64, end_time: f64) -> Vec<f64> {
    let ratios = [1.3, 0.85, 1.25, 0.9, 1.15, 0.8];
    let mut sequence = Vec::new();
    let mut dt = base_dt;
    let mut total = 0.0;
    let mut k = 0;
    while total + dt < end_time {
        sequence.push(dt);
        total += dt;
        dt = (dt * ratios[k % ratios.len()]).clamp(base_dt * 0.5, base_dt * 2.0);
        k += 1;
    }
    sequence.push(end_time - total);
    sequence
}

fn couette_var() -> Result<Value, Box<dyn std::error::Error>> {
    let nu = 0.1;
    let ny = 320_usize;
    let mesh = UnstructuredMesh::quad_grid(
        1,
        ny,
        [
            Patch::new("west", BoundaryCondition::Symmetry),
            Patch::new("east", BoundaryCondition::Symmetry),
            Patch::new(
                "south",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "north",
                BoundaryCondition::Wall {
                    velocity: [1.0, 0.0],
                },
            ),
        ],
        |x, y| [x, y],
    )?;
    let mut runs = Vec::new();
    for base_dt in [0.04_f64, 0.02, 0.01, 0.005] {
        let sequence = variable_sequence(base_dt, 1.0);
        let config = TransientConfig {
            viscosity: nu,
            time_scheme: TimeScheme::Bdf2,
            time_step: base_dt,
            end_time: 1.0,
            dt_sequence: Some(sequence.clone()),
            outer_iterations: 20,
            residual_tolerance: 1.0e-8,
            momentum_inner_tolerance: 1.0e-9,
            momentum_under_relaxation: 1.0,
            pressure_under_relaxation: 1.0,
            num_threads: 1,
            ..TransientConfig::default()
        };
        let result = solve_transient(&mesh, &config, &SolveControl::new(), None)?;
        let mut l2 = 0.0;
        let mut linf = 0.0_f64;
        for (i, centre) in mesh.cell_centres().iter().enumerate() {
            let err = result.u[i] - couette_analytic(centre[1], 1.0, nu);
            l2 += err * err / ny as f64;
            linf = linf.max(err.abs());
        }
        let ratios: Vec<f64> = sequence.windows(2).map(|pair| pair[1] / pair[0]).collect();
        runs.push(json!({
            "base_dt": base_dt,
            "steps": result.steps,
            "mean_dt": 1.0 / result.steps as f64,
            "dt_min": result.dt_min,
            "dt_max": result.dt_max,
            "ratio_min": ratios.iter().copied().fold(f64::INFINITY, f64::min),
            "ratio_max": ratios.iter().copied().fold(0.0, f64::max),
            "l2_error": l2.sqrt(),
            "linf_error": linf,
            "end_time": result.end_time,
        }));
        eprintln!(
            "couette-var base_dt={base_dt} steps={} l2={:.6e}",
            result.steps,
            l2.sqrt()
        );
    }
    Ok(json!({
        "nu": nu,
        "ny": ny,
        "end_time": 1.0,
        "sequence_design": "dt_1 = base_dt; dt_{k+1} = clamp(dt_k * ratio_k, 0.5*base, 2*base) with ratios cycling [1.3, 0.85, 1.25, 0.9, 1.15, 0.8]; final step truncated to sum exactly to t=1",
        "runs": runs,
    }))
}

fn adaptive_cylinder(args: &[String]) -> Result<Value, Box<dyn std::error::Error>> {
    let mut mesh_path = PathBuf::new();
    let mut end_time = 10.0_f64;
    let mut target_cfl = 8.0_f64;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let value = iter.next().ok_or("missing argument value")?;
        match arg.as_str() {
            "--mesh" => mesh_path = PathBuf::from(value),
            "--end" => end_time = value.parse()?,
            "--target-cfl" => target_cfl = value.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if mesh_path.as_os_str().is_empty() {
        return Err("adaptive-cylinder needs --mesh".into());
    }
    let mut case = CaseDefinition::for_solver(SolverKind::Transient);
    case.name = "karman-re100-adaptive".to_owned();
    case.density = 1.0;
    case.dynamic_viscosity = 0.01;
    case.inlet_velocity = [1.0, 0.0];
    case.initial_velocity = Some([1.0, 0.0]);
    case.time_scheme = TimeScheme::Bdf2;
    case.time_step = Some(0.05);
    case.end_time = Some(end_time);
    case.adaptive_dt = true;
    case.target_cfl = target_cfl;
    case.min_dt = Some(0.002);
    case.max_dt = Some(0.1);
    case.max_growth_factor = 1.2;
    case.force_patch = Some("cylinder".to_owned());
    case.max_iterations = 40;
    case.residual_tolerance = 1.0e-6;
    case.momentum_under_relaxation = 0.8;
    case.pressure_under_relaxation = 0.4;
    case.reference_length = 1.0;
    case.reference_velocity = Some(1.0);
    case.boundaries = vec![
        BoundaryPatchDefinition {
            name: "inlet".to_owned(),
            kind: BoundaryKind::Inlet,
            velocity: [1.0, 0.0],
            ..BoundaryPatchDefinition::default()
        },
        BoundaryPatchDefinition {
            name: "outlet".to_owned(),
            kind: BoundaryKind::PressureOutlet,
            ..BoundaryPatchDefinition::default()
        },
        BoundaryPatchDefinition {
            name: "symmetry_bottom".to_owned(),
            kind: BoundaryKind::Symmetry,
            ..BoundaryPatchDefinition::default()
        },
        BoundaryPatchDefinition {
            name: "symmetry_top".to_owned(),
            kind: BoundaryKind::Symmetry,
            ..BoundaryPatchDefinition::default()
        },
        BoundaryPatchDefinition {
            name: "cylinder".to_owned(),
            kind: BoundaryKind::Wall,
            ..BoundaryPatchDefinition::default()
        },
    ];
    case.normalize();
    case.validate()?;
    let import = cfd_io::read_gmsh_msh(&mesh_path, &case)?;
    let mesh = &import.mesh;
    let mut config = TransientConfig::from_case(&case)?;
    config.initial_field = Some(Arc::new(|point: [f64; 2]| {
        let dx = point[0] - 1.5;
        let bump = 0.2 * (-(dx * dx + point[1] * point[1]) / 0.5).exp();
        [1.0, bump]
    }));
    let started = std::time::Instant::now();
    let result = solve_transient(mesh, &config, &SolveControl::new(), None)?;
    let elapsed = started.elapsed().as_secs_f64();
    let dt_history: Vec<f64> = result.step_history.iter().map(|s| s.dt).collect();
    let cfl_history: Vec<f64> = result.step_history.iter().map(|s| s.cfl_max).collect();
    let settled_cfl: Vec<f64> = cfl_history.iter().skip(20).copied().collect();
    let cfl_mean = settled_cfl.iter().sum::<f64>() / settled_cfl.len().max(1) as f64;
    Ok(json!({
        "cells": mesh.n_cells(),
        "target_cfl": target_cfl,
        "initial_dt": 0.05,
        "min_dt_bound": 0.002,
        "max_dt_bound": 0.1,
        "max_growth_factor": 1.2,
        "end_time": result.end_time,
        "steps": result.steps,
        "fixed_dt_steps_at_0p05": (end_time / 0.05).round(),
        "dt_min": result.dt_min,
        "dt_max": result.dt_max,
        "dt_mean": end_time / result.steps as f64,
        "cfl_max": result.cfl_max,
        "cfl_mean_after_step20": cfl_mean,
        "cfl_min_after_step20": settled_cfl.iter().copied().fold(f64::INFINITY, f64::min),
        "cfl_max_after_step20": settled_cfl.iter().copied().fold(0.0, f64::max),
        "converged_steps": result.converged_steps,
        "threads_used": result.threads_used,
        "preconditioner_used": format!("{:?}", result.preconditioner_used).to_lowercase(),
        "amg_levels": result.amg_levels,
        "amg_memory_bytes": result.amg_memory_bytes,
        "amg_builds": result.amg_builds,
        "amg_build_seconds": result.amg_build_seconds,
        "max_backflow_fraction": result.max_backflow_fraction,
        "elapsed_seconds": elapsed,
        "dt_history": dt_history,
        "cfl_history": cfl_history,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = match args.first().map(String::as_str) {
        Some("couette-var") => couette_var()?,
        Some("adaptive-cylinder") => adaptive_cylinder(&args[1..])?,
        _ => {
            return Err(
                "usage: phase7_validation couette-var | adaptive-cylinder --mesh <msh> [...]"
                    .into(),
            )
        }
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
