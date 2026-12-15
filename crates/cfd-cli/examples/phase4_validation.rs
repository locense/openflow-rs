//! Phase 4 quantitative validation runner.
//!
//! Modes:
//! - `couette`: startup planar Couette (single-column mesh, symmetry
//!   sides = x-homogeneous/periodic-equivalent for the x-uniform field;
//!   moving top wall U=1, gap H=1, nu=0.1, initial rest) at ny=320 for
//!   BDF1/BDF2 over dt = 0.1..0.00625, L2/Linf error against the analytic
//!   Fourier-series solution at t=1. Prints one JSON document.
//! - `karman --mesh <full-cylinder.msh> --out-dir <dir> [--dt 0.05]
//!   [--end 150] [--outer 5] [--residual 1e-5] [--alpha-u 1.0]
//!   [--alpha-p 1.0] [--snapshot-interval 1.0] [--perturbation 0.2]`:
//!   full-domain cylinder Re=100 (D=U=rho=1, mu=0.01), uniform initial
//!   flow plus a localised transverse perturbation downstream of the
//!   cylinder to seed shedding. Writes force_history.json,
//!   snapshots/step_XXXX.vtu + result.pvd and final_field.json into
//!   out-dir; prints a JSON summary (steps, CFLmax, backflow, timing).
//!
//! `scripts/validate_phase4.py` drives this, checks the gates, writes
//! `validation/phase4.json` and the figures/GIF.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cfd_core::mesh::{BoundaryCondition, Patch};
use cfd_core::transient::{solve_transient, SnapshotCallback, TransientConfig};
use cfd_core::{
    BoundaryKind, BoundaryPatchDefinition, CaseDefinition, SolveControl, SolverKind, TimeScheme,
    UnstructuredMesh,
};
use serde_json::{json, Value};

fn couette_analytic(y: f64, t: f64, nu: f64) -> f64 {
    // u/U = eta + (2/pi) sum_n (-1)^n/n sin(n pi eta) exp(-n^2 pi^2 nu t/H^2)
    let mut u = y;
    for n in 1..=400 {
        let nf = n as f64;
        let coeff = 2.0 * (-1f64).powi(n) / (nf * std::f64::consts::PI);
        u += coeff
            * (nf * std::f64::consts::PI * y).sin()
            * (-nf * nf * std::f64::consts::PI.powi(2) * nu * t).exp();
    }
    u
}

fn couette() -> Result<Value, Box<dyn std::error::Error>> {
    let nu = 0.1;
    let t_end = 1.0;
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
    let mut schemes = serde_json::Map::new();
    for (name, scheme) in [
        ("backward_euler", TimeScheme::BackwardEuler),
        ("bdf2", TimeScheme::Bdf2),
    ] {
        let mut runs = Vec::new();
        for dt in [0.1, 0.05, 0.025, 0.0125, 0.00625] {
            let config = TransientConfig {
                viscosity: nu,
                time_scheme: scheme,
                time_step: dt,
                end_time: t_end,
                outer_iterations: 20,
                residual_tolerance: 1.0e-8,
                momentum_inner_tolerance: 1.0e-9,
                momentum_under_relaxation: 1.0,
                pressure_under_relaxation: 1.0,
                ..TransientConfig::default()
            };
            let started = std::time::Instant::now();
            let result = solve_transient(&mesh, &config, &SolveControl::new(), None)?;
            let mut l2 = 0.0;
            let mut linf = 0.0_f64;
            for (i, centre) in mesh.cell_centres().iter().enumerate() {
                let err = result.u[i] - couette_analytic(centre[1], t_end, nu);
                l2 += err * err / ny as f64;
                linf = linf.max(err.abs());
            }
            runs.push(json!({
                "dt": dt,
                "steps": result.steps,
                "l2_error": l2.sqrt(),
                "linf_error": linf,
                "converged_steps": result.converged_steps,
                "outer_per_step": result.total_outer_iterations as f64 / result.steps as f64,
                "elapsed_seconds": started.elapsed().as_secs_f64(),
            }));
            eprintln!(
                "couette {name} dt={dt} l2={:.6e}",
                runs.last()
                    .map(|r| r["l2_error"].as_f64().unwrap_or(0.0))
                    .unwrap_or(0.0)
            );
        }
        schemes.insert(name.to_owned(), json!(runs));
    }
    Ok(json!({
        "nu": nu,
        "gap_h": 1.0,
        "wall_velocity": 1.0,
        "end_time": t_end,
        "ny": ny,
        "nx": 1,
        "mesh_note": "single column, symmetry sides (zero normal flux / zero gradient) = x-homogeneous field; error at cell centres vs analytic series",
        "schemes": schemes,
    }))
}

struct KarmanArgs {
    mesh: PathBuf,
    out_dir: PathBuf,
    dt: f64,
    end: f64,
    outer: usize,
    residual: f64,
    alpha_u: f64,
    alpha_p: f64,
    snapshot_interval: f64,
    perturbation: f64,
    limiter_k: Option<f64>,
    restart: Option<PathBuf>,
    correctors: Option<usize>,
    pressure_inner: Option<f64>,
}

fn parse_karman_args(args: &[String]) -> Result<KarmanArgs, Box<dyn std::error::Error>> {
    let mut parsed = KarmanArgs {
        mesh: PathBuf::new(),
        out_dir: PathBuf::new(),
        dt: 0.05,
        end: 150.0,
        outer: 5,
        residual: 1.0e-5,
        alpha_u: 1.0,
        alpha_p: 1.0,
        snapshot_interval: 1.0,
        perturbation: 0.2,
        limiter_k: None,
        restart: None,
        correctors: None,
        pressure_inner: None,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let value = iter.next().ok_or("missing argument value")?;
        match arg.as_str() {
            "--mesh" => parsed.mesh = PathBuf::from(value),
            "--out-dir" => parsed.out_dir = PathBuf::from(value),
            "--dt" => parsed.dt = value.parse()?,
            "--end" => parsed.end = value.parse()?,
            "--outer" => parsed.outer = value.parse()?,
            "--residual" => parsed.residual = value.parse()?,
            "--alpha-u" => parsed.alpha_u = value.parse()?,
            "--alpha-p" => parsed.alpha_p = value.parse()?,
            "--snapshot-interval" => parsed.snapshot_interval = value.parse()?,
            "--perturbation" => parsed.perturbation = value.parse()?,
            "--limiter-k" => parsed.limiter_k = Some(value.parse()?),
            "--restart" => parsed.restart = Some(PathBuf::from(value)),
            "--correctors" => parsed.correctors = Some(value.parse()?),
            "--pressure-inner" => parsed.pressure_inner = Some(value.parse()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if parsed.mesh.as_os_str().is_empty() || parsed.out_dir.as_os_str().is_empty() {
        return Err("karman needs --mesh and --out-dir".into());
    }
    Ok(parsed)
}

fn karman(args: &[String]) -> Result<Value, Box<dyn std::error::Error>> {
    let args = parse_karman_args(args)?;
    let mut case = CaseDefinition::for_solver(SolverKind::Transient);
    case.name = "karman-re100".to_owned();
    case.density = 1.0;
    case.dynamic_viscosity = 0.01;
    case.inlet_velocity = [1.0, 0.0];
    case.initial_velocity = Some([1.0, 0.0]);
    case.time_scheme = TimeScheme::Bdf2;
    case.time_step = Some(args.dt);
    case.end_time = Some(args.end);
    case.snapshot_interval = Some(args.snapshot_interval);
    case.force_patch = Some("cylinder".to_owned());
    case.max_iterations = args.outer as u64;
    case.residual_tolerance = args.residual;
    case.momentum_under_relaxation = args.alpha_u;
    case.pressure_under_relaxation = args.alpha_p;
    if let Some(k) = args.limiter_k {
        case.limiter_k = Some(k);
    }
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
    let import = cfd_io::read_gmsh_msh(&args.mesh, &case)?;
    let mesh = &import.mesh;
    let (tri, quad, other) = mesh.cell_type_counts();
    eprintln!(
        "karman mesh: {} cells (tri {tri} quad {quad} other {other}), max non-orth {:.1} deg",
        mesh.n_cells(),
        mesh.max_non_orthogonality_deg()
    );

    let mut config = TransientConfig::from_case(&case)?;
    if let Some(correctors) = args.correctors {
        config.non_orthogonal_correctors = correctors;
    }
    if let Some(tolerance) = args.pressure_inner {
        config.pressure_inner_tolerance = tolerance;
    }
    if let Some(restart) = &args.restart {
        // Restart from a previous final_field.json on the identical mesh
        // (sensitivity studies from a developed shedding state). The
        // initial-field callback is invoked in cell order; centres are
        // verified against the stored ones.
        let data: Value = serde_json::from_str(&std::fs::read_to_string(restart)?)?;
        let centres: Vec<[f64; 2]> = serde_json::from_value(data["centres"].clone())?;
        let u0: Vec<f64> = serde_json::from_value(data["u"].clone())?;
        let v0: Vec<f64> = serde_json::from_value(data["v"].clone())?;
        if centres.len() != mesh.n_cells() || u0.len() != mesh.n_cells() {
            return Err("restart field cell count does not match mesh".into());
        }
        let counter = std::sync::atomic::AtomicUsize::new(0);
        config.initial_field = Some(Arc::new(move |point: [f64; 2]| {
            let index = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let centre = centres[index];
            assert!(
                (centre[0] - point[0]).abs() < 1.0e-12 && (centre[1] - point[1]).abs() < 1.0e-12,
                "restart centre order mismatch"
            );
            [u0[index], v0[index]]
        }));
    } else {
        let amplitude = args.perturbation;
        config.initial_field = Some(Arc::new(move |point: [f64; 2]| {
            // Localised transverse perturbation just downstream of the
            // cylinder seeds asymmetric wake development.
            let dx = point[0] - 1.5;
            let dy = point[1];
            let bump = amplitude * (-(dx * dx + dy * dy) / 0.5).exp();
            [1.0, bump]
        }));
    }

    std::fs::create_dir_all(args.out_dir.join("snapshots"))?;
    let entries = Arc::new(std::sync::Mutex::new(Vec::<cfd_io::PvdEntry>::new()));
    let callback: SnapshotCallback = {
        let dir = args.out_dir.clone();
        let mesh_clone = mesh.clone();
        let entries = Arc::clone(&entries);
        Arc::new(move |view: cfd_core::SnapshotView<'_>| {
            let file_name = cfd_io::snapshot_file_name(view.step as u64);
            let path = dir.join("snapshots").join(&file_name);
            cfd_io::write_vtu(&path, &mesh_clone, view.u, view.v, view.p).map_err(|err| {
                cfd_core::CoreError::Numerical(format!("write snapshot {}: {err}", path.display()))
            })?;
            if let Ok(mut guard) = entries.lock() {
                guard.push(cfd_io::PvdEntry {
                    timestep: view.time,
                    file: format!("snapshots/{}", file_name.display()),
                });
            }
            Ok(())
        })
    };

    let control = SolveControl::with_progress(Arc::new(|progress| {
        if progress.iteration % 20 == 0 {
            eprintln!(
                "karman step {} residual {:?}",
                progress.iteration, progress.residual
            );
        }
    }));
    let started = std::time::Instant::now();
    let result = solve_transient(mesh, &config, &control, Some(&callback))?;
    let elapsed = started.elapsed().as_secs_f64();
    let entries = entries
        .lock()
        .map(|guard| guard.clone())
        .unwrap_or_default();
    if !entries.is_empty() {
        cfd_io::write_pvd(&args.out_dir.join("result.pvd"), &entries)?;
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
    std::fs::write(
        args.out_dir.join("force_history.json"),
        serde_json::to_string(&json!({
            "force_patch": result.force_patch,
            "samples": history,
        }))?,
    )?;
    let step_diag: Vec<Value> = result
        .step_history
        .iter()
        .map(|step| {
            json!({
                "step": step.step, "time": step.time,
                "outer_iterations": step.outer_iterations,
                "converged": step.converged,
                "residual": step.residuals.overall,
                "cfl_max": step.cfl_max,
                "backflow_faces": step.backflow.backflow_faces,
                "outlet_faces": step.backflow.outlet_faces,
                "backflow_fraction": step.backflow.backflow_fraction,
            })
        })
        .collect();
    std::fs::write(
        args.out_dir.join("step_history.json"),
        serde_json::to_string(&json!(step_diag))?,
    )?;
    std::fs::write(
        args.out_dir.join("final_field.json"),
        serde_json::to_string(&json!({
            "nodes": mesh.nodes(),
            "cells": mesh.cells(),
            "centres": mesh.cell_centres(),
            "u": result.u,
            "v": result.v,
            "p": result.p,
            "time": result.end_time,
        }))?,
    )?;
    let mass = cfd_core::postprocess::mass_balance(mesh, &result.face_flux);
    Ok(json!({
        "case": case.name,
        "mesh_path": args.mesh.display().to_string(),
        "cells": mesh.n_cells(),
        "nodes": mesh.n_nodes(),
        "cell_types": {"tri3": tri, "quad4": quad, "other": other},
        "max_non_orthogonality_deg": mesh.max_non_orthogonality_deg(),
        "max_aspect_ratio": mesh.max_aspect_ratio(),
        "dt": args.dt,
        "end_time": result.end_time,
        "steps": result.steps,
        "outer_iterations_max": args.outer,
        "residual_tolerance": args.residual,
        "alpha_u": args.alpha_u,
        "alpha_p": args.alpha_p,
        "perturbation_amplitude": args.perturbation,
        "limiter_k": case.effective_limiter_k(),
        "converged_steps": result.converged_steps,
        "total_outer_iterations": result.total_outer_iterations,
        "outer_per_step": result.total_outer_iterations as f64 / result.steps as f64,
        "cfl_max": result.cfl_max,
        "pressure_inner_iterations": result.pressure_inner_iterations,
        "momentum_inner_iterations": result.momentum_inner_iterations,
        "backflow_final": {
            "outlet_faces": result.backflow.outlet_faces,
            "backflow_faces": result.backflow.backflow_faces,
            "backflow_fraction": result.backflow.backflow_fraction,
        },
        "max_backflow_fraction": result.max_backflow_fraction,
        "mass_relative_imbalance": mass.relative_imbalance,
        "snapshots": entries.len(),
        "elapsed_seconds": elapsed,
        "seconds_per_step": elapsed / result.steps as f64,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = match args.first().map(String::as_str) {
        Some("couette") => couette()?,
        Some("karman") => karman(&args[1..])?,
        _ => {
            return Err(
                "usage: phase4_validation couette | karman --mesh <msh> --out-dir <dir> [...]"
                    .into(),
            )
        }
    };
    println!("{}", serde_json::to_string(&out)?);
    let _ = Path::new("");
    Ok(())
}
