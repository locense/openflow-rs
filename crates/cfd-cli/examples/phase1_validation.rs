//! Phase 1 quantitative validation runner.
//!
//! Runs the Ghia cavity (both solver paths), the 38.7-degree skewed cavity,
//! the AR=8 anisotropic cavity (IC(0)/0.05 vs Jacobi/0.01) and the
//! Poiseuille channel, and prints one JSON document to stdout.
//! `scripts/validate_phase1.py` drives this, compares against the Ghia
//! reference data, writes `validation/phase1.json` and the figures.

use std::sync::Arc;
use std::time::Instant;

use cfd_core::mesh::{BoundaryCondition, Patch, UnstructuredMesh};
use cfd_core::postprocess::{mass_balance, wall_force};
use cfd_core::simple::{solve_steady, SteadyConfig};
use cfd_core::structured::{solve_structured_cavity, StructuredCavityConfig};
use cfd_core::{PreconditionerKind, SolveControl};
use serde_json::{json, Value};

fn cavity_patches() -> [Patch; 4] {
    let wall = BoundaryCondition::Wall {
        velocity: [0.0, 0.0],
    };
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
    ]
}

fn interp(profile: &[(f64, f64)], x: f64) -> f64 {
    for w in profile.windows(2) {
        if x >= w[0].0 && x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    f64::NAN
}

/// Centreline profiles sampled at the Ghia stations from a row-major field.
fn centreline(u: &[f64], v: &[f64], nx: usize, ny: usize) -> Value {
    let y_stations = [
        0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172, 0.7344, 0.8516,
        0.9531, 0.9609, 0.9688, 0.9766, 1.0,
    ];
    let x_stations = [
        0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5, 0.8047, 0.8594, 0.9063,
        0.9453, 0.9531, 0.9609, 0.9688, 1.0,
    ];
    let mut u_prof: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for j in 0..ny {
        let avg = 0.5 * (u[j * nx + nx / 2 - 1] + u[j * nx + nx / 2]);
        u_prof.push(((j as f64 + 0.5) / ny as f64, avg));
    }
    u_prof.push((1.0, 1.0));
    let mut v_prof: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for i in 0..nx {
        let avg = 0.5 * (v[(ny / 2 - 1) * nx + i] + v[(ny / 2) * nx + i]);
        v_prof.push(((i as f64 + 0.5) / nx as f64, avg));
    }
    v_prof.push((1.0, 0.0));
    json!({
        "y_stations": y_stations,
        "u_centreline": y_stations.iter().map(|&y| interp(&u_prof, y)).collect::<Vec<_>>(),
        "x_stations": x_stations,
        "v_centreline": x_stations.iter().map(|&x| interp(&v_prof, x)).collect::<Vec<_>>(),
        "u_profile_y": u_prof.iter().map(|p| p.0).collect::<Vec<_>>(),
        "u_profile": u_prof.iter().map(|p| p.1).collect::<Vec<_>>(),
        "v_profile_x": v_prof.iter().map(|p| p.0).collect::<Vec<_>>(),
        "v_profile": v_prof.iter().map(|p| p.1).collect::<Vec<_>>(),
    })
}

fn residual_history_json(history: &[cfd_core::simple::Residuals]) -> Value {
    // Downsample to at most ~200 points for the figure.
    let step = (history.len() / 200).max(1);
    let mut iters = Vec::new();
    let mut overall = Vec::new();
    for (i, r) in history.iter().enumerate() {
        if i % step == 0 || i + 1 == history.len() {
            iters.push(r.iteration);
            overall.push(r.overall);
        }
    }
    json!({"iteration": iters, "overall": overall})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let control = SolveControl::new();
    let mut out = json!({});

    // ---- Ghia cavity, both paths, 96x96 ----
    let n = 96usize;
    let mesh = UnstructuredMesh::quad_grid(n, n, cavity_patches(), |x, y| [x, y])?;
    let mut ghia = json!({});
    for re in [100.0, 400.0, 1000.0] {
        let cfg = SteadyConfig {
            viscosity: 1.0 / re,
            max_iterations: 8000,
            ..SteadyConfig::default()
        };
        let t = Instant::now();
        let r = solve_steady(&mesh, &cfg, &control)?;
        let elapsed = t.elapsed().as_secs_f64();
        let fin = r.final_residuals().ok_or("no residuals")?;
        ghia[format!("unstructured_re{}", re as u32)] = json!({
            "re": re, "grid": [n, n], "cells": mesh.n_cells(),
            "converged": r.converged, "iterations": r.iterations,
            "final_residual": fin.overall,
            "continuity_residual": fin.continuity,
            "momentum_u_residual": fin.momentum_u,
            "momentum_v_residual": fin.momentum_v,
            "pressure_inner_iterations": r.pressure_inner_iterations,
            "momentum_inner_iterations": r.momentum_inner_iterations,
            "wall_time_s": elapsed,
            "centreline": centreline(&r.u, &r.v, n, n),
            "residual_history": residual_history_json(&r.residual_history),
        });

        let scfg = StructuredCavityConfig {
            nx: n,
            ny: n,
            viscosity: 1.0 / re,
            max_iterations: 8000,
            ..StructuredCavityConfig::default()
        };
        let t = Instant::now();
        let sr = solve_structured_cavity(&scfg, &control)?;
        let elapsed = t.elapsed().as_secs_f64();
        let sfin = sr.residual_history.last().copied().ok_or("no residuals")?;
        ghia[format!("structured_re{}", re as u32)] = json!({
            "re": re, "grid": [n, n], "cells": n * n,
            "converged": sr.converged, "iterations": sr.iterations,
            "final_residual": sfin.overall,
            "pressure_inner_iterations": sr.pressure_inner_iterations,
            "wall_time_s": elapsed,
            "centreline": centreline(&sr.u, &sr.v, n, n),
        });
        eprintln!("ghia Re={re} done");
    }
    out["ghia"] = ghia;

    // ---- 38.7-degree skewed cavity, Re=100 ----
    let skew_mesh = UnstructuredMesh::quad_grid(48, 48, cavity_patches(), |x, y| [x + 0.8 * y, y])?;
    let cfg = SteadyConfig {
        viscosity: 0.01,
        max_iterations: 8000,
        ..SteadyConfig::default()
    };
    let t = Instant::now();
    let r = solve_steady(&skew_mesh, &cfg, &control)?;
    let fin = r.final_residuals().ok_or("no residuals")?;
    out["skewed_cavity"] = json!({
        "description": "lid-driven parallelogram cavity, side walls at atan(0.8)=38.66 deg from vertical, Re=100",
        "grid": [48, 48], "cells": skew_mesh.n_cells(),
        "max_non_orthogonality_deg": skew_mesh.max_non_orthogonality_deg(),
        "non_orthogonal_correctors_used": r.non_orthogonal_correctors_used,
        "converged": r.converged, "iterations": r.iterations,
        "final_residual": fin.overall,
        "pressure_inner_iterations": r.pressure_inner_iterations,
        "wall_time_s": t.elapsed().as_secs_f64(),
        "residual_history": residual_history_json(&r.residual_history),
    });
    eprintln!("skew done");

    // ---- AR=8 anisotropic cavity, Re=100: IC(0)/0.05 vs Jacobi/0.01 ----
    let ar_mesh = UnstructuredMesh::quad_grid(16, 128, cavity_patches(), |x, y| [x, y])?;
    let mut ar = json!({
        "description": "lid-driven cavity, 16x128 cells, cell aspect ratio dx/dy=8, Re=100",
        "grid": [16, 128], "cells": ar_mesh.n_cells(),
        "max_aspect_ratio": ar_mesh.max_aspect_ratio(),
    });
    for (name, prec, tol) in [
        ("ic0_tol_0.05", PreconditionerKind::Ic0, 0.05),
        ("jacobi_tol_0.01", PreconditionerKind::Jacobi, 0.01),
    ] {
        let cfg = SteadyConfig {
            viscosity: 0.01,
            max_iterations: 8000,
            preconditioner: prec,
            pressure_inner_tolerance: tol,
            ..SteadyConfig::default()
        };
        let t = Instant::now();
        let r = solve_steady(&ar_mesh, &cfg, &control)?;
        let fin = r.final_residuals().ok_or("no residuals")?;
        ar[name] = json!({
            "converged": r.converged, "outer_iterations": r.iterations,
            "final_residual": fin.overall,
            "pressure_inner_iterations_total": r.pressure_inner_iterations,
            "pressure_inner_per_outer": r.pressure_inner_iterations as f64 / r.iterations as f64,
            "wall_time_s": t.elapsed().as_secs_f64(),
            "residual_history": residual_history_json(&r.residual_history),
        });
        eprintln!("ar8 {name} done");
    }
    out["ar8_cavity"] = ar;

    // ---- Poiseuille channel 4x1, parabolic inlet U_mean=1, mu=0.01 ----
    let patches = [
        Patch::new(
            "inlet",
            BoundaryCondition::Inlet {
                velocity: [1.0, 0.0],
            },
        ),
        Patch::new(
            "outlet",
            BoundaryCondition::PressureOutlet { pressure: 0.0 },
        ),
        Patch::new(
            "bottom",
            BoundaryCondition::Wall {
                velocity: [0.0, 0.0],
            },
        ),
        Patch::new(
            "top",
            BoundaryCondition::Wall {
                velocity: [0.0, 0.0],
            },
        ),
    ];
    let channel = UnstructuredMesh::quad_grid(80, 20, patches, |x, y| [4.0 * x, y])?;
    let cfg = SteadyConfig {
        viscosity: 0.01,
        max_iterations: 8000,
        inlet_profile: Some(Arc::new(|pt: [f64; 2]| [6.0 * pt[1] * (1.0 - pt[1]), 0.0])),
        initial_velocity: [1.0, 0.0],
        ..SteadyConfig::default()
    };
    let t = Instant::now();
    let r = solve_steady(&channel, &cfg, &control)?;
    let fin = r.final_residuals().ok_or("no residuals")?;
    let f_bottom = wall_force(&channel, "bottom", &r.u, &r.v, &r.p, 0.01)?;
    let f_top = wall_force(&channel, "top", &r.u, &r.v, &r.p, 0.01)?;
    let mb = mass_balance(&channel, &r.face_flux);
    let u_max = r.u.iter().copied().fold(f64::MIN, f64::max);
    // Outlet velocity profile (last column) vs analytic parabola.
    let outlet_profile: Vec<Value> = (0..20)
        .map(|j| {
            let y = (j as f64 + 0.5) / 20.0;
            json!({"y": y, "u": r.u[j * 80 + 79], "u_exact": 6.0 * y * (1.0 - y)})
        })
        .collect();
    out["poiseuille"] = json!({
        "description": "channel 4x1, parabolic inlet u=6y(1-y) (U_mean=1), pressure outlet, mu=0.01, rho=1",
        "grid": [80, 20], "cells": channel.n_cells(),
        "converged": r.converged, "iterations": r.iterations,
        "final_residual": fin.overall,
        "fx_bottom": f_bottom.force[0], "fx_top": f_top.force[0],
        "fx_total": f_bottom.force[0] + f_top.force[0],
        "fx_analytic_total": 2.0 * 6.0 * 0.01 * 4.0,
        "u_max": u_max, "u_max_exact": 1.5,
        "mass_balance": {
            "net_flux": mb.net_flux, "gross_flux": mb.gross_flux,
            "relative_imbalance": mb.relative_imbalance,
            "inlet_flow": mb.inlet_flow, "outlet_flow": mb.outlet_flow,
        },
        "backflow": {
            "outlet_faces": r.backflow.outlet_faces,
            "backflow_faces": r.backflow.backflow_faces,
            "backflow_fraction": r.backflow.backflow_fraction,
        },
        "outlet_profile": outlet_profile,
        "wall_time_s": t.elapsed().as_secs_f64(),
        "residual_history": residual_history_json(&r.residual_history),
    });
    eprintln!("poiseuille done");

    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
