//! Phase 2 quantitative validation runner.
//!
//! Solves the real-Gmsh steady cases in `validation/phase2/` through the
//! exact CLI path ([`cfd_cli::run_steady_case`]): backward-facing step
//! (Re_D = 100) and cylinder half-domain (Re_D = 20 / 40). Prints one JSON
//! document with the gate measurements:
//!
//! - BFS reattachment `xr/h` from the bottom-wall shear stress sign change
//!   (tau_w by wall-normal finite difference), cross-checked with the
//!   near-wall owner-cell `u` sign change;
//! - cylinder `Cd` from the half-domain wall force doubled (mirror
//!   symmetry), `Cl = 0` exactly by symmetry (half-domain Fy reported for
//!   transparency), wake length `Lw/D` from the centreline `u = 0`
//!   crossing behind the rear stagnation point (x = D/2), sampled by
//!   weighted local-linear least-squares reconstruction from cell centres.
//!
//! `scripts/validate_phase2.py` drives this, checks the gates, writes
//! `validation/phase2.json` and the figures.

use std::path::{Path, PathBuf};

use cfd_cli::{run_steady_case, SteadyCaseOutcome};
use cfd_core::postprocess::{mass_balance, wall_force, wall_shear_stress};
use serde_json::{json, Value};

fn case_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/phase2")
        .join(name)
}

fn residual_history_json(outcome: &SteadyCaseOutcome) -> Value {
    let history = &outcome.result.residual_history;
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

fn field_json(outcome: &SteadyCaseOutcome) -> Value {
    let mesh = &outcome.import.mesh;
    json!({
        "nodes": mesh.nodes(),
        "cells": mesh.cells(),
        "centres": mesh.cell_centres(),
        "u": outcome.result.u,
        "v": outcome.result.v,
        "p": outcome.result.p,
    })
}

fn common_json(outcome: &SteadyCaseOutcome) -> Value {
    let mesh = &outcome.import.mesh;
    let result = &outcome.result;
    let mass = mass_balance(mesh, &result.face_flux);
    let (tri, quad, other) = mesh.cell_type_counts();
    let fin = result.final_residuals();
    json!({
        "case": outcome.case.name,
        "mesh_path": outcome.mesh_path.display().to_string(),
        "cells": mesh.n_cells(),
        "nodes": mesh.n_nodes(),
        "cell_types": {"tri3": tri, "quad4": quad, "other": other},
        "patches": mesh.patches().iter().enumerate().map(|(i, p)| json!({
            "name": p.name, "faces": mesh.patch_faces(i).len(),
        })).collect::<Vec<_>>(),
        "max_non_orthogonality_deg": mesh.max_non_orthogonality_deg(),
        "max_aspect_ratio": mesh.max_aspect_ratio(),
        "converged": result.converged,
        "iterations": result.iterations,
        "final_residual": fin.map(|r| r.overall),
        "continuity_residual": fin.map(|r| r.continuity),
        "momentum_u_residual": fin.map(|r| r.momentum_u),
        "momentum_v_residual": fin.map(|r| r.momentum_v),
        "pressure_inner_iterations": result.pressure_inner_iterations,
        "momentum_inner_iterations": result.momentum_inner_iterations,
        "elapsed_seconds": outcome.elapsed_seconds,
        "backflow_faces": result.backflow.backflow_faces,
        "outlet_faces": result.backflow.outlet_faces,
        "backflow_fraction": result.backflow.backflow_fraction,
        "mass_relative_imbalance": mass.relative_imbalance,
        "inlet_flow": mass.inlet_flow,
        "outlet_flow": mass.outlet_flow,
        "residual_history": residual_history_json(outcome),
    })
}

/// First sign change (negative -> positive) of `values` along sorted `xs`,
/// linearly interpolated; `None` if there is no such crossing.
fn first_neg_to_pos_crossing(xs: &[f64], values: &[f64]) -> Option<f64> {
    for w in xs.windows(2).zip(values.windows(2)) {
        let (x, v) = w;
        if v[0] < 0.0 && v[1] >= 0.0 {
            let t = -v[0] / (v[1] - v[0]);
            return Some(x[0] + t * (x[1] - x[0]));
        }
    }
    None
}

fn backward_step_json(outcome: &SteadyCaseOutcome) -> Result<Value, Box<dyn std::error::Error>> {
    let mesh = &outcome.import.mesh;
    let result = &outcome.result;
    let mu = outcome.case.dynamic_viscosity;
    let bottom = mesh
        .patch_index("bottom")
        .ok_or("backward step mesh has no `bottom` patch")?;
    let mut samples: Vec<(f64, f64, f64)> = Vec::new(); // (x, tau_x, owner u)
    for &fi in mesh.patch_faces(bottom) {
        let face = &mesh.faces()[fi];
        let owner = face.owner;
        let tau = wall_shear_stress(
            mu,
            [result.u[owner], result.v[owner]],
            [0.0, 0.0],
            face.centre,
            mesh.cell_centres()[owner],
            face.sf,
            face.area,
        );
        samples.push((face.centre[0], tau[0], result.u[owner]));
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let xs: Vec<f64> = samples.iter().map(|s| s.0).collect();
    let taus: Vec<f64> = samples.iter().map(|s| s.1).collect();
    let near_u: Vec<f64> = samples.iter().map(|s| s.2).collect();
    // Step height h = 1; xr measured from the step face (x = 0).
    let xr_tau = first_neg_to_pos_crossing(&xs, &taus);
    let xr_u = first_neg_to_pos_crossing(&xs, &near_u);
    let mut out = common_json(outcome);
    out["xr_over_h_tau"] = json!(xr_tau);
    out["xr_over_h_near_wall_u"] = json!(xr_u);
    out["bottom_tau_profile"] = json!({"x": xs, "tau_x": taus, "near_wall_u": near_u});
    out["field"] = field_json(outcome);
    Ok(out)
}

/// Weighted local-linear least-squares sample of `u` at `(x, 0)` from the
/// nearest cell centres (wake region pre-filtered by the caller).
fn sample_centreline_u(candidates: &[(f64, f64, f64)], x: f64) -> f64 {
    // candidates: (centre_x, centre_y, u)
    let mut nearest: Vec<(f64, f64, f64, f64)> = candidates
        .iter()
        .map(|&(cx, cy, u)| {
            let d2 = (cx - x).powi(2) + cy.powi(2);
            (d2, cx - x, cy, u)
        })
        .collect();
    nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
    nearest.truncate(24);
    // Normal equations for u ~= a + b*dx + c*dy, weights 1/(d2 + eps).
    let mut ata = [[0.0_f64; 3]; 3];
    let mut atb = [0.0_f64; 3];
    for (d2, dx, dy, u) in &nearest {
        let w = 1.0 / (d2 + 1.0e-4);
        let row = [1.0, *dx, *dy];
        for i in 0..3 {
            for j in 0..3 {
                ata[i][j] += w * row[i] * row[j];
            }
            atb[i] += w * row[i] * u;
        }
    }
    // Gaussian elimination with partial pivoting (3x3).
    let mut m = [
        [ata[0][0], ata[0][1], ata[0][2], atb[0]],
        [ata[1][0], ata[1][1], ata[1][2], atb[1]],
        [ata[2][0], ata[2][1], ata[2][2], atb[2]],
    ];
    for col in 0..3 {
        let pivot = (col..3)
            .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
            .unwrap_or(col);
        m.swap(col, pivot);
        let diag = m[col][col];
        if diag.abs() < 1.0e-300 {
            return f64::NAN;
        }
        for row in (col + 1)..3 {
            let factor = m[row][col] / diag;
            for k in col..4 {
                m[row][k] -= factor * m[col][k];
            }
        }
    }
    let mut sol = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut sum = m[i][3];
        for j in (i + 1)..3 {
            sum -= m[i][j] * sol[j];
        }
        sol[i] = sum / m[i][i];
    }
    sol[0]
}

fn cylinder_json(
    outcome: &SteadyCaseOutcome,
    with_field: bool,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mesh = &outcome.import.mesh;
    let result = &outcome.result;
    let case = &outcome.case;
    let half = wall_force(
        mesh,
        "cylinder",
        &result.u,
        &result.v,
        &result.p,
        case.dynamic_viscosity,
    )?;
    // Mirror half-domain: full Fx = 2 * Fx_half; full Fy = Fy_half - Fy_half
    // = 0 exactly, so Cl = 0 by construction.
    let q =
        0.5 * case.density * case.effective_reference_velocity().powi(2) * case.reference_length;
    let cd = 2.0 * half.force[0] / q;
    let cd_pressure = 2.0 * half.pressure_force[0] / q;
    let cd_viscous = 2.0 * half.viscous_force[0] / q;
    let fy_half_coeff = half.force[1] / q;

    // Centreline u(x, 0) behind the cylinder; Lw from rear point x = 0.5.
    let candidates: Vec<(f64, f64, f64)> = mesh
        .cell_centres()
        .iter()
        .zip(result.u.iter())
        .filter(|(c, _)| c[0] > 0.0 && c[0] < 8.0 && c[1] < 0.35)
        .map(|(c, &u)| (c[0], c[1], u))
        .collect();
    let mut xs = Vec::new();
    let mut us = Vec::new();
    let mut x = 0.51;
    while x <= 6.0 {
        xs.push(x);
        us.push(sample_centreline_u(&candidates, x));
        x += 0.01;
    }
    let crossing = first_neg_to_pos_crossing(&xs, &us);
    let lw_over_d = crossing.map(|xc| xc - 0.5); // D = 1
    let min_u = us.iter().copied().fold(f64::INFINITY, f64::min);

    let mut out = common_json(outcome);
    out["cd"] = json!(cd);
    out["cd_pressure"] = json!(cd_pressure);
    out["cd_viscous"] = json!(cd_viscous);
    out["cl"] = json!(0.0);
    out["half_domain_force"] = json!(half.force);
    out["half_domain_fy_coefficient"] = json!(fy_half_coeff);
    out["lw_over_d"] = json!(lw_over_d);
    out["wake_crossing_x"] = json!(crossing);
    out["centreline_min_u"] = json!(min_u);
    out["centreline_profile"] = json!({"x": xs, "u": us});
    if with_field {
        out["field"] = field_json(outcome);
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bfs = run_steady_case(&case_path("backward_step.toml"), None)?;
    eprintln!(
        "backward_step: {} iterations, converged={}",
        bfs.result.iterations, bfs.result.converged
    );
    let cyl20 = run_steady_case(&case_path("cylinder_re20.toml"), None)?;
    eprintln!(
        "cylinder_re20: {} iterations, converged={}",
        cyl20.result.iterations, cyl20.result.converged
    );
    let cyl40 = run_steady_case(&case_path("cylinder_re40.toml"), None)?;
    eprintln!(
        "cylinder_re40: {} iterations, converged={}",
        cyl40.result.iterations, cyl40.result.converged
    );

    let out = json!({
        "backward_step": backward_step_json(&bfs)?,
        "cylinder_re20": cylinder_json(&cyl20, false)?,
        "cylinder_re40": cylinder_json(&cyl40, true)?,
    });
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
