//! Phase 5 quantitative validation runner (MRF + centrifugal impeller).
//!
//! Modes:
//! - `couette [--nr 40] [--nt 128] [--field-out field.json]`:
//!   Taylor-Couette `R1=1, R2=2, omega=1, mu=0.01` on a polar quad mesh,
//!   solved (a) single-domain with a rotating inner wall and (b) dual-zone
//!   MRF (inner zone rotating, outer stationary, co-node interface at
//!   `r=1.5`). Reports inner/outer wall torque vs the analytic value
//!   `-8*pi*mu*omega*R1^2*R2^2/(R2^2-R1^2)`-equivalent `-0.16755...`,
//!   the layer-averaged `u_theta(r)` profile vs analytic
//!   `u_theta = -r/3 + 4/(3r)`, and the interface profile jump.
//! - `impeller --case <case.toml> [--mesh <mesh.msh>] [--field-out f.json]`:
//!   steady MRF impeller case through the shared CLI path; reports mass
//!   conservation, mass-weighted total-pressure rise, blade torque /
//!   shaft power / efficiency, pressure-vs-suction-side blade pressure,
//!   and angular-momentum flux balance.
//!
//! `scripts/validate_phase5.py` drives this, checks the gates, writes
//! `validation/phase5.json` and the figures. Prints one JSON document.

use std::path::PathBuf;

use cfd_core::mesh::{BoundaryCondition, Patch};
use cfd_core::postprocess::{mass_balance, wall_torque, WallRotation};
use cfd_core::simple::{solve_steady, SteadyConfig};
use cfd_core::{CaseDefinition, MrfSettings, SolveControl, UnstructuredMesh};
use serde_json::{json, Value};

type BoxResult<T> = Result<T, Box<dyn std::error::Error>>;

const R1: f64 = 1.0;
const R2: f64 = 2.0;
const OMEGA: f64 = 1.0;
const MU: f64 = 0.01;

fn analytic_utheta(r: f64) -> f64 {
    // u_theta = A r + B / r with u(1)=1, u(2)=0  =>  A=-1/3, B=4/3.
    -r / 3.0 + 4.0 / (3.0 * r)
}

fn analytic_torque() -> f64 {
    // tau_w(R1) = mu * r d(u_theta/r)/dr|_1 = -8 mu / 3 (omega=1);
    // T = tau * (2 pi R1) * R1.
    -8.0 * MU / 3.0 * 2.0 * std::f64::consts::PI
}

/// Polar quad annulus mesh; `dual` splits zones at the mid radius.
fn couette_mesh(nr: usize, nt: usize, dual: bool) -> BoxResult<UnstructuredMesh> {
    let mut nodes = Vec::with_capacity((nr + 1) * nt);
    for i in 0..=nr {
        let r = R1 + (R2 - R1) * i as f64 / nr as f64;
        for j in 0..nt {
            let theta = 2.0 * std::f64::consts::PI * j as f64 / nt as f64;
            nodes.push([r * theta.cos(), r * theta.sin()]);
        }
    }
    let node = |i: usize, j: usize| i * nt + (j % nt);
    let mut cells = Vec::with_capacity(nr * nt);
    let mut zone_of = Vec::with_capacity(nr * nt);
    for i in 0..nr {
        for j in 0..nt {
            cells.push(vec![
                node(i, j),
                node(i + 1, j),
                node(i + 1, j + 1),
                node(i, j + 1),
            ]);
            zone_of.push(if dual && i >= nr / 2 { 1 } else { 0 });
        }
    }
    let patches = vec![
        Patch::new(
            "inner",
            BoundaryCondition::RotatingWall {
                centre: [0.0, 0.0],
                omega: OMEGA,
            },
        ),
        Patch::new(
            "outer",
            BoundaryCondition::Wall {
                velocity: [0.0, 0.0],
            },
        ),
    ];
    let mut boundary = Vec::new();
    for j in 0..nt {
        boundary.push((node(0, j + 1), node(0, j), 0));
        boundary.push((node(nr, j), node(nr, j + 1), 1));
    }
    let zone_names = if dual {
        vec!["rotor".to_owned(), "stator".to_owned()]
    } else {
        vec!["fluid".to_owned()]
    };
    Ok(UnstructuredMesh::from_cells_with_zones(
        nodes, cells, patches, &boundary, zone_names, zone_of,
    )?)
}

fn couette_one(nr: usize, nt: usize, dual: bool) -> BoxResult<(Value, Value)> {
    let mesh = couette_mesh(nr, nt, dual)?;
    let mut case = CaseDefinition {
        dynamic_viscosity: MU,
        density: 1.0,
        max_iterations: 5000,
        residual_tolerance: 1.0e-7,
        ..CaseDefinition::default()
    };
    if dual {
        case.mrf = Some(MrfSettings {
            zone_name: "rotor".to_owned(),
            omega: OMEGA,
            centre: [0.0, 0.0],
            rotating_wall_patches: vec!["inner".to_owned()],
        });
    }
    let mut config = SteadyConfig {
        initial_velocity: [0.0, 0.0],
        ..SteadyConfig::from_case(&case, 1.0)
    };
    config.attach_mrf(&mesh, &case)?;
    let started = std::time::Instant::now();
    let result = solve_steady(&mesh, &config, &SolveControl::new())?;
    let elapsed = started.elapsed().as_secs_f64();
    let rotation = WallRotation {
        centre: [0.0, 0.0],
        omega: 0.0,
    };
    let torque_inner = wall_torque(
        &mesh, "inner", &result.u, &result.v, &result.p, MU, rotation,
    )?;
    let torque_outer = wall_torque(
        &mesh, "outer", &result.u, &result.v, &result.p, MU, rotation,
    )?;
    // Layer-averaged u_theta profile (cells are ordered layer-major).
    let mut profile = Vec::new();
    let mut layer_utheta = Vec::with_capacity(nr);
    let mut layer_r = Vec::with_capacity(nr);
    for i in 0..nr {
        let mut sum_r = 0.0;
        let mut sum_ut = 0.0;
        for j in 0..nt {
            let c = i * nt + j;
            let centre = mesh.cell_centres()[c];
            let r = (centre[0].powi(2) + centre[1].powi(2)).sqrt();
            let ut = (-result.u[c] * centre[1] + result.v[c] * centre[0]) / r;
            sum_r += r;
            sum_ut += ut;
        }
        let (r_mean, ut_mean) = (sum_r / nt as f64, sum_ut / nt as f64);
        layer_r.push(r_mean);
        layer_utheta.push(ut_mean);
        profile.push(json!({
            "r": r_mean,
            "u_theta": ut_mean,
            "u_theta_analytic": analytic_utheta(r_mean),
        }));
    }
    let profile_max_error = profile
        .iter()
        .map(|row| {
            (row["u_theta"].as_f64().unwrap_or(0.0)
                - row["u_theta_analytic"].as_f64().unwrap_or(0.0))
            .abs()
        })
        .fold(0.0, f64::max);
    // Interface jump (dual): excess discontinuity across r=1.5 beyond the
    // analytic radial variation between the adjacent layer centres.
    let interface = if dual {
        let i = nr / 2;
        let analytic_diff = analytic_utheta(layer_r[i]) - analytic_utheta(layer_r[i - 1]);
        let mean_jump = (layer_utheta[i] - layer_utheta[i - 1]) - analytic_diff;
        let mut max_jump = 0.0_f64;
        for j in 0..nt {
            let ut = |c: usize| {
                let centre = mesh.cell_centres()[c];
                let r = (centre[0].powi(2) + centre[1].powi(2)).sqrt();
                (-result.u[c] * centre[1] + result.v[c] * centre[0]) / r
            };
            let jump = (ut(i * nt + j) - ut((i - 1) * nt + j)) - analytic_diff;
            max_jump = max_jump.max(jump.abs());
        }
        json!({
            "radius": 0.5 * (layer_r[i] + layer_r[i - 1]),
            "mean_excess_jump": mean_jump,
            "max_abs_excess_jump": max_jump,
        })
    } else {
        Value::Null
    };
    let field = json!({
        "centres": mesh.cell_centres(),
        "u": result.u, "v": result.v, "p": result.p,
        "zone_of": mesh.cell_zone_of(),
    });
    let summary = json!({
        "dual_zone_mrf": dual,
        "cells": mesh.n_cells(),
        "zones": mesh.cell_zones().iter()
            .map(|z| json!({"name": z.name, "cells": z.cells.len()}))
            .collect::<Vec<_>>(),
        "converged": result.converged,
        "iterations": result.iterations,
        "residuals": result.final_residuals().map(|r| json!({
            "continuity": r.continuity, "momentum_u": r.momentum_u,
            "momentum_v": r.momentum_v, "overall": r.overall,
        })),
        "torque_inner": torque_inner,
        "torque_outer": torque_outer,
        "profile": profile,
        "profile_max_abs_error": profile_max_error,
        "interface": interface,
        "elapsed_seconds": elapsed,
    });
    Ok((summary, field))
}

fn couette(args: &[String]) -> BoxResult<Value> {
    let mut nr = 40_usize;
    let mut nt = 128_usize;
    let mut field_out: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--nr" => nr = iter.next().ok_or("--nr needs a value")?.parse()?,
            "--nt" => nt = iter.next().ok_or("--nt needs a value")?.parse()?,
            "--field-out" => {
                field_out = Some(PathBuf::from(
                    iter.next().ok_or("--field-out needs a path")?,
                ))
            }
            other => return Err(format!("unknown couette argument `{other}`").into()),
        }
    }
    let (single, _) = couette_one(nr, nt, false)?;
    let (dual, dual_field) = couette_one(nr, nt, true)?;
    if let Some(path) = field_out {
        std::fs::write(&path, serde_json::to_string(&dual_field)?)?;
    }
    let t_single = single["torque_inner"].as_f64().unwrap_or(0.0);
    let t_dual = dual["torque_inner"].as_f64().unwrap_or(0.0);
    Ok(json!({
        "parameters": {"r1": R1, "r2": R2, "omega": OMEGA, "mu": MU, "rho": 1.0,
                       "nr": nr, "nt": nt, "interface_radius": 1.5},
        "analytic_torque_inner": analytic_torque(),
        "single_domain": single,
        "dual_zone_mrf": dual,
        "torque_relative_difference": (t_dual - t_single).abs() / t_single.abs(),
    }))
}

fn impeller(args: &[String]) -> BoxResult<Value> {
    let mut case_path: Option<PathBuf> = None;
    let mut mesh_arg: Option<String> = None;
    let mut field_out: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--case" => case_path = Some(PathBuf::from(iter.next().ok_or("--case needs a path")?)),
            "--mesh" => mesh_arg = Some(iter.next().ok_or("--mesh needs a path")?.clone()),
            "--field-out" => {
                field_out = Some(PathBuf::from(
                    iter.next().ok_or("--field-out needs a path")?,
                ))
            }
            other => return Err(format!("unknown impeller argument `{other}`").into()),
        }
    }
    let case_path = case_path.ok_or("impeller mode needs --case")?;
    let outcome = cfd_cli::run_steady_case(&case_path, mesh_arg.as_deref())?;
    let case = &outcome.case;
    let mesh = &outcome.import.mesh;
    let result = &outcome.result;
    let rho = case.density;
    let mrf = case
        .mrf
        .as_ref()
        .ok_or("impeller case has no MRF settings")?;
    let omega = mrf.omega;

    let patch_flux = |name: &str| -> BoxResult<(f64, Vec<usize>)> {
        let patch = mesh
            .patch_index(name)
            .ok_or_else(|| format!("no patch `{name}`"))?;
        let faces = mesh.patch_faces(patch).to_vec();
        Ok((faces.iter().map(|&fi| result.face_flux[fi]).sum(), faces))
    };
    let (inlet_flux, inlet_faces) = patch_flux("inlet")?;
    let (outlet_flux, outlet_faces) = patch_flux("outlet")?;
    let q_in = -inlet_flux / rho;
    let q_out = outlet_flux / rho;
    let mass = mass_balance(mesh, &result.face_flux);

    // Mass-weighted total pressure. Inlet: prescribed face velocity +
    // owner static pressure. Outlet: owner-cell velocity/pressure,
    // signed mass weighting (backflow faces carry negative weight).
    let inlet_def = case
        .boundary("inlet")
        .ok_or("impeller case needs an explicit inlet boundary")?;
    let (mut pt_in_num, mut pt_in_den) = (0.0, 0.0);
    for &fi in &inlet_faces {
        let face = &mesh.faces()[fi];
        let ub = inlet_def.velocity_at(face.centre);
        let pt = result.p[face.owner] + 0.5 * rho * (ub[0].powi(2) + ub[1].powi(2));
        let w = -result.face_flux[fi];
        pt_in_num += w * pt;
        pt_in_den += w;
    }
    let (mut pt_out_num, mut pt_out_den) = (0.0, 0.0);
    let mut angular_out = 0.0;
    for &fi in &outlet_faces {
        let face = &mesh.faces()[fi];
        let (u, v) = (result.u[face.owner], result.v[face.owner]);
        let pt = result.p[face.owner] + 0.5 * rho * (u * u + v * v);
        pt_out_num += result.face_flux[fi] * pt;
        pt_out_den += result.face_flux[fi];
        let centre = mesh.cell_centres()[face.owner];
        angular_out += result.face_flux[fi] * (centre[0] * v - centre[1] * u);
    }
    let pt_in = pt_in_num / pt_in_den;
    let pt_out = pt_out_num / pt_out_den;
    let delta_p_total = pt_out - pt_in;

    let torque_fluid_on_blades = wall_torque(
        mesh,
        "blades",
        &result.u,
        &result.v,
        &result.p,
        case.dynamic_viscosity,
        WallRotation {
            centre: mrf.centre,
            omega: 0.0,
        },
    )?;
    let torque_on_fluid = -torque_fluid_on_blades;
    let power = omega * torque_on_fluid;
    let efficiency = q_in * delta_p_total / power;

    // Blade pressure/suction sides: side faces have |n . e_theta| > 0.5;
    // the pressure (leading) side faces -e_theta for omega > 0.
    let blade_patch = mesh.patch_index("blades").ok_or("no blades patch")?;
    let (mut p_press, mut a_press, mut p_suct, mut a_suct) = (0.0, 0.0, 0.0, 0.0);
    let mut blade_faces = Vec::new();
    for &fi in mesh.patch_faces(blade_patch) {
        let face = &mesh.faces()[fi];
        let r = [
            face.centre[0] - mrf.centre[0],
            face.centre[1] - mrf.centre[1],
        ];
        let r_norm = (r[0].powi(2) + r[1].powi(2)).sqrt();
        let e_theta = [-r[1] / r_norm, r[0] / r_norm];
        let n = [face.sf[0] / face.area, face.sf[1] / face.area];
        let n_theta = n[0] * e_theta[0] + n[1] * e_theta[1];
        let side = if n_theta < -0.5 {
            p_press += result.p[face.owner] * face.area;
            a_press += face.area;
            "pressure"
        } else if n_theta > 0.5 {
            p_suct += result.p[face.owner] * face.area;
            a_suct += face.area;
            "suction"
        } else {
            "tip"
        };
        blade_faces.push(json!({
            "r": r_norm, "theta": r[1].atan2(r[0]), "p": result.p[face.owner],
            "side": side, "area": face.area,
        }));
    }

    if let Some(path) = field_out {
        let field = json!({
            "centres": mesh.cell_centres(),
            "u": result.u, "v": result.v, "p": result.p,
            "zone_of": mesh.cell_zone_of(),
            "blade_faces": blade_faces,
        });
        std::fs::write(&path, serde_json::to_string(&field)?)?;
    }

    Ok(json!({
        "case": case.name,
        "mesh_path": outcome.mesh_path.display().to_string(),
        "cells": mesh.n_cells(),
        "zones": mesh.cell_zones().iter()
            .map(|z| json!({"name": z.name, "cells": z.cells.len()}))
            .collect::<Vec<_>>(),
        "converged": result.converged,
        "iterations": result.iterations,
        "residuals": result.final_residuals().map(|r| json!({
            "continuity": r.continuity, "momentum_u": r.momentum_u,
            "momentum_v": r.momentum_v, "overall": r.overall,
        })),
        "backflow": {
            "outlet_faces": result.backflow.outlet_faces,
            "backflow_faces": result.backflow.backflow_faces,
            "backflow_fraction": result.backflow.backflow_fraction,
        },
        "mass_balance": {
            "net_flux": mass.net_flux, "gross_flux": mass.gross_flux,
            "relative_imbalance": mass.relative_imbalance,
        },
        "flow_rate_in": q_in,
        "flow_rate_out": q_out,
        "total_pressure_in": pt_in,
        "total_pressure_out": pt_out,
        "delta_p_total": delta_p_total,
        "torque_fluid_on_blades": torque_fluid_on_blades,
        "torque_on_fluid": torque_on_fluid,
        "shaft_power": power,
        "efficiency": efficiency,
        "angular_momentum_flux_out": angular_out,
        "blade_pressure_side_mean_p": p_press / a_press,
        "blade_suction_side_mean_p": p_suct / a_suct,
        "elapsed_seconds": outcome.elapsed_seconds,
    }))
}

fn main() -> BoxResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = match args.first().map(String::as_str) {
        Some("couette") => couette(&args[1..])?,
        Some("impeller") => impeller(&args[1..])?,
        _ => return Err("usage: phase5_validation couette|impeller [options]".into()),
    };
    println!("{}", serde_json::to_string(&value)?);
    Ok(())
}
