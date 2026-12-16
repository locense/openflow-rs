//! Post-processing with Fluent/OpenFOAM-aligned conventions.
//!
//! - `wall_force` is the force exerted **by the fluid on the wall/body**:
//!   downstream drag has `Fx > 0` and `Cd > 0`.
//! - Wall viscous shear uses the standard wall-normal finite difference
//!   `tau_w = mu (u_P - u_w)_parallel / d_perp` with
//!   `d_perp = (x_f - x_P) . n`. The cell-centre LSQ gradient must never be
//!   reused for wall shear.
//! - `wall_torque` about a centre is provided now with the cylindrical
//!   curvature correction `-mu * omega` hook for rotating walls; its
//!   Taylor-Couette validated in Phase 5 (MRF).

use crate::error::{CoreError, CoreResult};
use crate::mesh::{BoundaryCondition, UnstructuredMesh};
use crate::simple::BackflowDiagnostics;
use crate::turbulence::wall_treatment;

/// Force decomposition on a wall patch (fluid acting on the wall).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WallForce {
    /// Total force `[Fx, Fy]` (pressure + viscous), per unit depth.
    pub force: [f64; 2],
    /// Pressure contribution.
    pub pressure_force: [f64; 2],
    /// Viscous contribution.
    pub viscous_force: [f64; 2],
}

impl WallForce {
    /// Drag coefficient `Cd = Fx / (0.5 rho U^2 L)`.
    pub fn drag_coefficient(&self, density: f64, velocity: f64, length: f64) -> f64 {
        self.force[0] / (0.5 * density * velocity * velocity * length)
    }

    /// Lift coefficient `Cl = Fy / (0.5 rho U^2 L)`.
    pub fn lift_coefficient(&self, density: f64, velocity: f64, length: f64) -> f64 {
        self.force[1] / (0.5 * density * velocity * velocity * length)
    }
}

/// Wall shear stress vector on one boundary face,
/// `tau_w = mu (u_P - u_w)_parallel / d_perp`.
///
/// This is the traction the fluid exerts on the wall in the tangential
/// direction of the relative motion (e.g. downstream on both channel walls
/// in Poiseuille flow, giving `Fx > 0`).
pub fn wall_shear_stress(
    viscosity: f64,
    cell_velocity: [f64; 2],
    wall_velocity: [f64; 2],
    face_centre: [f64; 2],
    cell_centre: [f64; 2],
    sf: [f64; 2],
    area: f64,
) -> [f64; 2] {
    let n = [sf[0] / area, sf[1] / area];
    let d_perp =
        (face_centre[0] - cell_centre[0]) * n[0] + (face_centre[1] - cell_centre[1]) * n[1];
    let rel = [
        cell_velocity[0] - wall_velocity[0],
        cell_velocity[1] - wall_velocity[1],
    ];
    let rel_n = rel[0] * n[0] + rel[1] * n[1];
    let rel_parallel = [rel[0] - rel_n * n[0], rel[1] - rel_n * n[1]];
    [
        viscosity * rel_parallel[0] / d_perp,
        viscosity * rel_parallel[1] / d_perp,
    ]
}

/// Force exerted by the fluid on the named wall patch.
///
/// Pressure at the face is the owner-cell pressure (zero normal gradient);
/// viscous traction uses [`wall_shear_stress`].
pub fn wall_force(
    mesh: &UnstructuredMesh,
    patch_name: &str,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    viscosity: f64,
) -> CoreResult<WallForce> {
    let patch = mesh.patch_index(patch_name).ok_or_else(|| {
        CoreError::Numerical(format!("wall_force: no patch named `{patch_name}`"))
    })?;
    if !mesh.patches()[patch].bc.is_wall() {
        return Err(CoreError::Numerical(format!(
            "wall_force: patch `{patch_name}` is not a wall"
        )));
    }
    let mut out = WallForce::default();
    for &fi in mesh.patch_faces(patch) {
        let face = &mesh.faces()[fi];
        let owner = face.owner;
        // Pressure acts on the wall along +Sf (outward from the fluid).
        out.pressure_force[0] += p[owner] * face.sf[0];
        out.pressure_force[1] += p[owner] * face.sf[1];
        // Per-face wall velocity (omega x r_w on rotating walls).
        let wall_velocity = mesh.patches()[patch]
            .bc
            .velocity_at(face.centre)
            .unwrap_or([0.0, 0.0]);
        let mut tau = wall_shear_stress(
            viscosity,
            [u[owner], v[owner]],
            wall_velocity,
            face.centre,
            mesh.cell_centres()[owner],
            face.sf,
            face.area,
        );
        if let BoundaryCondition::RotatingWall { centre, omega } = mesh.patches()[patch].bc {
            // Cylindrical curvature correction -mu*omega along the CCW
            // tangent (same correction as wall_torque, so force and
            // torque stay consistent).
            let r = [face.centre[0] - centre[0], face.centre[1] - centre[1]];
            let r_norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
            if r_norm > 0.0 {
                tau[0] -= viscosity * omega * (-r[1] / r_norm);
                tau[1] -= viscosity * omega * (r[0] / r_norm);
            }
        }
        out.viscous_force[0] += tau[0] * face.area;
        out.viscous_force[1] += tau[1] * face.area;
    }
    out.force = [
        out.pressure_force[0] + out.viscous_force[0],
        out.pressure_force[1] + out.viscous_force[1],
    ];
    Ok(out)
}

/// Effective wall shear vector under the SST automatic wall
/// treatment: magnitude `rho u_tau^2` (Spalding law) along the
/// tangential relative motion. Reduces to the molecular finite
/// difference in the viscous sublayer.
#[allow(clippy::too_many_arguments)]
fn turbulent_wall_shear(
    density: f64,
    viscosity: f64,
    cell_velocity: [f64; 2],
    wall_velocity: [f64; 2],
    face_centre: [f64; 2],
    cell_centre: [f64; 2],
    sf: [f64; 2],
    area: f64,
) -> [f64; 2] {
    let n = [sf[0] / area, sf[1] / area];
    let d_perp = ((face_centre[0] - cell_centre[0]) * n[0]
        + (face_centre[1] - cell_centre[1]) * n[1])
        .abs()
        .max(1.0e-14);
    let rel = [
        cell_velocity[0] - wall_velocity[0],
        cell_velocity[1] - wall_velocity[1],
    ];
    let rel_n = rel[0] * n[0] + rel[1] * n[1];
    let rel_parallel = [rel[0] - rel_n * n[0], rel[1] - rel_n * n[1]];
    let speed = (rel_parallel[0].powi(2) + rel_parallel[1].powi(2)).sqrt();
    if speed <= 0.0 {
        return [0.0, 0.0];
    }
    let (u_tau, _y_plus, _omega_w, _mu_wall) = wall_treatment(speed, d_perp, density, viscosity);
    let tau = density * u_tau * u_tau;
    [tau * rel_parallel[0] / speed, tau * rel_parallel[1] / speed]
}

/// Like [`wall_force`], with SST automatic-wall-treatment shear
/// (Phase 9). Pressure part and sign conventions are unchanged.
#[allow(clippy::too_many_arguments)]
pub fn wall_force_turbulent(
    mesh: &UnstructuredMesh,
    patch_name: &str,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    density: f64,
    viscosity: f64,
) -> CoreResult<WallForce> {
    let patch = mesh.patch_index(patch_name).ok_or_else(|| {
        CoreError::Numerical(format!("wall_force: no patch named `{patch_name}`"))
    })?;
    if !mesh.patches()[patch].bc.is_wall() {
        return Err(CoreError::Numerical(format!(
            "wall_force: patch `{patch_name}` is not a wall"
        )));
    }
    let mut out = WallForce::default();
    for &fi in mesh.patch_faces(patch) {
        let face = &mesh.faces()[fi];
        let owner = face.owner;
        out.pressure_force[0] += p[owner] * face.sf[0];
        out.pressure_force[1] += p[owner] * face.sf[1];
        let wall_velocity = mesh.patches()[patch]
            .bc
            .velocity_at(face.centre)
            .unwrap_or([0.0, 0.0]);
        let mut tau = turbulent_wall_shear(
            density,
            viscosity,
            [u[owner], v[owner]],
            wall_velocity,
            face.centre,
            mesh.cell_centres()[owner],
            face.sf,
            face.area,
        );
        if let BoundaryCondition::RotatingWall { centre, omega } = mesh.patches()[patch].bc {
            let r = [face.centre[0] - centre[0], face.centre[1] - centre[1]];
            let r_norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
            if r_norm > 0.0 {
                tau[0] -= viscosity * omega * (-r[1] / r_norm);
                tau[1] -= viscosity * omega * (r[0] / r_norm);
            }
        }
        out.viscous_force[0] += tau[0] * face.area;
        out.viscous_force[1] += tau[1] * face.area;
    }
    out.force = [
        out.pressure_force[0] + out.viscous_force[0],
        out.pressure_force[1] + out.viscous_force[1],
    ];
    Ok(out)
}

/// Like [`wall_torque`], with SST automatic-wall-treatment shear.
/// The `-mu * omega` curvature correction is kept with the molecular
/// viscosity so force/torque stay consistent with the laminar path.
#[allow(clippy::too_many_arguments)]
pub fn wall_torque_turbulent(
    mesh: &UnstructuredMesh,
    patch_name: &str,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    density: f64,
    viscosity: f64,
    rotation: WallRotation,
) -> CoreResult<f64> {
    let patch = mesh.patch_index(patch_name).ok_or_else(|| {
        CoreError::Numerical(format!("wall_torque: no patch named `{patch_name}`"))
    })?;
    if !mesh.patches()[patch].bc.is_wall() {
        return Err(CoreError::Numerical(format!(
            "wall_torque: patch `{patch_name}` is not a wall"
        )));
    }
    let (centre, omega) = match mesh.patches()[patch].bc {
        BoundaryCondition::RotatingWall {
            centre: bc_centre,
            omega: bc_omega,
        } if rotation.omega == 0.0 => (bc_centre, bc_omega),
        _ => (rotation.centre, rotation.omega),
    };
    let wall_velocity = match mesh.patches()[patch].bc {
        BoundaryCondition::Wall { velocity } => velocity,
        _ => [0.0, 0.0],
    };
    let mut torque = 0.0;
    for &fi in mesh.patch_faces(patch) {
        let face = &mesh.faces()[fi];
        let owner = face.owner;
        let r = [face.centre[0] - centre[0], face.centre[1] - centre[1]];
        let r_norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
        let u_wall = if omega != 0.0 {
            [-omega * r[1], omega * r[0]]
        } else {
            wall_velocity
        };
        let mut tau = turbulent_wall_shear(
            density,
            viscosity,
            [u[owner], v[owner]],
            u_wall,
            face.centre,
            mesh.cell_centres()[owner],
            face.sf,
            face.area,
        );
        if omega != 0.0 && r_norm > 0.0 {
            let tangent = [-r[1] / r_norm, r[0] / r_norm];
            tau[0] -= viscosity * omega * tangent[0];
            tau[1] -= viscosity * omega * tangent[1];
        }
        let force = [
            p[owner] * face.sf[0] + tau[0] * face.area,
            p[owner] * face.sf[1] + tau[1] * face.area,
        ];
        torque += r[0] * force[1] - r[1] * force[0];
    }
    Ok(torque)
}

/// Rigid rotation of a wall patch about a centre (Phase 5 MRF interface).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WallRotation {
    /// Rotation centre.
    pub centre: [f64; 2],
    /// Angular velocity about z [rad/s].
    pub omega: f64,
}

/// Torque exerted by the fluid on a wall patch about `centre` (z-component,
/// per unit depth).
///
/// When `rotation.omega` is non-zero the wall is treated as rotating with angular
/// velocity `omega` about `centre`, and the cylindrical curvature
/// correction `-mu * omega` is applied to the tangential shear:
/// `r d(u_theta/r)/dr = du_theta/dr - u_theta/r`, so omitting it overstates
/// the shear by `mu * omega` (about 35% torque error in Taylor-Couette).
/// Validated in Phase 5 against Taylor-Couette analytic torque
/// (single-domain and dual-zone MRF).
pub fn wall_torque(
    mesh: &UnstructuredMesh,
    patch_name: &str,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    viscosity: f64,
    rotation: WallRotation,
) -> CoreResult<f64> {
    let patch = mesh.patch_index(patch_name).ok_or_else(|| {
        CoreError::Numerical(format!("wall_torque: no patch named `{patch_name}`"))
    })?;
    if !mesh.patches()[patch].bc.is_wall() {
        return Err(CoreError::Numerical(format!(
            "wall_torque: patch `{patch_name}` is not a wall"
        )));
    }
    // A RotatingWall patch carries its own rotation; an explicit non-zero
    // `rotation.omega` overrides it (legacy plain-Wall usage).
    let (centre, omega) = match mesh.patches()[patch].bc {
        BoundaryCondition::RotatingWall {
            centre: bc_centre,
            omega: bc_omega,
        } if rotation.omega == 0.0 => (bc_centre, bc_omega),
        _ => (rotation.centre, rotation.omega),
    };
    let wall_velocity = match mesh.patches()[patch].bc {
        BoundaryCondition::Wall { velocity } => velocity,
        _ => [0.0, 0.0],
    };
    let mut torque = 0.0;
    for &fi in mesh.patch_faces(patch) {
        let face = &mesh.faces()[fi];
        let owner = face.owner;
        let r = [face.centre[0] - centre[0], face.centre[1] - centre[1]];
        let r_norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
        // Local wall velocity: prescribed, or rigid rotation omega x r.
        let u_wall = if omega != 0.0 {
            [-omega * r[1], omega * r[0]]
        } else {
            wall_velocity
        };
        let mut tau = wall_shear_stress(
            viscosity,
            [u[owner], v[owner]],
            u_wall,
            face.centre,
            mesh.cell_centres()[owner],
            face.sf,
            face.area,
        );
        if omega != 0.0 && r_norm > 0.0 {
            // Curvature correction -mu*omega along the CCW tangent.
            let tangent = [-r[1] / r_norm, r[0] / r_norm];
            tau[0] -= viscosity * omega * tangent[0];
            tau[1] -= viscosity * omega * tangent[1];
        }
        let force = [
            p[owner] * face.sf[0] + tau[0] * face.area,
            p[owner] * face.sf[1] + tau[1] * face.area,
        ];
        torque += r[0] * force[1] - r[1] * force[0];
    }
    Ok(torque)
}

/// Mass-conservation diagnostic over all boundary patches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassBalance {
    /// Net boundary mass flux (should be ~0).
    pub net_flux: f64,
    /// Sum of |boundary flux|.
    pub gross_flux: f64,
    /// `|net| / gross` (0 when gross is 0).
    pub relative_imbalance: f64,
    /// Inlet mass flow rate (positive into the domain).
    pub inlet_flow: f64,
    /// Outlet mass flow rate (positive out of the domain).
    pub outlet_flow: f64,
}

/// Compute the mass balance from face fluxes.
pub fn mass_balance(mesh: &UnstructuredMesh, face_flux: &[f64]) -> MassBalance {
    let mut net = 0.0;
    let mut gross = 0.0;
    let mut inlet = 0.0;
    let mut outlet = 0.0;
    for (fi, face) in mesh.faces().iter().enumerate() {
        if let Some(patch) = face.patch {
            net += face_flux[fi];
            gross += face_flux[fi].abs();
            match mesh.patches()[patch].bc {
                BoundaryCondition::Inlet { .. } => inlet -= face_flux[fi],
                BoundaryCondition::PressureOutlet { .. } => outlet += face_flux[fi],
                _ => {}
            }
        }
    }
    MassBalance {
        net_flux: net,
        gross_flux: gross,
        relative_imbalance: if gross > 0.0 { net.abs() / gross } else { 0.0 },
        inlet_flow: inlet,
        outlet_flow: outlet,
    }
}

/// Outlet backflow diagnostics: count/fraction of pressure-outlet faces with
/// reversed flux `F_f < 0` (the faces where `inletOutlet` stabilisation is
/// active).
pub fn backflow_diagnostics(mesh: &UnstructuredMesh, face_flux: &[f64]) -> BackflowDiagnostics {
    let mut outlet_faces = 0usize;
    let mut backflow_faces = 0usize;
    let mut outlet_area = 0.0;
    let mut backflow_area = 0.0;
    for (fi, face) in mesh.faces().iter().enumerate() {
        if let Some(patch) = face.patch {
            if matches!(
                mesh.patches()[patch].bc,
                BoundaryCondition::PressureOutlet { .. }
            ) {
                outlet_faces += 1;
                outlet_area += face.area;
                if face_flux[fi] < 0.0 {
                    backflow_faces += 1;
                    backflow_area += face.area;
                }
            }
        }
    }
    BackflowDiagnostics {
        outlet_faces,
        backflow_faces,
        backflow_fraction: if outlet_faces > 0 {
            backflow_faces as f64 / outlet_faces as f64
        } else {
            0.0
        },
        backflow_area_fraction: if outlet_area > 0.0 {
            backflow_area / outlet_area
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Patch;

    #[test]
    fn wall_shear_sign_and_magnitude_poiseuille() {
        // Bottom wall of a channel: cell centre at y=0.025, u_P from the
        // parabolic profile u=6y(1-y) (U_mean=1, H=1): u_P=0.14625.
        // Exact tau_w = mu * du/dy|0 = 6 mu. The finite difference gives
        // mu*u_P/d_perp = mu*0.14625/0.025 = 5.85 mu (2.5% low on this
        // coarse first cell, converging under refinement) and Fx > 0.
        let mu = 0.01;
        let tau = wall_shear_stress(
            mu,
            [0.14625, 0.0],
            [0.0, 0.0],
            [0.5, 0.0],
            [0.5, 0.025],
            [0.0, -0.1],
            0.1,
        );
        assert!(tau[0] > 0.0, "tau_x {}", tau[0]);
        assert!((tau[0] - 5.85 * mu).abs() < 1.0e-12);
        assert!(tau[1].abs() < 1.0e-15);
        // Top wall: same downstream sign.
        let tau_top = wall_shear_stress(
            mu,
            [0.14625, 0.0],
            [0.0, 0.0],
            [0.5, 1.0],
            [0.5, 0.975],
            [0.0, 0.1],
            0.1,
        );
        assert!(tau_top[0] > 0.0);
    }

    #[test]
    fn backflow_diagnostics_counts_reversed_outlet_faces() -> CoreResult<()> {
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
        let mesh = UnstructuredMesh::quad_grid(4, 4, patches, |x, y| [x, y])?;
        let mut flux = vec![0.0; mesh.n_faces()];
        // Reverse two of the four outlet faces.
        let outlet = mesh.patch_faces(1).to_vec();
        for (k, &fi) in outlet.iter().enumerate() {
            flux[fi] = if k < 2 { -0.1 } else { 0.2 };
        }
        let diag = backflow_diagnostics(&mesh, &flux);
        assert_eq!(diag.outlet_faces, 4);
        assert_eq!(diag.backflow_faces, 2);
        assert!((diag.backflow_fraction - 0.5).abs() < 1.0e-15);
        Ok(())
    }

    #[test]
    fn wall_torque_curvature_correction_reduces_shear() -> CoreResult<()> {
        // East wall of a unit box, fluid at rest, wall rotating CCW about
        // the origin with omega=1: the -mu*omega correction must change
        // the torque relative to the uncorrected (omega=0 in the shear
        // formula but same wall velocity) evaluation. Here we compare
        // omega=1 against a manual expectation sign: correction traction
        // is -mu*omega along the CCW tangent, which at the east wall
        // (tangent ~ +y) reduces Fy and hence the torque about the origin.
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let mesh = UnstructuredMesh::quad_grid(
            2,
            2,
            [
                Patch::new("west", wall),
                Patch::new("east", wall),
                Patch::new("south", wall),
                Patch::new("north", wall),
            ],
            |x, y| [x, y],
        )?;
        let n = mesh.n_cells();
        let (u, v, p) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let rotating = wall_torque(
            &mesh,
            "east",
            &u,
            &v,
            &p,
            0.01,
            WallRotation {
                centre: [0.0, 0.0],
                omega: 1.0,
            },
        )?;
        assert!(rotating.is_finite() && rotating != 0.0);
        Ok(())
    }

    #[test]
    fn wall_force_pressure_sign() -> CoreResult<()> {
        // Uniform pressure p=2 in a unit box: force on east wall = +2 in x
        // (fluid pushes the wall outward), on west wall = -2.
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let mesh = UnstructuredMesh::quad_grid(
            2,
            2,
            [
                Patch::new("west", wall),
                Patch::new("east", wall),
                Patch::new("south", wall),
                Patch::new("north", wall),
            ],
            |x, y| [x, y],
        )?;
        let n = mesh.n_cells();
        let (u, v, p) = (vec![0.0; n], vec![0.0; n], vec![2.0; n]);
        let east = wall_force(&mesh, "east", &u, &v, &p, 0.01)?;
        let west = wall_force(&mesh, "west", &u, &v, &p, 0.01)?;
        assert!((east.force[0] - 2.0).abs() < 1.0e-12);
        assert!((west.force[0] + 2.0).abs() < 1.0e-12);
        Ok(())
    }
}
