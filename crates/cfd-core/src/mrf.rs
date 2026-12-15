//! Moving reference frame (MRF) for a rotating cell zone (Phase 5).
//!
//! Absolute-velocity formulation (Fluent / OpenFOAM): the solved variable
//! is the absolute velocity `u` everywhere, so it is continuous across the
//! co-node rotating/stationary interface and no non-conformal interpolation
//! is needed. Inside the rotating zone:
//!
//! - momentum convection uses the *relative* mass flux
//!   `F_r = rho (u - omega x r) . S_f`,
//! - the only additional source is the Coriolis term `-rho (omega x u) V_P`
//!   (no separate centrifugal source — it is already contained in the
//!   relative-flux convection of the absolute velocity),
//! - continuity / pressure correction always use the *absolute* flux
//!   `F = rho u . S_f`.
//!
//! Non-circular rotating walls (impeller blades) are the critical case:
//! the continuity flux through a blade face is the true absolute swept
//! flux `F_abs,w = rho (omega x r_w) . S_w` (never hardcoded to zero —
//! that would destroy the pumping work and local mass conservation),
//! while the momentum convective flux relative to the impermeable wall is
//! `F_r,w = 0`. On a circular wall `omega x r_w` is tangential and
//! `F_abs,w` degenerates to zero automatically.

use crate::case::MrfSettings;
use crate::error::{CoreError, CoreResult};
use crate::mesh::{BoundaryCondition, UnstructuredMesh};

/// Resolved MRF configuration for one mesh: rotation data plus the
/// rotating-cell mask and rotating-wall patch mask. Built once from
/// [`MrfSettings`] + mesh zones; the solver hot loop only reads the masks
/// (no allocation, no name lookups).
#[derive(Debug, Clone, PartialEq)]
pub struct MrfConfig {
    /// Angular velocity about z [rad/s].
    pub omega: f64,
    /// Rotation centre `[x, y]`.
    pub centre: [f64; 2],
    /// Per-cell mask: `true` inside the rotating zone.
    pub cell_mask: Vec<bool>,
    /// Per-patch mask: `true` for rigidly rotating wall patches.
    pub rotating_patch_mask: Vec<bool>,
}

impl MrfConfig {
    /// Resolve settings against a mesh: the named zone must exist (the
    /// mesh zones partition the cells, so coverage/overlap were already
    /// validated at mesh construction) and every rotating-wall patch must
    /// exist and be a wall.
    pub fn from_settings(mesh: &UnstructuredMesh, settings: &MrfSettings) -> CoreResult<Self> {
        let zone = mesh.zone_index(&settings.zone_name).ok_or_else(|| {
            let available: Vec<&str> = mesh.cell_zones().iter().map(|z| z.name.as_str()).collect();
            CoreError::Numerical(format!(
                "MRF zone `{}` not found in mesh (available zones: {})",
                settings.zone_name,
                available.join(", ")
            ))
        })?;
        if !settings.omega.is_finite() || !settings.centre.iter().all(|v| v.is_finite()) {
            return Err(CoreError::Numerical(
                "MRF omega/centre must be finite".to_owned(),
            ));
        }
        let cell_mask: Vec<bool> = mesh.cell_zone_of().iter().map(|&z| z == zone).collect();
        let mut rotating_patch_mask = vec![false; mesh.patches().len()];
        for name in &settings.rotating_wall_patches {
            let patch = mesh.patch_index(name).ok_or_else(|| {
                CoreError::Numerical(format!(
                    "MRF rotating wall patch `{name}` not found in mesh"
                ))
            })?;
            if !mesh.patches()[patch].bc.is_wall() {
                return Err(CoreError::Numerical(format!(
                    "MRF rotating wall patch `{name}` is not a wall patch"
                )));
            }
            rotating_patch_mask[patch] = true;
        }
        // Patches already declared RotatingWall with the same rotation are
        // rotating walls even when not repeated in the settings list.
        for (i, patch) in mesh.patches().iter().enumerate() {
            if let BoundaryCondition::RotatingWall { centre, omega } = patch.bc {
                if centre == settings.centre && omega == settings.omega {
                    rotating_patch_mask[i] = true;
                }
            }
        }
        Ok(Self {
            omega: settings.omega,
            centre: settings.centre,
            cell_mask,
            rotating_patch_mask,
        })
    }

    /// Validate mask sizes against a mesh (guards hand-built configs).
    pub fn validate(&self, mesh: &UnstructuredMesh) -> CoreResult<()> {
        if self.cell_mask.len() != mesh.n_cells()
            || self.rotating_patch_mask.len() != mesh.patches().len()
        {
            return Err(CoreError::Numerical(
                "MRF mask sizes do not match the mesh".to_owned(),
            ));
        }
        if !self.cell_mask.iter().any(|&m| m) {
            return Err(CoreError::Numerical(
                "MRF rotating zone contains no cells".to_owned(),
            ));
        }
        Ok(())
    }

    /// Frame velocity `omega x (x - centre)` at a point.
    pub fn frame_velocity(&self, point: [f64; 2]) -> [f64; 2] {
        [
            -self.omega * (point[1] - self.centre[1]),
            self.omega * (point[0] - self.centre[0]),
        ]
    }

    /// Frame mass flux `rho (omega x r_f) . S_f` through a face.
    pub fn frame_flux(&self, density: f64, face_centre: [f64; 2], sf: [f64; 2]) -> f64 {
        let u_frame = self.frame_velocity(face_centre);
        density * (u_frame[0] * sf[0] + u_frame[1] * sf[1])
    }

    /// Whether a cell is inside the rotating zone.
    pub fn cell_rotates(&self, cell: usize) -> bool {
        self.cell_mask.get(cell).copied().unwrap_or(false)
    }

    /// Whether a patch is a rigidly rotating wall.
    pub fn patch_rotates(&self, patch: usize) -> bool {
        self.rotating_patch_mask
            .get(patch)
            .copied()
            .unwrap_or(false)
    }
}

/// Relative convective flux `F_r = F_abs - rho (omega x r_f) . S_f` for a
/// face of a rotating-zone cell; the absolute flux for a stationary cell.
pub fn relative_flux(
    mrf: Option<&MrfConfig>,
    cell_rotates: bool,
    density: f64,
    face_centre: [f64; 2],
    sf: [f64; 2],
    absolute_flux: f64,
) -> f64 {
    match mrf {
        Some(mrf) if cell_rotates => absolute_flux - mrf.frame_flux(density, face_centre, sf),
        _ => absolute_flux,
    }
}

/// Coriolis source `-rho (omega x u) V_P` for a rotating-zone cell:
/// `(rho omega v V_P, -rho omega u V_P)`. No centrifugal source is added.
pub fn coriolis_source(omega: f64, density: f64, velocity: [f64; 2], volume: f64) -> [f64; 2] {
    [
        density * omega * velocity[1] * volume,
        -density * omega * velocity[0] * volume,
    ]
}

/// Absolute swept flux through a rotating wall face,
/// `F_abs,w = rho (omega x r_w) . S_w`. Exactly zero on circular walls
/// (frame velocity tangential), non-zero on blade faces.
pub fn swept_wall_flux(
    omega: f64,
    centre: [f64; 2],
    density: f64,
    face_centre: [f64; 2],
    sf: [f64; 2],
) -> f64 {
    let u_wall = [
        -omega * (face_centre[1] - centre[1]),
        omega * (face_centre[0] - centre[0]),
    ];
    density * (u_wall[0] * sf[0] + u_wall[1] * sf[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryCondition, Patch};

    fn two_zone_mesh() -> CoreResult<UnstructuredMesh> {
        // 2x1 quads: left cell zone "rotor", right cell zone "stator".
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let nodes = vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
        ];
        let cells = vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]];
        let patches = vec![
            Patch::new("west", wall),
            Patch::new("east", wall),
            Patch::new("south", wall),
            Patch::new("north", wall),
        ];
        let boundary = [
            (0, 3, 0),
            (2, 5, 1),
            (1, 0, 2),
            (2, 1, 2),
            (3, 4, 3),
            (4, 5, 3),
        ];
        UnstructuredMesh::from_cells_with_zones(
            nodes,
            cells,
            patches,
            &boundary,
            vec!["rotor".to_owned(), "stator".to_owned()],
            vec![0, 1],
        )
    }

    #[test]
    fn zones_partition_and_mrf_resolution() -> CoreResult<()> {
        let mesh = two_zone_mesh()?;
        assert_eq!(mesh.cell_zones().len(), 2);
        assert_eq!(mesh.cell_zones()[0].cells, [0]);
        let settings = MrfSettings {
            zone_name: "rotor".to_owned(),
            omega: 2.0,
            centre: [0.0, 0.0],
            rotating_wall_patches: vec!["west".to_owned()],
        };
        let mrf = MrfConfig::from_settings(&mesh, &settings)?;
        assert_eq!(mrf.cell_mask, [true, false]);
        assert!(mrf.patch_rotates(0) && !mrf.patch_rotates(1));
        // Unknown zone / patch are structured errors, never silent.
        let bad = MrfSettings {
            zone_name: "nope".to_owned(),
            ..settings.clone()
        };
        assert!(MrfConfig::from_settings(&mesh, &bad).is_err());
        let bad_patch = MrfSettings {
            rotating_wall_patches: vec!["nope".to_owned()],
            ..settings
        };
        assert!(MrfConfig::from_settings(&mesh, &bad_patch).is_err());
        Ok(())
    }

    #[test]
    fn zone_validation_rejects_incomplete_coverage_and_empty_zone() {
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        let nodes = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let cells = vec![vec![0, 1, 2, 3]];
        let patches = vec![Patch::new("wall", wall)];
        let boundary = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 0, 0)];
        // Coverage: 0 assignments for 1 cell.
        assert!(UnstructuredMesh::from_cells_with_zones(
            nodes.clone(),
            cells.clone(),
            patches.clone(),
            &boundary,
            vec!["fluid".to_owned()],
            vec![],
        )
        .is_err());
        // Empty second zone.
        assert!(UnstructuredMesh::from_cells_with_zones(
            nodes,
            cells,
            patches,
            &boundary,
            vec!["fluid".to_owned(), "rotor".to_owned()],
            vec![0],
        )
        .is_err());
    }

    #[test]
    fn relative_flux_and_coriolis_match_absolute_velocity_formula() {
        let mrf = MrfConfig {
            omega: 3.0,
            centre: [0.0, 0.0],
            cell_mask: vec![true],
            rotating_patch_mask: vec![],
        };
        // Face at (1,0) with Sf=(0.5,0): frame velocity (0,3), frame flux 0.
        let f = relative_flux(Some(&mrf), true, 1.0, [1.0, 0.0], [0.5, 0.0], 2.0);
        assert!((f - 2.0).abs() < 1.0e-15);
        // Face at (0,1) with Sf=(0.5,0): frame velocity (-3,0),
        // frame flux -1.5, so F_r = F_abs + 1.5.
        let f = relative_flux(Some(&mrf), true, 1.0, [0.0, 1.0], [0.5, 0.0], 2.0);
        assert!((f - 3.5).abs() < 1.0e-15);
        // Stationary cell keeps the absolute flux.
        let f = relative_flux(Some(&mrf), false, 1.0, [0.0, 1.0], [0.5, 0.0], 2.0);
        assert!((f - 2.0).abs() < 1.0e-15);
        // Coriolis: solid-body rotation u = omega x r at (1,0) is (0,3);
        // source must equal rho omega^2 r V = (9, 0) V (balances the
        // centrifugal pressure gradient, no extra centrifugal term).
        let s = coriolis_source(3.0, 1.0, [0.0, 3.0], 2.0);
        assert!((s[0] - 18.0).abs() < 1.0e-12 && s[1].abs() < 1.0e-12);
    }

    #[test]
    fn swept_flux_zero_on_circle_nonzero_on_blade() {
        // Circular wall face at (1,0), Sf radial (0.1, 0): swept flux 0.
        let f = swept_wall_flux(2.0, [0.0, 0.0], 1.0, [1.0, 0.0], [0.1, 0.0]);
        assert!(f.abs() < 1.0e-15);
        // Blade-like face at (0.5, 0) with Sf=(0, 0.1) (normal tangential):
        // u_w = (0, 1), F_abs,w = 0.1, not hardcoded to zero.
        let f = swept_wall_flux(2.0, [0.0, 0.0], 1.0, [0.5, 0.0], [0.0, 0.1]);
        assert!((f - 0.1).abs() < 1.0e-15);
    }
    fn polar_couette(nr: usize, nt: usize, dual: bool) -> CoreResult<UnstructuredMesh> {
        let mut nodes = Vec::new();
        for i in 0..=nr {
            let r = 1.0 + i as f64 / nr as f64;
            for j in 0..nt {
                let theta = 2.0 * std::f64::consts::PI * j as f64 / nt as f64;
                nodes.push([r * theta.cos(), r * theta.sin()]);
            }
        }
        let node = |i: usize, j: usize| i * nt + (j % nt);
        let mut cells = Vec::new();
        let mut zone_of = Vec::new();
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
                    omega: 1.0,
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
        UnstructuredMesh::from_cells_with_zones(
            nodes,
            cells,
            patches,
            &boundary,
            if dual {
                vec!["rotor".to_owned(), "stator".to_owned()]
            } else {
                vec!["fluid".to_owned()]
            },
            zone_of,
        )
    }

    #[test]
    fn dual_zone_mrf_couette_torque_matches_single_domain_and_analytic() -> CoreResult<()> {
        use crate::case::CaseDefinition;
        use crate::postprocess::{wall_torque, WallRotation};
        use crate::simple::{solve_steady, SteadyConfig};
        use crate::solve_control::SolveControl;
        let analytic = -8.0 * 0.01 / 3.0 * 2.0 * std::f64::consts::PI;
        let mut torques = Vec::new();
        for dual in [false, true] {
            let mesh = polar_couette(16, 64, dual)?;
            let mut case = CaseDefinition {
                dynamic_viscosity: 0.01,
                max_iterations: 5000,
                residual_tolerance: 1.0e-6,
                ..CaseDefinition::default()
            };
            if dual {
                case.mrf = Some(MrfSettings {
                    zone_name: "rotor".to_owned(),
                    omega: 1.0,
                    centre: [0.0, 0.0],
                    rotating_wall_patches: vec!["inner".to_owned()],
                });
            }
            let mut config = SteadyConfig {
                initial_velocity: [0.0, 0.0],
                ..SteadyConfig::from_case(&case, 1.0)
            };
            config.attach_mrf(&mesh, &case)?;
            let result = solve_steady(&mesh, &config, &SolveControl::new())?;
            assert!(result.converged, "dual={dual}");
            let torque = wall_torque(
                &mesh,
                "inner",
                &result.u,
                &result.v,
                &result.p,
                0.01,
                WallRotation {
                    centre: [0.0, 0.0],
                    omega: 0.0,
                },
            )?;
            torques.push(torque);
        }
        let rel_diff = (torques[1] - torques[0]).abs() / torques[0].abs();
        assert!(
            rel_diff < 0.025,
            "single {} dual {} rel {rel_diff}",
            torques[0],
            torques[1]
        );
        for torque in &torques {
            let err = (torque - analytic).abs() / analytic.abs();
            // Coarse nr=16 mesh; the fine-mesh accuracy gate is in validation.
            assert!(err < 0.10, "torque {torque} analytic {analytic} err {err}");
        }
        Ok(())
    }

    #[test]
    fn transient_mrf_frozen_rotor_smoke() -> CoreResult<()> {
        use crate::case::CaseDefinition;
        use crate::solve_control::SolveControl;
        use crate::transient::{solve_transient, TransientConfig};
        let mesh = polar_couette(8, 32, true)?;
        let mut case = CaseDefinition {
            dynamic_viscosity: 0.01,
            solver: crate::case::SolverKind::Transient,
            time_step: Some(0.05),
            end_time: Some(0.25),
            max_iterations: 20,
            ..CaseDefinition::default()
        };
        case.mrf = Some(MrfSettings {
            zone_name: "rotor".to_owned(),
            omega: 1.0,
            centre: [0.0, 0.0],
            rotating_wall_patches: vec!["inner".to_owned()],
        });
        let mut config = TransientConfig::from_case(&case)?;
        config.initial_velocity = [0.0, 0.0];
        config.attach_mrf(&mesh, &case)?;
        let result = solve_transient(&mesh, &config, &SolveControl::new(), None)?;
        assert_eq!(result.steps, 5);
        assert!(result
            .u
            .iter()
            .chain(result.v.iter())
            .all(|x| x.is_finite()));
        // Inner wall drags fluid in +theta: mean angular momentum > 0.
        let mean_utheta: f64 = mesh
            .cell_centres()
            .iter()
            .zip(result.u.iter().zip(result.v.iter()))
            .map(|(c, (u, v))| {
                let r = (c[0].powi(2) + c[1].powi(2)).sqrt();
                (-u * c[1] + v * c[0]) / r
            })
            .sum::<f64>()
            / mesh.n_cells() as f64;
        assert!(mean_utheta > 0.005, "mean u_theta {mean_utheta}");
        Ok(())
    }
}
