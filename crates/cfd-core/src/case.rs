//! Declarative case definition shared verbatim by the CLI and the MCP layer.
//!
//! This is pure data (serde derives only; no file I/O here — parsing lives in
//! `cfd-io`). Both entry points therefore see identical defaults, which is a
//! hard project constraint.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::linalg::PreconditionerKind;

/// Which solver a case runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SolverKind {
    /// Steady SIMPLE (Phase 1).
    #[default]
    Steady,
    /// Transient PIMPLE (Phase 4).
    Transient,
}

/// Time-integration scheme for transient cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TimeScheme {
    /// Backward Euler (BDF1).
    BackwardEuler,
    /// Second-order backward differentiation (default; first step is BDF1).
    #[default]
    Bdf2,
}

/// Moving-reference-frame settings for a rotating cell zone (Phase 5).
///
/// Absolute velocity is kept everywhere; inside the rotating zone the solver
/// uses the relative flux and adds only the Coriolis source term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MrfSettings {
    /// Name of the rotating cell zone (Gmsh physical surface).
    pub zone_name: String,
    /// Angular velocity about the z axis [rad/s]; sign gives direction.
    pub omega: f64,
    /// Rotation centre `[x, y]`.
    pub centre: [f64; 2],
}

impl Default for MrfSettings {
    fn default() -> Self {
        Self {
            zone_name: String::new(),
            omega: 0.0,
            centre: [0.0, 0.0],
        }
    }
}

/// Declarative definition of one simulation case (`case.toml` / JSON).
///
/// Defaults encode validated project choices, notably:
/// `pressure_inner_tolerance = 0.05` for the IC(0)-preconditioned pressure
/// PCG, and Venkatakrishnan `limiter_k` of 5.0 (steady) / 1.0 (transient).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaseDefinition {
    /// Human-readable case name.
    pub name: String,
    /// Steady or transient solver.
    pub solver: SolverKind,
    /// Path to the mesh file (`.msh`), when the case is mesh-based.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh_path: Option<String>,
    /// Fluid density rho [kg/m^3] (f64 everywhere in this project).
    pub density: f64,
    /// Dynamic viscosity mu [Pa*s].
    pub dynamic_viscosity: f64,
    /// Inlet velocity `[u, v]` [m/s].
    pub inlet_velocity: [f64; 2],
    /// Relative tolerance of the inner pressure PCG iterations.
    pub pressure_inner_tolerance: f64,
    /// Pressure preconditioner: IC(0) (default) or Jacobi (comparison).
    pub pressure_preconditioner: PreconditionerKind,
    /// Momentum under-relaxation factor (SIMPLE/PIMPLE).
    pub momentum_under_relaxation: f64,
    /// Pressure under-relaxation factor (SIMPLE/PIMPLE).
    pub pressure_under_relaxation: f64,
    /// Venkatakrishnan limiter constant. `None` means "auto": 5.0 for steady
    /// cases, 1.0 for transient cases (see [`CaseDefinition::effective_limiter_k`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limiter_k: Option<f64>,
    /// Maximum outer iterations (steady) or PIMPLE outer iterations per step.
    pub max_iterations: u64,
    /// Normalised-residual convergence target (mesh-refinement independent).
    pub residual_tolerance: f64,
    /// Time scheme (transient cases).
    pub time_scheme: TimeScheme,
    /// Fixed time step [s] (required for transient cases).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_step: Option<f64>,
    /// End time [s] (required for transient cases).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
    /// Optional MRF rotating-zone settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mrf: Option<MrfSettings>,
}

impl Default for CaseDefinition {
    fn default() -> Self {
        Self {
            name: "unnamed-case".to_owned(),
            solver: SolverKind::Steady,
            mesh_path: None,
            density: 1.0,
            dynamic_viscosity: 0.01,
            inlet_velocity: [1.0, 0.0],
            pressure_inner_tolerance: 0.05,
            pressure_preconditioner: PreconditionerKind::Ic0,
            momentum_under_relaxation: 0.7,
            pressure_under_relaxation: 0.3,
            limiter_k: None,
            max_iterations: 1000,
            residual_tolerance: 1.0e-6,
            time_scheme: TimeScheme::Bdf2,
            time_step: None,
            end_time: None,
            mrf: None,
        }
    }
}

impl CaseDefinition {
    /// Default case for the given solver kind (shared by CLI and MCP).
    pub fn for_solver(solver: SolverKind) -> Self {
        Self {
            solver,
            ..Self::default()
        }
    }

    /// Effective Venkatakrishnan limiter constant: the explicit value when
    /// set, otherwise 5.0 (steady) / 1.0 (transient).
    pub fn effective_limiter_k(&self) -> f64 {
        self.limiter_k.unwrap_or(match self.solver {
            SolverKind::Steady => 5.0,
            SolverKind::Transient => 1.0,
        })
    }

    /// Fill in auto defaults (currently `limiter_k`) so a serialised case is
    /// fully explicit and reproducible.
    pub fn normalize(&mut self) {
        if self.limiter_k.is_none() {
            self.limiter_k = Some(self.effective_limiter_k());
        }
    }

    /// Validate physical and numerical parameters.
    pub fn validate(&self) -> CoreResult<()> {
        fn positive(field: &'static str, value: f64) -> CoreResult<()> {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(CoreError::invalid_case(
                    field,
                    format!("must be finite and > 0, got {value}"),
                ))
            }
        }

        if self.name.trim().is_empty() {
            return Err(CoreError::invalid_case("name", "must not be empty"));
        }
        positive("density", self.density)?;
        positive("dynamic_viscosity", self.dynamic_viscosity)?;
        if !self.inlet_velocity.iter().all(|v| v.is_finite()) {
            return Err(CoreError::invalid_case(
                "inlet_velocity",
                "components must be finite",
            ));
        }
        if !(self.pressure_inner_tolerance.is_finite()
            && self.pressure_inner_tolerance > 0.0
            && self.pressure_inner_tolerance < 1.0)
        {
            return Err(CoreError::invalid_case(
                "pressure_inner_tolerance",
                format!("must be in (0, 1), got {}", self.pressure_inner_tolerance),
            ));
        }
        for (field, value) in [
            ("momentum_under_relaxation", self.momentum_under_relaxation),
            ("pressure_under_relaxation", self.pressure_under_relaxation),
        ] {
            if !(value.is_finite() && value > 0.0 && value <= 1.0) {
                return Err(CoreError::invalid_case(
                    field,
                    format!("must be in (0, 1], got {value}"),
                ));
            }
        }
        if let Some(k) = self.limiter_k {
            positive("limiter_k", k)?;
        }
        if self.max_iterations == 0 {
            return Err(CoreError::invalid_case("max_iterations", "must be > 0"));
        }
        positive("residual_tolerance", self.residual_tolerance)?;

        if self.solver == SolverKind::Transient {
            match self.time_step {
                Some(dt) => positive("time_step", dt)?,
                None => {
                    return Err(CoreError::invalid_case(
                        "time_step",
                        "is required for transient cases",
                    ))
                }
            }
            match self.end_time {
                Some(t) => positive("end_time", t)?,
                None => {
                    return Err(CoreError::invalid_case(
                        "end_time",
                        "is required for transient cases",
                    ))
                }
            }
        }

        if let Some(mrf) = &self.mrf {
            if mrf.zone_name.trim().is_empty() {
                return Err(CoreError::invalid_case(
                    "mrf.zone_name",
                    "must not be empty when MRF is configured",
                ));
            }
            if !mrf.omega.is_finite() || !mrf.centre.iter().all(|v| v.is_finite()) {
                return Err(CoreError::invalid_case(
                    "mrf",
                    "omega and centre must be finite",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_encode_validated_choices() {
        let steady = CaseDefinition::default();
        assert_eq!(steady.pressure_inner_tolerance, 0.05);
        assert_eq!(steady.effective_limiter_k(), 5.0);
        assert_eq!(steady.time_scheme, TimeScheme::Bdf2);

        let transient = CaseDefinition::for_solver(SolverKind::Transient);
        assert_eq!(transient.effective_limiter_k(), 1.0);
    }

    #[test]
    fn normalize_makes_limiter_explicit() {
        let mut case = CaseDefinition::for_solver(SolverKind::Transient);
        case.normalize();
        assert_eq!(case.limiter_k, Some(1.0));
    }

    #[test]
    fn validation_rejects_bad_physics() {
        let mut case = CaseDefinition::default();
        assert!(case.validate().is_ok());
        case.density = -1.0;
        assert!(matches!(
            case.validate(),
            Err(CoreError::InvalidCase {
                field: "density",
                ..
            })
        ));
    }

    #[test]
    fn transient_requires_time_step_and_end_time() {
        let case = CaseDefinition::for_solver(SolverKind::Transient);
        assert!(matches!(
            case.validate(),
            Err(CoreError::InvalidCase {
                field: "time_step",
                ..
            })
        ));
    }
}
