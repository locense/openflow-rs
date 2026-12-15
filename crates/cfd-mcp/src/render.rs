//! Headless rendering via matplotlib (Phase 3/4).
//!
//! All charts and GIFs come from the same Python environment as Gmsh (no
//! `plotters`). Conventions fixed here: pressure uses 1%-99% percentile
//! clipping by default; vorticity uses a symmetric `RdBu_r` scale with the
//! clipping stated in the caption; optional `xlim`/`ylim` zoom is supported.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{McpError, McpResult};

/// Kinds of renderable output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RenderKind {
    /// Velocity magnitude field.
    Velocity,
    /// Pressure field (1%-99% percentile clipping).
    Pressure,
    /// Streamlines.
    Streamlines,
    /// Residual history.
    Residuals,
    /// Centreline profile.
    Centerline,
    /// Vorticity (symmetric RdBu_r clipping).
    Vorticity,
    /// Wall-force time history (transient).
    ForceHistory,
    /// Animated GIF (transient, Phase 4).
    Animation,
}

/// Colour-scale clipping options for a render.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClipOptions {
    /// Lower percentile in `[0, 100]`.
    pub lower_percentile: f64,
    /// Upper percentile in `[0, 100]`, greater than the lower one.
    pub upper_percentile: f64,
}

impl Default for ClipOptions {
    fn default() -> Self {
        Self {
            lower_percentile: 1.0,
            upper_percentile: 99.0,
        }
    }
}

impl ClipOptions {
    /// Validate percentile ordering/range.
    pub fn validate(&self) -> McpResult<()> {
        let valid = (0.0..=100.0).contains(&self.lower_percentile)
            && (0.0..=100.0).contains(&self.upper_percentile)
            && self.lower_percentile < self.upper_percentile;
        if valid {
            Ok(())
        } else {
            Err(McpError::InvalidConfig(format!(
                "clip percentiles must satisfy 0 <= lower < upper <= 100, got {} / {}",
                self.lower_percentile, self.upper_percentile
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_clip_is_1_to_99_percentile() -> McpResult<()> {
        let clip = ClipOptions::default();
        assert_eq!(clip.lower_percentile, 1.0);
        assert_eq!(clip.upper_percentile, 99.0);
        clip.validate()
    }

    #[test]
    fn inverted_clip_is_rejected() {
        let clip = ClipOptions {
            lower_percentile: 99.0,
            upper_percentile: 1.0,
        };
        assert!(clip.validate().is_err());
    }
}
