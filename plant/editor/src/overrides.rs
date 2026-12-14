//! Per-plant overrides (`.agents/CLADE_EDITOR_PLAN.md`, 4.2, D3 and D16): what the user changed
//! about how one plant is decided and drawn, stored in the plant's `.plantedit` beside the edits.
//!
//! Two kinds, as the plan's table has them:
//!
//! - **Live** ([`Overrides`]): the level bias and the cook's own tuning (twig cap, thinning size,
//!   leaf and twig exponents). They change the decision at once, so the Levels and A/B panels show
//!   them; the cook's own choice stays beside each and a reset returns to it.
//! - **Cook and host** ([`MaterialOverride`]): a material's role, alpha cutoff, two-sided flag and
//!   the `.mesh` section it draws with. They are applied by the cook and the composed host, not by
//!   the decision, so this crate stores and validates them and the panel shows them as not
//!   editable yet.
//!
//! Nothing here touches a file: [`crate::edit`] writes the layer.

//! The overrides, their JSON and the material overrides live in `helio_clade_build::layer` (the cook applies them
//! too); what stays here is the panel's stepping rules.

use helio_clade_format::thinning::TWIG_CAPS;

pub use helio_clade_build::layer::{MaterialOverride, Overrides, Role, BIAS_RANGE};

/// One bias step: a quarter octave.
pub fn bias_step() -> f32 {
    2f32.powf(0.25)
}

/// The next value of a grid after `current` (`up`: larger), clamped to the grid's ends; `None` (the cook's own choice)
/// is a step off the grid's low end, so a reset is one step back.
pub fn step_grid(grid: &[f32], current: Option<f32>, up: bool) -> Option<f32> {
    let at = current.and_then(|c| grid.iter().position(|g| *g == c));
    match (at, up) {
        (None, true) => grid.first().copied(),
        (None, false) => None,
        (Some(i), true) => grid.get(i + 1).copied().or(Some(grid[i])),
        (Some(i), false) => Some(grid[i.saturating_sub(1)]),
    }
}

/// The bias one step up or down, held in [`BIAS_RANGE`] and snapped to 1 when it passes it.
pub fn step_bias(bias: f32, up: bool) -> f32 {
    let next = if up { bias * bias_step() } else { bias / bias_step() };
    let next = next.clamp(BIAS_RANGE.0, BIAS_RANGE.1);
    if (next - 1.0).abs() < 1e-3 { 1.0 } else { next }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stepping_walks_the_cooks_grids_and_the_bias_holds_its_range() {
        assert_eq!(step_grid(&TWIG_CAPS, None, true), Some(4.0));
        assert_eq!(step_grid(&TWIG_CAPS, Some(4.0), true), Some(8.0));
        assert_eq!(step_grid(&TWIG_CAPS, Some(16.0), true), Some(16.0));
        assert_eq!(step_grid(&TWIG_CAPS, Some(8.0), false), Some(4.0));
        let mut b = 1.0;
        for _ in 0..40 {
            b = step_bias(b, true);
        }
        assert_eq!(b, BIAS_RANGE.1);
        for _ in 0..80 {
            b = step_bias(b, false);
        }
        assert_eq!(b, BIAS_RANGE.0);
        assert_eq!(step_bias(bias_step(), false), 1.0, "a step back lands exactly on the cook's own");
    }
}
