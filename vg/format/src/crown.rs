//! Far shading of near plants (`docs/public/docs/engine-dev/geometry/clade.md`, 3.7; Plugin_Meshes #48): the crown-normal
//! blend and the broad light-through of composed instances, so a plant near the hand-over to its
//! impostor shades more like it. Both are settings (`clade.crown_normal_blend`,
//! `clade.broad_transmission`), off by default.
//!
//! They travel in the composed table's [`crate::composed::ComposedHeader::flags`]: bit
//! [`BROAD`], the blend in bits 16..24 and the size they start under in bits 24..32. The shade reads
//! them (`helio-pass-vg-shade`, `shaders/vg_crown.wgsl`); all zero leaves the shading as it was.

/// [`crate::composed::ComposedHeader::flags`]: far parts let light through as a crown does.
pub const BROAD: u32 = 2;
/// The blend's first bit in the flags (8 bits, 1/255).
pub const BLEND_SHIFT: u32 = 16;
/// The start size's first bit in the flags (8 bits, [`START_STEP`] pixels).
pub const START_SHIFT: u32 = 24;
/// Pixels of one step of the start size.
pub const START_STEP: f32 = 16.0;

/// The crown shading a project asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crown {
    /// How far a part's normal turns toward the crown's, fully far (0..1; 0: not at all).
    pub blend: f32,
    /// Far parts let light through as a crown does.
    pub broad_transmission: bool,
    /// The effect starts when the plant is narrower on screen than this many render pixels and is
    /// full at a quarter of it.
    pub start_px: f32,
}

impl Crown {
    /// The header bits: 0 when both effects are off.
    pub fn flags(&self) -> u32 {
        let blend = (self.blend.clamp(0.0, 1.0) * 255.0).round() as u32;
        if blend == 0 && !self.broad_transmission {
            return 0;
        }
        let start = (self.start_px / START_STEP).round().clamp(1.0, 255.0) as u32;
        (u32::from(self.broad_transmission) * BROAD)
            | (blend << BLEND_SHIFT)
            | (start << START_SHIFT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composed::{dither_factor, dither_flags, TEMPORAL};

    const ON: Crown = Crown {
        blend: 0.5,
        broad_transmission: true,
        start_px: 640.0,
    };

    #[test]
    fn off_sets_no_bit() {
        let off = Crown {
            blend: 0.0,
            broad_transmission: false,
            start_px: 640.0,
        };
        assert_eq!(off.flags(), 0);
    }

    #[test]
    fn the_shade_lift_has_bits_of_its_own() {
        use crate::composed::{shade_kept, shade_lift_flags, SHADE_LIFT_MASK, SHADE_LIFT_SHIFT};
        let bits = SHADE_LIFT_MASK << SHADE_LIFT_SHIFT;
        assert_eq!(bits & (TEMPORAL | BROAD | 0xffff_ff00), 0);
        assert_eq!(shade_lift_flags(0.0), 0, "as cooked sets no bit");
        assert_eq!(shade_kept(ON.flags() | dither_flags(4.0) | TEMPORAL), 1.0);
        assert_eq!(shade_kept(shade_lift_flags(1.0) | ON.flags()), 0.0);
        assert!((shade_kept(shade_lift_flags(0.5)) - 0.5).abs() < 0.01);
    }

    #[test]
    fn the_bits_leave_the_temporal_and_dither_bits_alone() {
        let flags = ON.flags();
        assert_eq!(flags & (TEMPORAL | 0xff00), 0);
        assert_eq!(dither_factor(flags | dither_flags(4.0)), 4.0);
        assert_eq!((flags >> BLEND_SHIFT) & 0xff, 128);
        assert_eq!(flags >> START_SHIFT, 40);
        assert_ne!(flags & BROAD, 0);
    }
}
