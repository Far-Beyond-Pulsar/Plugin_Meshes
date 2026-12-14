//! Clade, CPU side (`.agents/CLADE_PLAN.md`).
//!
//! Today this crate holds the measure every Clade representation is held to ([`fidelity`]):
//! a plant (prototypes placed many times, or one flat mesh placed once) rendered on the CPU with
//! its albedo, alpha test and a fixed light, compared pixel by pixel against the full plant. The
//! cook's level chains ([`cook`], geometry only) and the instanced source as a plant ([`source`])
//! are here; the rest of the cook lands here at phase M1, with the smart-parts builder it replaces.

pub mod acceptance;
pub mod cook;
pub mod plant_tuning;
pub mod report;
pub mod fidelity;
pub mod layer;
pub mod levels;
pub mod source;
