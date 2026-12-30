//! Clade, CPU side (`docs/public/docs/engine-dev/geometry/clade.md`).
//!
//! The measure every Clade representation is held to is [`fidelity`]: a plant (prototypes placed
//! many times, or one flat mesh placed once) rendered on the CPU with its albedo, alpha test and a
//! fixed light, compared pixel by pixel against the full plant. [`source`] is the instanced source
//! as a plant.
//!
//! The levels, all real geometry:
//! - [`cook`]: each piece's chain, judged from the candidates of [`piece`] (simplified levels of
//!   [`levels`], outlines of [`leaf`], tubes around the curves of [`skeleton`]).
//! - [`coarse`]: the hierarchy above the pieces, gathered from a prototype's [`anatomy`]: its
//!   merged levels, the plant's own levels, their gate against the full plant and its mean look.
//! - [`picture`]: from which pixel size on a level is the same picture, which is its error.

pub mod acceptance;
pub mod anatomy;
pub mod coarse;
pub mod cook;
pub mod fidelity;
pub mod layer;
pub mod leaf;
pub mod levels;
pub mod picture;
pub mod piece;
pub mod plant_tuning;
pub mod raster;
pub mod report;
pub mod skeleton;
pub mod source;
