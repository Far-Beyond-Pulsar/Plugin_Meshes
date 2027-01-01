//! # Baked visibility (`pulsar.meshes`)
//!
//! Which cells of a grid over a scene can see each other (a PVS, potentially
//! visible set), computed once through Nebula and read by the meshes'
//! occlusion culling (`helio_mesh_api::BAKED_PVS`).
//!
//! The bake is a Nebula builder ([`visibility_builder`]), which the plugin's
//! root registers: scene and settings in, the set out. A standalone host runs
//! it on its renderer's device with `helio_mesh_host::bake_visibility`, which
//! installs the result as the renderer's [`BakedVisibility`].

mod bake;
mod feature;

pub use bake::{run_bake_blocking, visibility_builder};
pub use feature::{BakedVisibility, BakedVisibilityFeature, BakedVisibilityPass};
// The settings of the baker.
pub use pulsar_nebula::bakers::visibility::PvsConfig;
