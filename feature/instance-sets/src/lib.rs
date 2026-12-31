//! Mesh instance sets on the GPU ([`helio_mesh_api::instance_sets`]): many
//! placements of one mesh with no object each, as packed records.
//!
//! ```text
//! before the G-buffer   MeshSetCull      cells, then instances, against the view and the last
//!                                        frame's depth; the kept ones' rows
//! G-buffer              the classic drawer   the sets whose clusters are not resident
//!                       VgRun::SETS      the others, through the cluster pipeline; between its
//!                                        halves MeshSetLate: what the last frame's depth hid,
//!                                        against this frame's
//! shadow casters        MeshSetShadows   the casters of each static face drawn anew, and of
//!                                        each view of the sun's pages drawn this frame
//! ```
//!
//! Nothing here runs per instance on the CPU, and nothing at all while the
//! scene has no sets. The buffers follow what is visible: they grow from the
//! counts read back, up to what the device binds, and what does not fit then is
//! counted and reported ([`helio_mesh_api::MeshSetReport`]).

pub mod cull;
mod feature;
pub mod shadow;
mod stages;

pub use feature::InstanceSetsFeature;
