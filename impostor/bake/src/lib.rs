//! The CPU side of a mesh impostor bake (plan: `docs/public/docs/engine-dev/geometry/mesh-impostors.md`,
//! Phase 2).
//!
//! No GPU here: [`plan`] says which views an atlas holds, [`Bvh`] orders the
//! triangles the views are traced against, and [`Plan::finish`] assembles the
//! atlas from the traced texels. Tracing and materials run on the GPU
//! (`helio-pass-impostor`).
//!
//! [`reference`] reconstructs views from an atlas the way a runtime shader
//! would, and renders the same views straight from the triangles, so that an
//! atlas can be measured against its source.

mod atlas;
mod bvh;
pub mod reference;

pub use atlas::{
    plan, square_side, BakeOptions, Plan, Texel, REFERENCE_OCCLUSION_RANGE, TEXEL_LAYER,
};
pub use bvh::{Bvh, Hit};

use glam::{Vec2, Vec3, Vec4};

/// An indexed triangle mesh in object space, +Y up.
pub struct Mesh<'a> {
    pub positions: &'a [Vec3],
    pub normals: &'a [Vec3],
    pub uvs: &'a [Vec2],
    /// A tangent a vertex, and the bitangent's sign in `w`; zero where the
    /// mesh has none.
    pub tangents: &'a [Vec4],
    /// A linear colour a vertex, its alpha in `w`; empty where the mesh has
    /// none, which is white.
    pub colors: &'a [Vec4],
    pub indices: &'a [u32],
    /// One material slot per triangle.
    pub materials: &'a [u32],
}
