//! The views a frame draws the mesh casters of the sun's pages into, open to
//! any drawer of casters in `Phase::ShadowCasters`: the mesh shadow drawer
//! plans and clears them and draws its own casters, those after it in the
//! phase draw theirs over them, and once all have, the pages are copied out of
//! the views.
//!
//! A page is kept once drawn. A drawer that left something out, or whose
//! casters changed, has to have the pages drawn again
//! ([`crate::MeshSetLink::redraw_casters`]).

use std::sync::Arc;

use helio_core::graph::ports::{Contract, Value};

/// The frame's views: orthographic, one a tile of one depth map.
#[derive(Clone)]
pub struct SunPageViews {
    /// The lights' shadow views (`LightMatrix`), a row a view.
    pub matrices: wgpu::Buffer,
    /// `Depth32Float`, cleared: drawn into with `LoadOp::Load`.
    pub depth: wgpu::TextureView,
    /// Each view's tile in `depth`: x, y and side in texels.
    pub tiles: Arc<[[u32; 3]]>,
}

/// Published in the frames that draw pages; otherwise nobody has views to draw.
pub const MESH_SUN_PAGE_VIEWS: Contract<Value<SunPageViews>> =
    Contract::<Value<SunPageViews>>::value("mesh_sun_page_views", "helio.meshes.sun_page_views");
