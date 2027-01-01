//! What bakes give a frame that the meshes' passes read:
//!
//! - [`LIGHTMAP_UV`]: the G-buffer surface payload a lightmap bake requests
//!   (`helio_frame_api::gbuffer::request_payload`). A G-buffer drawer whose
//!   vertices carry lightmap UVs writes the object's atlas UV there
//!   ([`LIGHTMAP_REGIONS_SNIPPET`]'s `lightmap_atlas_uv`) when the graph
//!   requested it.
//! - [`LIGHTMAP_REGIONS`]: the per-object atlas regions ([`LightmapRegion`],
//!   indexed by `static_objects` row), published by whoever baked the
//!   lightmap.
//! - [`BAKED_PVS`]: the potentially visible set the meshes' culling reads.
//!
//! A bake's input names each object's mesh by [`bake_mesh_id`], which is how
//! its lightmap region finds the object again.
//!
//! The baked irradiance itself reaches lighting through the frame's
//! `indirect_diffuse` contract, never by a lighting model sampling a lightmap.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Contract, Layout, Value};

/// The G-buffer surface payload baked lighting requests: a lightmapped
/// surface's atlas UV.
pub const LIGHTMAP_UV: helio_frame_api::gbuffer::SurfacePayload =
    helio_frame_api::gbuffer::SurfacePayload("lightmap_uv");

/// The per-object lightmap regions: a storage buffer of [`LightmapRegion`]s
/// indexed by the `static_objects` row an object occupies (SceneDB keeps a row
/// at its entity's index). Published while a bake with a lightmap is
/// installed; absent (one zero row), no surface has a lightmap.
pub const LIGHTMAP_REGIONS: Contract<Buffer> = Contract::buffer(
    "lightmap_regions",
    Layout {
        id: "helio.meshes.lightmap_regions",
        stride: std::mem::size_of::<LightmapRegion>() as u64,
    },
);

/// One object's region of the lightmap atlas, as [`LIGHTMAP_REGIONS`] holds
/// it (`LightmapRegion` in WGSL). `scale` zero: no lightmap.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightmapRegion {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    /// Half-texel-inset bounds of the region in atlas UV.
    pub clamp_min: [f32; 2],
    pub clamp_max: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<LightmapRegion>() == 32);

/// Marker opting a shader into [`LIGHTMAP_REGIONS_SNIPPET`].
pub const LIGHTMAP_REGIONS_MARKER: &str = "//!use lightmap_regions";

/// `LightmapRegion` and `lightmap_atlas_uv` in WGSL.
pub const LIGHTMAP_REGIONS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(LIGHTMAP_REGIONS_MARKER, "shaders/lightmap_regions.wgsl");

/// The baked potentially visible set, published while a bake holds one; the
/// meshes' occlusion culling reads it.
pub const BAKED_PVS: Contract<Value<Arc<BakedPvsData>>> =
    Contract::<Value<Arc<BakedPvsData>>>::value("baked_pvs", "helio.meshes.pvs");

/// The baked PVS bitfield grid, as [`BAKED_PVS`] publishes it.
pub struct BakedPvsData {
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub grid_dims: [u32; 3],
    pub cell_size: f32,
    pub cell_count: u32,
    pub words_per_cell: u32,
    /// Packed bitfield: `bits[from * words_per_cell + to/64] >> (to%64) & 1 == 1` means
    /// cell `to` is potentially visible from cell `from`.
    pub bits: Vec<u64>,
}

impl BakedPvsData {
    /// Returns `true` if cell `to_cell` is potentially visible from cell `from_cell`.
    #[inline]
    pub fn is_visible(&self, from_cell: usize, to_cell: usize) -> bool {
        let idx = from_cell * self.words_per_cell as usize + to_cell / 64;
        if idx >= self.bits.len() {
            return true;
        } // conservative default
        (self.bits[idx] >> (to_cell % 64)) & 1 == 1
    }

    /// Returns the grid-cell index at world position `p`, or `None` if out of bounds.
    #[inline]
    pub fn cell_at(&self, p: [f32; 3]) -> Option<usize> {
        let [gx, gy, gz] = self.grid_dims;
        let dx = ((p[0] - self.world_min[0]) / self.cell_size) as i32;
        let dy = ((p[1] - self.world_min[1]) / self.cell_size) as i32;
        let dz = ((p[2] - self.world_min[2]) / self.cell_size) as i32;
        if dx < 0 || dy < 0 || dz < 0 || dx >= gx as i32 || dy >= gy as i32 || dz >= gz as i32 {
            return None;
        }
        Some(dx as usize + dy as usize * gx as usize + dz as usize * gx as usize * gy as usize)
    }
}

/// The id a baked mesh carries: its object's `static_objects` row (the
/// object entity's index) in bytes 0..8 and the tag 1 in bytes 8..16, both
/// little-endian. The nil id (no object) gets no lightmap region.
pub fn bake_mesh_id(object_row: u32) -> uuid::Uuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&u64::from(object_row).to_le_bytes());
    bytes[8..].copy_from_slice(&1u64.to_le_bytes());
    uuid::Uuid::from_bytes(bytes)
}

/// The object row a [`bake_mesh_id`]'s bytes name, if they are one.
pub fn baked_object_row(mesh_id: [u8; 16]) -> Option<u32> {
    let (row, tag) = mesh_id.split_at(8);
    (tag == 1u64.to_le_bytes())
        .then(|| u32::try_from(u64::from_le_bytes(row.try_into().ok()?)).ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_baked_mesh_id_names_its_object_row() {
        assert_eq!(baked_object_row(*bake_mesh_id(7).as_bytes()), Some(7));
        assert_eq!(baked_object_row([0; 16]), None);
    }

    #[test]
    fn the_region_has_its_wgsl_layout() {
        let source = helio_core::shader::resolve_with(
            "//!use lightmap_regions\n@group(0) @binding(0) var<storage, read> regions: array<LightmapRegion>;\n",
            &[LIGHTMAP_REGIONS_SNIPPET],
        );
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("lays out");
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("LightmapRegion"))
            .expect("LightmapRegion");
        assert_eq!(
            layouter[handle].size as usize,
            std::mem::size_of::<LightmapRegion>()
        );
    }
}
