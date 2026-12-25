//! CPU mirrors of the structs the raster shaders read, and constants of the
//! contract with the cull pass and the shade pass.

use bytemuck::{Pod, Zeroable};

/// Triangle-count capacity of the four Tier 1 draw bins. A cluster with `n`
/// triangles belongs to the first bin whose cap is `>= n`.
pub const HW_BIN_CAPS: [u32; 4] = [32, 64, 96, 128];
/// Hardware draws of a phase: [`HW_BIN_CAPS`] for each surface family, in the cull's
/// order (one-sided, two-sided, cut-out).
pub const HW_DRAWS: usize = 3 * HW_BIN_CAPS.len();

/// Index of the Tier 1 bin a cluster with `tris` triangles belongs to.
pub fn hw_bin_for_tris(tris: u32) -> usize {
    HW_BIN_CAPS
        .iter()
        .position(|&c| tris <= c)
        .unwrap_or(HW_BIN_CAPS.len() - 1)
}

/// Value the vis target is cleared to: "no Tier 1 geometry here".
/// It decodes to visible-cluster index `MAX_VISIBLE_CLUSTERS - 1`, tri 127,
/// which is therefore reserved and never a valid hit.
///
/// DX12 takes a clear value as floats and leaves 0 in the target instead, so a
/// reader decides "nothing here" by the depth (`vg_resolve.wgsl`), not by the id alone.
pub const VIS_EMPTY: u32 = 0xffff_ffff;

/// Stride of one row of the scene join's `static_objects` buffer
/// (`StaticObjectRow`, 60 words). Only `transform` (words 4..20) is read.
pub const OBJECT_STRIDE: u64 = 240;

/// One `draw_indirect` argument block (wgpu `DrawIndirectArgs` layout). 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// Small buffer T5 writes describing the software-bin cluster range.
/// 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SwMeta {
    /// Index of the first software-bin cluster in the visible list.
    pub first: u32,
    /// Number of software-bin clusters.
    pub count: u32,
    pub _pad: [u32; 2],
}

/// Workgroups per dispatch row of the software kernels: workgroup `(x, y)`
/// handles software cluster `y * SW_DISPATCH_ROW + x`.
pub const SW_DISPATCH_ROW: u32 = helio_vg_format::SW_GROUP_WIDTH;

/// `DispatchIndirect` args for `count` software clusters (T5 computes this on
/// the GPU; this is the CPU equivalent used by tests).
pub fn sw_dispatch_args(count: u32) -> [u32; 3] {
    [
        count.min(SW_DISPATCH_ROW),
        count.div_ceil(SW_DISPATCH_ROW).max(1),
        1,
    ]
}

/// Uniform block shared by all raster kernels. 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VgRasterParams {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub flags: u32,
    pub tile_bin_cap: u32,
    /// Camera index in the camera buffer.
    pub view_index: u32,
    /// Word offset of `{first, count}` of the software bin inside the `sw_meta`
    /// buffer: 0 for a standalone [`SwMeta`], or the cull's
    /// `state::RANGES + phase * CULL_RANGES_PER_PHASE + BIN_SW * 2` when binding its `state`.
    pub sw_meta_word: u32,
    /// `ImpostorSwitch::size` in the frame's pixels (the switch the dissolve band is measured from).
    pub switch_pixels: f32,
    /// `ImpostorSwitch::dissolve_band`: 0 = no instance dissolves.
    pub dissolve_band: f32,
    /// The frame's number (`PassContext::frame_num`): the dissolve's dither moves with it, and the
    /// impostors of the view take the pixels the clusters leave only when both read the same one.
    pub frame: u32,
    /// The first element of the visible list holding level fade words (the cull's
    /// `fade_base`; 0: no level cross-fade).
    pub fade_base: u32,
}

impl VgRasterParams {
    pub const FLAG_CULL_BACK: u32 = 1;
    /// The software kernels count per-tile triangles and pixel hits. Off while no
    /// debug view or tool reads them.
    pub const FLAG_COUNT_TILES: u32 = 2;
}

/// Slots of the `stats` buffer (`u32` counters, cleared every frame).
pub mod stat {
    /// Triangles too large for the exact integer path (should have been Tier 1).
    pub const FLOAT_TRIS: usize = 0;
    /// Triangles crossing a clip plane, skipped by the software tiers.
    pub const CLIPPED_TRIS: usize = 1;
    /// Tile-bin entries dropped because a tile's list was full (fallback path).
    pub const BIN_OVERFLOW: usize = 2;
    /// Software triangles whose pixel box is over [`super::SW_MAX_EXTENT_PX`] a side: not drawn
    /// by the software tiers (the cull should have sent their cluster to Tier 1).
    pub const OVERSIZE_TRIS: usize = 3;
    pub const COUNT: usize = 4;
}

/// Pixels per tile edge.
pub const TILE_SIZE: u32 = 16;

/// The widest and tallest pixel box (after the viewport clamp) one software-raster thread walks
/// for one triangle: the bound of the kernels' pixel loops (`VG_SW_MAX_EXTENT` in
/// `vg_raster_common.wgsl`). A larger triangle is counted in [`stat::OVERSIZE_TRIS`] and not
/// drawn by the software tiers.
///
/// The cull sends a cluster to the software tiers only while none of its triangle edges can be
/// longer on screen than [`helio_pass_vg_cull::SW_MAX_EDGE_PX`], which is below this by more than
/// a sheared instance can add, so an ordinary frame cuts nothing.
pub const SW_MAX_EXTENT_PX: u32 = 256;

/// Tiles one axis of such a box touches (`VG_SW_MAX_TILE_SPAN`): the bound of the kernels' tile
/// loops.
pub const SW_MAX_TILE_SPAN: u32 = SW_MAX_EXTENT_PX / TILE_SIZE + 1;

/// The most entries of one tile's list the tiled kernel walks whatever
/// `VgRasterConfig::tile_bin_cap` says (`VG_TILE_BIN_CAP_MAX` in `vg_tile_raster.wgsl`); the
/// raster clamps the configured cap to it.
pub const TILE_BIN_CAP_MAX: u32 = 4096;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sw_dispatch_matches_the_cull_split() {
        assert_eq!(sw_dispatch_args(5), [5, 1, 1]);
        assert_eq!(sw_dispatch_args(32768), [32768, 1, 1]);
        assert_eq!(sw_dispatch_args(70000), [32768, 3, 1]);
        assert_eq!(OBJECT_STRIDE, 240);
        assert_eq!(std::mem::size_of::<VgRasterParams>(), 48);
    }

    /// The pixel-loop cap is above the longest edge the cull routes to the software tiers, however
    /// the instance is sheared (`sqrt(3)`: the most a transform stretches over its longest axis),
    /// and the tile span is the tiles such a box can touch.
    #[test]
    fn the_software_cap_is_above_what_the_cull_routes() {
        let longest = helio_pass_vg_cull::SW_MAX_EDGE_PX * 3.0f32.sqrt();
        assert!(longest + 1.0 <= SW_MAX_EXTENT_PX as f32, "{longest} px");
        // A box of the cap's width starting on a tile's last pixel.
        let span = (TILE_SIZE - 1 + SW_MAX_EXTENT_PX - 1) / TILE_SIZE + 1;
        assert_eq!(span, SW_MAX_TILE_SPAN);
        const _: () = assert!(stat::OVERSIZE_TRIS < stat::COUNT);
    }

    /// The shaders' bounds are the Rust constants (`SHADER_LOOP_AUDIT.md`: a bound the CPU side
    /// and a test share).
    #[test]
    fn the_shaders_bounds_are_the_rust_constants() {
        let common = crate::shaders::RASTER_COMMON;
        assert!(common.contains(&format!(
            "const VG_SW_MAX_EXTENT: i32 = {SW_MAX_EXTENT_PX};"
        )));
        assert!(common.contains(&format!(
            "const VG_SW_MAX_TILE_SPAN: u32 = {SW_MAX_TILE_SPAN}u;"
        )));
        assert!(common.contains(&format!(
            "const VG_STAT_OVERSIZE_TRIS: u32 = {}u;",
            stat::OVERSIZE_TRIS
        )));
        assert!(crate::shaders::TILE_RASTER.contains(&format!(
            "const VG_TILE_BIN_CAP_MAX: u32 = {TILE_BIN_CAP_MAX}u;"
        )));
        // A thread and a part slot a triangle, and no vertex past a thread's two.
        for slots in ["VG_CLUSTER_THREADS", "VG_PLACE_SLOTS"] {
            assert!(crate::shaders::CLUSTER_PLACE.contains(&format!(
                "const {slots}: u32 = {}u;",
                helio_vg_format::CLUSTER_MAX_TRIS
            )));
        }
        const _: () =
            assert!(helio_vg_format::CLUSTER_MAX_VERTS <= 2 * helio_vg_format::CLUSTER_MAX_TRIS);
    }
}
