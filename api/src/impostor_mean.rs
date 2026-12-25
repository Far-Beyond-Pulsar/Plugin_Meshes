//! The mean look of each resident impostor atlas, by slot and by view: what a plant too small to be marched is
//! drawn as (a far point of the foliage feature: no atlas read). Per view it is the coarsest mip of that view's
//! frame averaged over its covered texels (the far point of the references shades the view facing the eye the
//! same way); per slot it is the same over every view. Computed when the atlas finishes uploading and published
//! as one buffer: the slot rows first, indexed by the atlas's slot in [`crate::IMPOSTOR_READY`], each naming
//! where its view rows start. A slot whose atlas has no mean yet reads as all zeros (`albedo[3] == 0`).
//!
//! Beside it, [`IMPOSTOR_THUMBS`]: each view's frame boxed down to 16 x 16 texels of coverage, colour, occlusion,
//! normal and depth, in the order of the view rows: an impostor a plant a few pixels wide is drawn from with one
//! read a pixel, no atlas binding and no march.

/// A slot's or a view's mean look (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpostorMeanRow {
    /// Linear mean albedo of the covered texels, and w: the share of texels that are foliage (0 marks a row
    /// with no mean yet).
    pub albedo: [f32; 4],
    /// Mean normal in the plant's own space (unnormalised: its length says how coherent the surface is), and
    /// w: the mean baked occlusion.
    pub normal: [f32; 4],
    /// Mean normal spread, roughness, metallic and transmission (the atlas's surface map).
    pub surface: [f32; 4],
    /// A slot's row: the first view row, the views a side (0: none), then in the low half the mapping (1:
    /// sphere, 0: upper hemisphere) and in the high half the atlas's radius (what the thumbs' depth is in), and
    /// half the width and height of a view's frame (the width low), mesh units, half floats. A view's row: the
    /// light its atlas's surfaces let through, packed (`impostor_light_through` of the snippet), then zeros.
    pub views: [u32; 4],
}

/// Bytes of an [`ImpostorMeanRow`].
pub const IMPOSTOR_MEAN_ROW_BYTES: u64 = 64;

const _: () = assert!(std::mem::size_of::<ImpostorMeanRow>() as u64 == IMPOSTOR_MEAN_ROW_BYTES);

/// The means: `IMPOSTOR_MAX_SLOTS` slot rows, then the view rows they name, published by the host that owns
/// the atlases.
pub const IMPOSTOR_MEAN: helio_core::BufferContract<ImpostorMeanRow> =
    helio_core::BufferContract::new("impostor_mean");

/// Texels a side of a view's thumb: 16 hold a tree up to about 16 pixels wide (a far point at the side of a wide
/// view), at 288 KB an atlas of 12 x 12 views; 8 turn to blocks there.
pub const IMPOSTOR_THUMB_TEXELS: u32 = 16;

/// A texel of a view's thumb (8 bytes): the frame's texels under it, averaged by their coverage.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpostorThumbTexel {
    /// Square root of the linear albedo, and the share of the texel that is foliage.
    pub look: [u8; 4],
    /// The normal on the sphere's octahedron (as the atlas's normal map), the baked occlusion, and the depth
    /// toward the viewer (-1 to 1 atlas radii, as the atlas's depth map).
    pub shape: [u8; 4],
}

/// Bytes of an [`ImpostorThumbTexel`].
pub const IMPOSTOR_THUMB_TEXEL_BYTES: u64 = 8;

const _: () =
    assert!(std::mem::size_of::<ImpostorThumbTexel>() as u64 == IMPOSTOR_THUMB_TEXEL_BYTES);

/// The thumbs: one a view row of [`IMPOSTOR_MEAN`], in the same order (view row `r` has thumb
/// `r - IMPOSTOR_MAX_SLOTS`), `IMPOSTOR_THUMB_TEXELS` squared texels each, rows going up the frame, published
/// with the means.
pub const IMPOSTOR_THUMBS: helio_core::BufferContract<ImpostorThumbTexel> =
    helio_core::BufferContract::new("impostor_thumbs");

/// `ImpostorMean` and `ImpostorThumbTexel` (`//!use mesh_impostor_mean`): the rows, a thumb's texel at a place of
/// the frame, and the per-tree tint.
pub const IMPOSTOR_MEAN_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_impostor_mean", "shaders/impostor_mean.wgsl");

/// The atlas's view mapping (`//!use mesh_impostor_view_mapping`): the octahedral map of a direction to the
/// view grid and the three views around it. The impostor feature puts the same file in front of its march.
pub const IMPOSTOR_VIEW_MAPPING_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use mesh_impostor_view_mapping",
    "shaders/impostor_view_mapping.wgsl"
);
