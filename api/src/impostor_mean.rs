//! The mean look of each resident impostor atlas, by slot and by view: what a plant too small to be marched is
//! drawn as (a far point of the foliage feature: no atlas read). Per view it is the coarsest mip of that view's
//! frame averaged over its covered texels (the far point of the references shades the view facing the eye the
//! same way); per slot it is the same over every view. Computed when the atlas finishes uploading and published
//! as one buffer: the slot rows first, indexed by the atlas's slot in [`crate::IMPOSTOR_READY`], each naming
//! where its view rows start. A slot whose atlas has no mean yet reads as all zeros (`albedo[3] == 0`).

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
    /// A slot's row: the first view row, the views a side (0: none), the mapping (1: sphere, 0: upper
    /// hemisphere), 0. A view row: zero.
    pub views: [u32; 4],
}

/// Bytes of an [`ImpostorMeanRow`].
pub const IMPOSTOR_MEAN_ROW_BYTES: u64 = 64;

const _: () = assert!(std::mem::size_of::<ImpostorMeanRow>() as u64 == IMPOSTOR_MEAN_ROW_BYTES);

/// The means: `IMPOSTOR_MAX_SLOTS` slot rows, then the view rows they name, published by the host that owns
/// the atlases.
pub const IMPOSTOR_MEAN: helio_core::BufferContract<ImpostorMeanRow> =
    helio_core::BufferContract::new("impostor_mean");

/// `ImpostorMean` (`//!use mesh_impostor_mean`): the row, the blend of three views and the per-tree tint.
pub const IMPOSTOR_MEAN_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_impostor_mean", "shaders/impostor_mean.wgsl");

/// The atlas's view mapping (`//!use mesh_impostor_view_mapping`): the octahedral map of a direction to the
/// view grid and the three views around it. The impostor feature puts the same file in front of its march.
pub const IMPOSTOR_VIEW_MAPPING_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_impostor_view_mapping", "shaders/impostor_view_mapping.wgsl");
