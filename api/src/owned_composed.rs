//! Owned geometry drawn as composed virtual-geometry instances (`helio_vg_format::INST_COMPOSED`,
//! `helio_vg_format::composed`): a mesh whose cooked plant (`.clade`) is resident is drawn as its
//! placements of instanced prototypes, each prototype a VG asset cooked from its pieces' level
//! chains (`helio_vg_build::build_part_chains`), each piece thinned per cluster by the cull.
//!
//! The meshes' host publishes, beside [`crate::OWNED_GEOMETRY`]:
//!
//! * [`OWNED_COMPOSED`]: one [`OwnedComposedRow`] per [`crate::OwnedGeometryRow`], same index:
//!   the owned mesh's placements in [`OWNED_PLACEMENTS`] (a count of zero: the mesh is drawn as one
//!   instance, as before);
//! * [`OWNED_PLACEMENTS`]: [`OwnedPlacement`] rows: the prototype's asset slot and sections (rows
//!   of [`crate::OWNED_GEOMETRY_SECTIONS`]), the placement in the mesh's space, where the
//!   prototype's part rows start and the placement's first thinning rank;
//! * [`OWNED_COMPOSED_PARTS`]: the part table (`helio_vg_format::composed::ComposedHeader`, then
//!   `ComposedPart` rows), its header rewritten each frame.
//!
//! An owner that draws a plant through a virtual-geometry run writes, per placement, one instance
//! with `INST_COMPOSED` and one object row a section (the section template, the plant's model
//! times the placement, `first_index` the parts base, `index_count` the rank base), and publishes
//! the part table under the run's key (`VgRun::composed_parts`).

/// Per owned mesh: its placements. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OwnedComposedRow {
    /// The first of `placement_count` rows in [`OWNED_PLACEMENTS`].
    pub placement_first: u32,
    pub placement_count: u32,
    /// Object rows the placements need in all (the sum of their section counts).
    pub object_rows: u32,
    pub _pad: u32,
}

/// One placement of a prototype. 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OwnedPlacement {
    /// The placement in the mesh's space: the rows of a 3x4 affine matrix.
    pub transform: [[f32; 4]; 3],
    /// The prototype's VG asset slot (`vg_asset_ready`), or [`crate::OWNED_GEOMETRY_NOT_READY`].
    pub asset_slot: u32,
    /// The prototype's sections: rows of [`crate::OWNED_GEOMETRY_SECTIONS`].
    pub section_first: u32,
    pub section_count: u32,
    /// The prototype's first row in [`OWNED_COMPOSED_PARTS`]' parts.
    pub parts_base: u32,
    /// The placement's first thinning rank (its pieces' ranks follow).
    pub rank_base: u32,
    /// This placement's first object row among its mesh's ([`OwnedComposedRow::object_rows`]).
    pub object_offset: u32,
    pub _pad: [u32; 2],
}

pub const OWNED_COMPOSED: helio_core::BufferContract<OwnedComposedRow> =
    helio_core::BufferContract::new("owned_composed");

pub const OWNED_PLACEMENTS: helio_core::BufferContract<OwnedPlacement> =
    helio_core::BufferContract::new("owned_placements");

/// The part table of every owned composed mesh (`helio_vg_format::composed`).
pub const OWNED_COMPOSED_PARTS: helio_core::BufferContract<helio_vg_format::composed::ComposedPart> =
    helio_core::BufferContract::new("owned_composed_parts");

/// The rows in WGSL (`//!use mesh_owned_composed`): `OwnedComposed`, `OwnedPlacement`.
pub const OWNED_COMPOSED_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_owned_composed", "shaders/owned_composed.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_their_sizes() {
        assert_eq!(std::mem::size_of::<OwnedComposedRow>(), 16);
        assert_eq!(std::mem::size_of::<OwnedPlacement>(), 80);
    }
}
