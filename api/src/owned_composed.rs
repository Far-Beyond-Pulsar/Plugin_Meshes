//! Owned geometry drawn as composed virtual-geometry instances (`helio_vg_format::INST_COMPOSED`,
//! `helio_vg_format::composed`): a mesh whose cooked plant (`.clade`) is resident is drawn as its
//! placements of instanced prototypes, each prototype a VG asset cooked from its pieces' level
//! chains (`helio_vg_build::build_part_chains`), each piece thinned per cluster by the cull.
//!
//! The meshes' host publishes, beside [`crate::OWNED_GEOMETRY`]:
//!
//! * [`OWNED_COMPOSED`]: one [`OwnedComposedRow`] per [`crate::OwnedGeometryRow`], same index:
//!   the owned mesh's placements in [`OWNED_PLACEMENTS`] (a count of zero: the mesh is drawn as one
//!   instance, as before), and its proxy (the whole plant as one small asset, for a plant too
//!   small on screen to need its placements; [`OwnedComposedRow::has_proxy`]), each with the fewest
//!   clusters it can be drawn with, which is what an owner budgets its plants by;
//! * [`OWNED_PLACEMENTS`]: [`OwnedPlacement`] rows: the prototype's asset slot and sections (rows
//!   of [`crate::OWNED_GEOMETRY_SECTIONS`]), the placement in the mesh's space, its bounds and
//!   coarsest error there, where the prototype's part rows start and the placement's thinning
//!   rank offset;
//! * [`OWNED_COMPOSED_PARTS`]: the part table (`helio_vg_format::composed::ComposedHeader`, then
//!   `ComposedPart` rows), its header rewritten each frame.
//!
//! An owner that draws a plant through a virtual-geometry run writes, per placement, one instance
//! with `INST_COMPOSED` and `INST_PUBLISHED` and one object row a section (the section template, the plant's model
//! times the placement, `first_index` the parts base, `index_count` the rank offset), and publishes
//! the part table under the run's key (`VgPublished::composed_parts`). A plant drawn as its proxy is one
//! instance with `INST_PUBLISHED` alone (no `INST_COMPOSED`: a proxy's clusters carry no parts) with one object row a
//! proxy section.

/// Per owned mesh: its placements and its proxy. 52 bytes.
///
/// A zeroed row has neither (no placements, [`Self::has_proxy`] false).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OwnedComposedRow {
    /// The first of `placement_count` rows in [`OWNED_PLACEMENTS`].
    pub placement_first: u32,
    pub placement_count: u32,
    /// The fewest clusters the plant's placements put in the cull's bins, every one of them in view:
    /// the sum over the placements of their prototypes' root clusters (what the cut ends in however
    /// far its error threshold is raised). 0: not known, and an owner that budgets its plants by
    /// clusters does not draw the placements.
    pub placement_clusters: u32,
    /// The proxy's VG asset slot (`vg_asset_ready`), or [`crate::OWNED_GEOMETRY_NOT_READY`]. Read
    /// only where [`Self::has_proxy`]: a zeroed row's 0 names no asset.
    pub proxy_asset_slot: u32,
    /// The proxy's sections: `proxy_section_count` rows of [`crate::OWNED_GEOMETRY_SECTIONS`];
    /// a count of 0: the mesh has no proxy.
    pub proxy_section_first: u32,
    pub proxy_section_count: u32,
    /// The error of the proxy's finest level against the full plant, metres in the mesh's space
    /// (what a view may show before the placements must draw instead); 0: not known.
    pub proxy_error: f32,
    /// The plant's width on screen, in pixels, under which it draws as its proxy and at or over
    /// which as its placements (the cook's choice from `proxy_error`); 0: never the proxy.
    pub proxy_pixels: f32,
    /// The fewest clusters the proxy puts in the cull's bins (its root clusters); 0: not known, as
    /// [`Self::placement_clusters`].
    pub proxy_clusters: u32,
    /// The sky the crown hides from the proxy ([`crate::crown_sky_light`]): the occlusion at a point
    /// `p` of the mesh's space is `xyz . p + w`. Zeros: open.
    pub proxy_sky: [f32; 4],
}

impl OwnedComposedRow {
    /// Whether the mesh has a proxy at all (resident or not: `proxy_asset_slot` says which).
    pub const fn has_proxy(&self) -> bool {
        self.proxy_section_count != 0
    }
}

/// One placement of a prototype. 96 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OwnedPlacement {
    /// The placement in the mesh's space: the rows of a 3x4 affine matrix.
    pub transform: [[f32; 4]; 3],
    /// The placement's bounding sphere in the mesh's space (the prototype's bounds placed): centre
    /// and radius. A radius of 0: not known, and nothing may be culled by it.
    pub sphere: [f32; 4],
    /// The prototype's VG asset slot (`vg_asset_ready`), or [`crate::OWNED_GEOMETRY_NOT_READY`].
    pub asset_slot: u32,
    /// The prototype's sections: rows of [`crate::OWNED_GEOMETRY_SECTIONS`].
    pub section_first: u32,
    pub section_count: u32,
    /// The prototype's first row in [`OWNED_COMPOSED_PARTS`]' parts.
    pub parts_base: u32,
    /// What the placement adds to its pieces' thinning ranks
    /// (`helio_clade_format::thinning::placement_offset`).
    pub rank_base: u32,
    /// This placement's first object row among its mesh's (the sections of the placements before it).
    pub object_offset: u32,
    /// The error of the prototype's coarsest level (its root clusters), metres in the mesh's space
    /// (the placement's scale applied): a placement whose `max_error` projects under what draws
    /// anything costs its root clusters only. 0: not known.
    pub max_error: f32,
    /// The sky the crown hides from the placement ([`crate::pack_crown_sky`], over `sphere`). 0:
    /// none, or not known.
    pub sky: u32,
}

pub const OWNED_COMPOSED: helio_core::BufferContract<OwnedComposedRow> =
    helio_core::BufferContract::new("owned_composed");

pub const OWNED_PLACEMENTS: helio_core::BufferContract<OwnedPlacement> =
    helio_core::BufferContract::new("owned_placements");

/// The part table of every owned composed mesh (`helio_vg_format::composed`).
pub const OWNED_COMPOSED_PARTS: helio_core::BufferContract<
    helio_vg_format::composed::ComposedPart,
> = helio_core::BufferContract::new("owned_composed_parts");

/// The rows in WGSL (`//!use mesh_owned_composed`): `OwnedComposed`, `OwnedPlacement`,
/// `owned_placement_matrix`, `owned_composed_has_proxy`.
pub const OWNED_COMPOSED_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_owned_composed", "shaders/owned_composed.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_their_sizes() {
        assert_eq!(std::mem::size_of::<OwnedComposedRow>(), 52);
        assert_eq!(std::mem::size_of::<OwnedPlacement>(), 96);
        assert!(
            !OwnedComposedRow::default().has_proxy(),
            "a zeroed row has no proxy"
        );
    }

    /// The snippet validates in a reader, and its rows are laid out as the Rust ones: the sizes,
    /// and the offset of every field added after the first layout.
    #[test]
    fn the_snippet_declares_the_rows_as_the_rust_does() {
        let reader = "//!use mesh_owned_composed
@group(0) @binding(0) var<storage, read> owned_composed: array<OwnedComposed>;
@group(0) @binding(1) var<storage, read> owned_placements: array<OwnedPlacement>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1)
fn main() {
    let c = owned_composed[0];
    let p = owned_placements[c.placement_first];
    out[0] = owned_placement_matrix(p)[3].x + p.sphere.w + p.max_error + f32(p.sky) + c.proxy_sky[3] + c.proxy_error + c.proxy_pixels
        + f32(c.proxy_asset_slot + c.proxy_section_first + c.placement_clusters + c.proxy_clusters) + select(0.0, 1.0, owned_composed_has_proxy(c));
}
";
        let source = helio_core::shader::resolve_with(reader, &[OWNED_COMPOSED_SNIPPET]);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let layout = |name: &str| -> (usize, Vec<(String, usize)>) {
            module
                .types
                .iter()
                .find_map(|(_, ty)| match &ty.inner {
                    naga::TypeInner::Struct { members, span }
                        if ty.name.as_deref() == Some(name) =>
                    {
                        Some((
                            *span as usize,
                            members
                                .iter()
                                .map(|m| (m.name.clone().unwrap_or_default(), m.offset as usize))
                                .collect(),
                        ))
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("no struct {name}"))
        };
        let offset = |fields: &[(String, usize)], name: &str| {
            fields
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("no field {name}"))
                .1
        };
        let (size, fields) = layout("OwnedComposed");
        assert_eq!(size, std::mem::size_of::<OwnedComposedRow>());
        assert_eq!(
            offset(&fields, "placement_clusters"),
            std::mem::offset_of!(OwnedComposedRow, placement_clusters)
        );
        assert_eq!(
            offset(&fields, "proxy_clusters"),
            std::mem::offset_of!(OwnedComposedRow, proxy_clusters)
        );
        assert_eq!(
            offset(&fields, "proxy_asset_slot"),
            std::mem::offset_of!(OwnedComposedRow, proxy_asset_slot)
        );
        assert_eq!(
            offset(&fields, "proxy_section_first"),
            std::mem::offset_of!(OwnedComposedRow, proxy_section_first)
        );
        assert_eq!(
            offset(&fields, "proxy_section_count"),
            std::mem::offset_of!(OwnedComposedRow, proxy_section_count)
        );
        assert_eq!(
            offset(&fields, "proxy_error"),
            std::mem::offset_of!(OwnedComposedRow, proxy_error)
        );
        assert_eq!(
            offset(&fields, "proxy_pixels"),
            std::mem::offset_of!(OwnedComposedRow, proxy_pixels)
        );
        assert_eq!(
            offset(&fields, "proxy_sky"),
            std::mem::offset_of!(OwnedComposedRow, proxy_sky)
        );
        let (size, fields) = layout("OwnedPlacement");
        assert_eq!(size, std::mem::size_of::<OwnedPlacement>());
        assert_eq!(
            offset(&fields, "sphere"),
            std::mem::offset_of!(OwnedPlacement, sphere)
        );
        assert_eq!(
            offset(&fields, "asset_slot"),
            std::mem::offset_of!(OwnedPlacement, asset_slot)
        );
        assert_eq!(
            offset(&fields, "object_offset"),
            std::mem::offset_of!(OwnedPlacement, object_offset)
        );
        assert_eq!(
            offset(&fields, "max_error"),
            std::mem::offset_of!(OwnedPlacement, max_error)
        );
        assert_eq!(
            offset(&fields, "sky"),
            std::mem::offset_of!(OwnedPlacement, sky)
        );
    }
}
