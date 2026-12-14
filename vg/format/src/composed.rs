//! Composed instances ([`crate::INST_COMPOSED`]): what a virtual-geometry pass reads for an
//! instance whose object row is a composed row (a row of a run's own objects, for a run with a
//! composed part table: [`crate::VgRun::composed_parts`]) and whose
//! asset was cooked from parts with their own level chains (`helio_vg_build::build_part_chains`).
//!
//! - Each cluster of such an asset holds the parts of one bundle at one level
//!   ([`crate::GpuCluster::FLAG_PARTS`]): its part index ([`crate::GpuCluster::part_index`]) is the
//!   first of their rows, among the asset's rows of the composed parts table, and each vertex's
//!   byte names its own part's row as an offset from it ([`ComposedPart`], one part at one level).
//! - The composed object row says where the asset's rows start (word [`ROW_PARTS_WORD`], the row's
//!   `first_index`) and the placement's first thinning rank (word [`ROW_RANK_WORD`], its
//!   `index_count`). A composed row has no mesh range, so neither word is read as one.
//! - The table's header ([`ComposedHeader`]) holds the part rules' settings
//!   (`helio_clade_format::thinning::Tuning`) and this frame's rotation; the owner of the
//!   composed instances writes it once a frame.
//! - Thinning and enlargement are per part, so per vertex: every stage that places a vertex
//!   applies its part's enlargement, or collapses a part thinned out this frame to its centre (its
//!   triangles cover nothing) ([`WGSL`]: `vg_composed_place`, with the rules of
//!   `helio_clade_format::THINNING_WGSL`, their one owner). The cull tests a cluster's bounds
//!   grown by the most any part may be enlarged (`vg_composed_growth_bound`).
//!
//! The part table is the registry buffer [`crate::VgRun::composed_parts`] names, published by the
//! pass that publishes the run's instances; passes bind a stand-in while it is absent (no composed
//! instance can read it then).

use bytemuck::{Pod, Zeroable};

/// [`ComposedHeader::flags`]: survivors rotate every frame.
pub const TEMPORAL: u32 = 1;

/// [`ComposedPart::kind`]: the row's level starts at this bit (WGSL `VG_COMPOSED_KIND_LEVEL_SHIFT`).
pub const KIND_LEVEL_SHIFT: u32 = 8;

/// Word of a composed object row holding the first [`ComposedPart`] row of its asset
/// (`StaticObjectRow::first_index`).
pub const ROW_PARTS_WORD: u32 = 53;
/// Word of a composed object row holding its first thinning rank (`StaticObjectRow::index_count`).
pub const ROW_RANK_WORD: u32 = 52;

/// The table's header. 48 bytes: the table's first row (the parts follow at the same stride).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ComposedHeader {
    /// `MpTuning`: pixel error, solid error scale, min part px, max boost, min twig px, max twig
    /// length px, max twig widen, pad (`helio_clade_format::thinning::Tuning` in that order).
    pub tuning: [f32; 8],
    /// The frame the survivors are rotated by.
    pub frame: u32,
    /// [`TEMPORAL`].
    pub flags: u32,
    /// 0: every piece picks its level by error (the cut); `n` > 0: the cull draws level `n - 1` of every piece
    /// (the coarsest it has, for a piece whose chain ends sooner). An editor's view of one level (`clade.force_level`).
    pub forced_level: u32,
    pub _pad: u32,
}

/// One part at one level, in its asset's space. 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ComposedPart {
    /// The point the part is enlarged about.
    pub centre: [f32; 3],
    /// Bounding radius.
    pub radius: f32,
    /// Unit axis of an elongated part (needle, tube); zero for none.
    pub axis: [f32; 3],
    /// A tube's mean radius; 0 for anything else.
    pub tube_radius: f32,
    /// The part's index among its asset's parts (its rank is `rank_of(rank_base + piece)`).
    pub piece: u32,
    /// `MP_KIND_*` flags of the part rules (bits below [`KIND_LEVEL_SHIFT`]), and the level of
    /// the part this row is (bits [`KIND_LEVEL_SHIFT`].., 0 the finest; the debug views read it).
    pub kind: u32,
    /// The level's own tube widening, already in its geometry.
    pub level_widen: f32,
    /// The plant's kind word (`helio_clade_format::thinning::PlantTuning::word`, from
    /// `Clade::kind_word`: exponents, twig cap, thinning size; 0 the settings alone), the fourth word
    /// of the part rules' `MpPieceKind`.
    pub exponents: u32,
}

/// The composed instances' WGSL (the part rules' twin, then `vg_composed_*`). Needs
/// [`crate::WGSL`] and a `vg_composed_parts: VgComposedTable` binding.
pub fn wgsl() -> String {
    format!("{}\n{}", helio_clade_format::thinning::THINNING_WGSL, WGSL)
}

/// `vg_composed_*` alone (see [`wgsl`]).
pub const WGSL: &str = include_str!("../shaders/vg_composed.wgsl");

/// A table holding only a header, all zero: what a pass binds while no owner publishes one.
pub fn stand_in() -> [u8; std::mem::size_of::<ComposedHeader>() + std::mem::size_of::<ComposedPart>()] {
    [0; std::mem::size_of::<ComposedHeader>() + std::mem::size_of::<ComposedPart>()]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The WGSL validates with both object accessors and a pass's bindings, and its rows have the
    /// Rust sizes.
    #[test]
    fn wgsl_validates_and_matches_the_rows() {
        assert_eq!(std::mem::size_of::<ComposedHeader>(), 48);
        assert_eq!(std::mem::size_of::<ComposedPart>(), 48);
        let src = format!(
            "{}\n{}\n{}\n{}\n{}\n\
             struct Row {{ words: array<u32, 60> }}\n\
             struct Camera {{ view: mat4x4<f32>, proj: mat4x4<f32>, position_near: vec4<f32> }}\n\
             @group(0) @binding(0) var<storage, read> objects: array<Row>;\n\
             @group(0) @binding(1) var<storage, read> vg_composed_objects: array<Row>;\n\
             @group(0) @binding(2) var<storage, read> words: array<u32>;\n\
             @group(0) @binding(3) var<storage, read> composed_words: array<u32>;\n\
             @group(0) @binding(4) var<storage, read> vg_composed_parts: VgComposedTable;\n\
             @group(0) @binding(5) var<storage, read_write> out: array<f32>;\n\
             @compute @workgroup_size(1) fn main() {{\n\
                 let inst = VgInstance(0u, crate_flags(), 1.0, 0u);\n\
                 let row = obj(inst, 0u);\n\
                 let w = obj_words(inst, 1u);\n\
                 let r = VgComposedRef(obj_words_read(w + VG_COMPOSED_ROW_PARTS_WORD), row.words[VG_COMPOSED_ROW_RANK_WORD]);\n\
                 let cam = Camera(mat4x4<f32>(), mat4x4<f32>(), vec4<f32>(0.0));\n\
                 let part = vg_composed_part(r, 0u);\n\
                 out[0] = select(0.0, 1.0, vg_composed_survives(r, part, mat4x4<f32>(), cam.proj * cam.view, 720.0) && obj_exists(inst, 0u));\n\
                 out[1] = vg_composed_matrix(r, 0u, mat4x4<f32>(), cam.proj * cam.view, 720.0)[3].x;\n\
                 out[2] = vg_composed_growth_px(r, 0u) + f32(VG_CLUSTER_FLAG_PARTS);\n\
             }}\n\
             fn crate_flags() -> u32 {{ return VG_INST_COMPOSED; }}\n",
            crate::WGSL,
            wgsl(),
            crate::object_row_wgsl("obj", "Row", "objects", "vg_composed_objects"),
            crate::object_words_wgsl("obj_words", 60, "words", "composed_words"),
            "",
        );
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let size = |name: &str| {
            let (h, _) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).expect(name);
            layouter[h].size as usize
        };
        assert_eq!(size("VgComposedHeader"), 48);
        assert_eq!(size("VgComposedPart"), 48);
        // The WGSL constants are the Rust ones.
        let constant = |name: &str| -> u32 {
            let (_, c) = module.constants.iter().find(|(_, c)| c.name.as_deref() == Some(name)).expect(name);
            match module.global_expressions[c.init] {
                naga::Expression::Literal(naga::Literal::U32(v)) => v,
                ref e => panic!("{name}: {e:?}"),
            }
        };
        assert_eq!(constant("VG_CLUSTER_FLAG_PARTS"), crate::GpuCluster::FLAG_PARTS);
        assert_eq!(constant("VG_CLUSTER_PART_SHIFT"), crate::GpuCluster::PART_SHIFT);
        assert_eq!(constant("VG_COMPOSED_KIND_LEVEL_SHIFT"), KIND_LEVEL_SHIFT);
    }

    /// The two row words are the byte offsets of the fields they reuse.
    #[test]
    fn row_words_name_the_fields_they_reuse() {
        // `StaticObjectRow`: index_count at byte 208, first_index at 212 (helio_mesh_api checks the
        // struct against these words; here only the arithmetic).
        assert_eq!(ROW_RANK_WORD * 4, 208);
        assert_eq!(ROW_PARTS_WORD * 4, 212);
    }
}
