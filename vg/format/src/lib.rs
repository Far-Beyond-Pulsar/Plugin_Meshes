//! Virtual-geometry shared formats (plan: `docs/public/docs/engine-dev/geometry/virtual-geometry.md`).
//!
//! Single source of truth for every struct and bit layout that crosses the
//! offline builder (`helio-vg-build`), the streamer (`helio-vg-stream`) and
//! the GPU passes. `shaders/vg_format.wgsl` mirrors it; tests pin sizes and
//! validate the WGSL. No wgpu dependency: this crate is pure data.

use bytemuck::{Pod, Zeroable};

/// WGSL declarations to prepend to every virtual-geometry shader.
pub const WGSL: &str = include_str!("../shaders/vg_format.wgsl");

pub const CLUSTER_MAX_TRIS: u32 = 128;
pub const CLUSTER_MAX_VERTS: u32 = 128;
pub const CLUSTER_MIN_TRIS: u32 = 32;

/// The least the stored errors of a crowded mesh ([`crowding`]) count unless a project says otherwise:
/// a plant drawn at about three pixels of its worst leaf's error, which nearly all of it is within a
/// pixel of.
pub const DEFAULT_CROWDED_ERROR: f32 = 0.35;
/// Streaming page size in bytes.
pub const PAGE_BYTES: u32 = 128 * 1024;
/// Most clusters one simplification group may have (limited in practice by
/// one group having to fit a 128 KiB page); the group ref stores the count in
/// 16 bits.
pub const GROUP_MAX_CLUSTERS_LARGE: u32 = 32;
/// Hierarchy fan-out (child slots per node).
pub const NODE_FANOUT: usize = 4;

/// Bits of a visibility id holding the triangle index within its cluster.
pub const VIS_TRI_BITS: u32 = 7;
pub const VIS_TRI_MASK: u32 = (1 << VIS_TRI_BITS) - 1;
/// Bits of a visibility id holding the visible-cluster index.
pub const VIS_CLUSTER_BITS: u32 = 25;
/// Hard ceiling on visible clusters per frame implied by the id layout.
pub const MAX_VISIBLE_CLUSTERS: u32 = 1 << VIS_CLUSTER_BITS;

/// Hierarchy child ref: top bit set = leaf (index into the group-ref table).
pub const NODE_LEAF_BIT: u32 = 0x8000_0000;
pub const NODE_INVALID: u32 = 0xffff_ffff;

/// Bits per axis of the asset-global position lattice.
pub const LATTICE_BITS: u32 = 18;
pub const LATTICE_MAX: u32 = (1 << LATTICE_BITS) - 1;
/// Words of fixed header in a cluster position block (anchor x3, bits, attr offset).
pub const POS_BLOCK_HEADER_WORDS: usize = 5;
/// Bytes per vertex of the attribute stream: normal snorm8x4, tangent
/// snorm8x4 (w = bitangent sign), uv0 f16x2, uv1 f16x2.
pub const ATTR_STRIDE: u32 = 16;

/// One decoded [`ATTR_STRIDE`] attribute record: the CPU mirror of `vgd_attr`
/// in `vg_decode_attr.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexAttr {
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub bitangent_sign: f32,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
}

impl VertexAttr {
    /// Decode a record (at least [`ATTR_STRIDE`] bytes, little endian);
    /// `None` when `record` is shorter.
    pub fn decode(record: &[u8]) -> Option<Self> {
        if record.len() < ATTR_STRIDE as usize {
            return None;
        }
        let snorm = |b: u8| (f32::from(b as i8) / 127.0).max(-1.0);
        let half = |o: usize| f16_to_f32(u16::from_le_bytes([record[o], record[o + 1]]));
        Some(Self {
            normal: [snorm(record[0]), snorm(record[1]), snorm(record[2])],
            tangent: [snorm(record[4]), snorm(record[5]), snorm(record[6])],
            bitangent_sign: if (record[7] as i8) >= 0 { 1.0 } else { -1.0 },
            uv0: [half(8), half(10)],
            uv1: [half(12), half(14)],
        })
    }

    /// Encode a record in the [`ATTR_STRIDE`] layout [`Self::decode`] reads.
    /// The normal is renormalised and the tangent made orthogonal to it
    /// (Gram-Schmidt), so an interpolated or optimised record stays a valid
    /// tangent frame; a tangent parallel to the normal is replaced by any
    /// perpendicular.
    pub fn encode(&self) -> [u8; ATTR_STRIDE as usize] {
        let norm = |v: [f32; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            (l > 1e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
        };
        let n = norm(self.normal).unwrap_or([0.0, 0.0, 1.0]);
        let d = self.tangent[0] * n[0] + self.tangent[1] * n[1] + self.tangent[2] * n[2];
        let t = norm([
            self.tangent[0] - d * n[0],
            self.tangent[1] - d * n[1],
            self.tangent[2] - d * n[2],
        ])
        .unwrap_or_else(|| {
            // Cross with the axis least aligned with the normal.
            let a = if n[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            norm([
                a[1] * n[2] - a[2] * n[1],
                a[2] * n[0] - a[0] * n[2],
                a[0] * n[1] - a[1] * n[0],
            ])
            .unwrap_or([1.0, 0.0, 0.0])
        });
        let snorm = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
        let mut out = [0u8; ATTR_STRIDE as usize];
        out[0..3].copy_from_slice(&n.map(snorm));
        out[4..7].copy_from_slice(&t.map(snorm));
        out[7] = if self.bitangent_sign < 0.0 {
            0x81
        } else {
            0x7f
        };
        for (i, x) in [self.uv0[0], self.uv0[1], self.uv1[0], self.uv1[1]]
            .into_iter()
            .enumerate()
        {
            out[8 + 2 * i..10 + 2 * i].copy_from_slice(&f32_to_f16(x).to_le_bytes());
        }
        out
    }
}

/// The [`ATTR_STRIDE`] record of a vertex whose normal and tangent are
/// already packed snorm8x4 words (the mesh vertex layout): normal word as is,
/// tangent xyz with its w replaced by the bitangent sign, uvs as halves.
pub fn attr_record(
    normal: u32,
    tangent: u32,
    bitangent_sign: f32,
    uv0: [f32; 2],
    uv1: [f32; 2],
) -> [u8; ATTR_STRIDE as usize] {
    let sign: u32 = if bitangent_sign < 0.0 { 0x81 } else { 0x7f };
    let mut out = [0u8; ATTR_STRIDE as usize];
    out[0..4].copy_from_slice(&normal.to_le_bytes());
    out[4..8].copy_from_slice(&((tangent & 0x00ff_ffff) | (sign << 24)).to_le_bytes());
    for (i, x) in [uv0[0], uv0[1], uv1[0], uv1[1]].into_iter().enumerate() {
        out[8 + 2 * i..10 + 2 * i].copy_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// Single to IEEE half precision, round to nearest even; overflow saturates
/// to infinity and NaN stays NaN.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let round = |v: u32, shift: u32| -> u32 {
        // Round half to even on the bits shifted out.
        let half = 1u32 << (shift - 1);
        let rest = v & ((1u32 << shift) - 1);
        let q = v >> shift;
        if rest > half || (rest == half && q & 1 == 1) {
            q + 1
        } else {
            q
        }
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal: the carry of rounding up lands in the exponent, which is
        // the correct smallest normal.
        return sign | round(man | 0x0080_0000, (14 - e) as u32) as u16;
    }
    // A mantissa carry correctly bumps the exponent (up to infinity).
    sign | ((((e as u32) << 10) + round(man, 13)) as u16)
}

/// IEEE half to single precision.
pub fn f16_to_f32(h: u16) -> f32 {
    let (h, e, m) = (u32::from(h), (u32::from(h) >> 10) & 31, u32::from(h) & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}
/// A visible-cluster `cluster_slot` is `pool_slot << PAGE_CLUSTER_SHIFT | local_cluster`.
pub const PAGE_CLUSTER_SHIFT: u32 = 11;
pub const PAGE_CLUSTER_MASK: u32 = (1 << PAGE_CLUSTER_SHIFT) - 1;
/// Workgroups per row of the 2D indirect dispatches that process one
/// workgroup per cluster (the software raster): workgroup `(x, y)` is
/// cluster `first + y * SW_GROUP_WIDTH + x`, guarded by `< first + n`.
pub const SW_GROUP_WIDTH: u32 = 32768;
/// Word offset of the per-phase `{first, count}` bin ranges inside the cull's
/// `state` buffer, and the layout of that table: `phase * CULL_RANGES_PER_PHASE
/// + bin * 2` (phase 0 = early draw set, phase 1 = the late delta; bins 0..=3
/// HW one-sided, 4..=7 HW two-sided, 8..=11 HW cut-out, each by triangle class;
/// 12 SW, 13 SW cut-out and two-sided).
pub const CULL_STATE_RANGES: u32 = 56;
pub const CULL_BIN_COUNT: u32 = 14;
pub const CULL_RANGES_PER_PHASE: u32 = CULL_BIN_COUNT * 2;

pub fn cluster_slot(pool_slot: u32, local: u32) -> u32 {
    debug_assert!(local <= PAGE_CLUSTER_MASK);
    (pool_slot << PAGE_CLUSTER_SHIFT) | local
}
pub fn cluster_slot_page(slot: u32) -> u32 {
    slot >> PAGE_CLUSTER_SHIFT
}
pub fn cluster_slot_local(slot: u32) -> u32 {
    slot & PAGE_CLUSTER_MASK
}

/// Per-asset lattice (`p = origin + q * step`), uploaded as
/// `vg_asset_quant[asset_slot]`. Equal to the first 16 bytes of the `.vgeo`
/// meta block at [`VGEO_META_OFFSET`]. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuAssetQuant {
    pub origin: [f32; 3],
    pub step: f32,
}
/// File offset of the builder's meta block (directly after [`VgeoHeader`]).
pub const VGEO_META_OFFSET: usize = 88;

/// One entry of the visible-cluster list written by the cull. 8 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuVisibleCluster {
    /// Row of `vg_instances`.
    pub instance: u32,
    /// [`cluster_slot`] of the cluster in the page pool.
    pub cluster_slot: u32,
}

/// `vg_asset_ready` row for the scene derivation: an asset by its content id
/// (the identity a mesh instance carries on the GPU), its slot in the asset
/// table and whether it is ready. 32 bytes; sorted ascending by `content`
/// read as a `u128` (word 3 most significant, [`Self::sort_key`]); padding
/// rows are [`Self::PADDING`] (every content word `u32::MAX`, never ready).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct VgAssetReadyRow {
    /// The content id's little-endian `u32` words.
    pub content: [u32; 4],
    pub asset_slot: u32,
    pub flags: u32,
    pub _pad: [u32; 2],
}
pub const VG_ASSET_READY_FLAG_READY: u32 = 1;
impl VgAssetReadyRow {
    pub const PADDING: Self = Self {
        content: [u32::MAX; 4],
        asset_slot: 0,
        flags: 0,
        _pad: [0; 2],
    };

    /// The `u32` words of a content id given as `.vgeo` header words
    /// (`[low, high]`).
    pub fn content_words(content: [u64; 2]) -> [u32; 4] {
        [
            content[0] as u32,
            (content[0] >> 32) as u32,
            content[1] as u32,
            (content[1] >> 32) as u32,
        ]
    }

    /// The order rows are sorted in (and searched by, on the GPU).
    pub fn sort_key(&self) -> u128 {
        self.content
            .iter()
            .rev()
            .fold(0u128, |key, &word| (key << 32) | u128::from(word))
    }
}

/// Shared position/index/attribute decode. Needs `vg_page_pool` and
/// `vg_asset_quant` declared before it (see [`decode_bindings_wgsl`]).
pub const DECODE_WGSL: &str = include_str!("../shaders/vg_decode.wgsl");
/// Attribute decode (`VgVertexAttr`, `vgd_attr`); append after [`DECODE_WGSL`] in
/// passes that shade (needs the float16-in-float32 capability).
pub const DECODE_ATTR_WGSL: &str = include_str!("../shaders/vg_decode_attr.wgsl");
/// Volume cells ([`GpuCluster::FLAG_CELLS`]), after [`DECODE_WGSL`].
pub const CELLS_WGSL: &str = include_str!("../shaders/vg_cells.wgsl");

/// Declarations of the two buffers [`DECODE_WGSL`] reads.
pub fn decode_bindings_wgsl(group: u32, pool_binding: u32, quant_binding: u32) -> String {
    format!(
        "@group({group}) @binding({pool_binding}) var<storage, read> vg_page_pool: array<u32>;\n@group({group}) @binding({quant_binding}) var<storage, read> vg_asset_quant: array<vec4<f32>>;\n"
    )
}

/// The object-row accessor of a pass whose objects are typed rows: `fn
/// {name}(inst: VgInstance, section: u32) -> {row}` reads row `object_row +
/// section` of `{objects}` (the scene join's `static_objects`, or a chained
/// run's objects), or of `{published}` (`vg_published_objects`) when an owner
/// published the instance (`vg_inst_published`); `fn {name}_exists(inst, section)
/// -> bool` is the bounds test of the same table. The pass declares both
/// tables with element type `{row}` before this text. One definition of the
/// choice for every pass ([`INST_PUBLISHED`]).
pub fn object_row_wgsl(name: &str, row: &str, objects: &str, published: &str) -> String {
    format!(
        "fn {name}(inst: VgInstance, section: u32) -> {row} {{\n    if vg_inst_published(inst) {{ return {published}[inst.object_row + section]; }}\n    return {objects}[inst.object_row + section];\n}}\nfn {name}_exists(inst: VgInstance, section: u32) -> bool {{\n    if vg_inst_published(inst) {{ return inst.object_row + section < arrayLength(&{published}); }}\n    return inst.object_row + section < arrayLength(&{objects});\n}}\n"
    )
}

/// The object-row accessor of a pass that reads the rows as words
/// (`words_per_row` a row, whole `vec4<u32>`s): `fn {name}(inst: VgInstance,
/// section: u32) -> u32` is the row's first word, tagged with bit 31 when the
/// row is in `{published}` (so a table needs fewer than 2^31 words);
/// `fn {name}_read4(word: u32) -> vec4<u32>` reads the four words around a
/// tagged word (a row's first word plus an offset) from its table, and
/// `fn {name}_read(word: u32) -> u32` that word alone: a reader of several
/// words takes them by fours, one load and one choice of table each. The pass
/// declares both tables as `array<vec4<u32>>`. Same choice as
/// [`object_row_wgsl`].
pub fn object_words_wgsl(name: &str, words_per_row: u32, objects: &str, published: &str) -> String {
    assert!(words_per_row.is_multiple_of(4), "a row is whole vec4s");
    format!(
        "fn {name}(inst: VgInstance, section: u32) -> u32 {{\n    let word = (inst.object_row + section) * {words_per_row}u;\n    return select(word, word | 0x80000000u, vg_inst_published(inst));\n}}\nfn {name}_read4(word: u32) -> vec4<u32> {{\n    if (word & 0x80000000u) != 0u {{ return {published}[(word & 0x7fffffffu) >> 2u]; }}\n    return {objects}[word >> 2u];\n}}\nfn {name}_read(word: u32) -> u32 {{\n    let four = {name}_read4(word);\n    return four[word & 3u];\n}}\n"
    )
}

pub mod composed;
pub mod crown;
pub mod debug_view;
pub mod parts;
pub mod report;
pub mod run;
pub mod skin;
pub use run::{
    VgInstanceSource, VgPublished, VgRun, VgRunGate, VgRunNames, VgRunTree, INSTANCE_COUNT_WORD,
    INSTANCE_COUNT_WORDS, NO_REMAP,
};
pub mod testing;

/// `.vgeo` / page identification.
pub const VGEO_MAGIC: [u8; 4] = *b"VGEO";
pub const PAGE_MAGIC: [u8; 4] = *b"VGPG";
/// Bump on any layout or builder-semantics change; part of the cache key.
/// 2: measured (not estimated) cluster errors, 0.6 group reduction ratio.
/// 3: groups of up to `GROUP_MAX_CLUSTERS_LARGE` clusters at coarse levels.
/// 5: the asset header lost the never-read `LodTable`.
/// 6: each cluster's own box and longest edge ([`GpuClusterBounds`]).
/// 7: a box of what is below each child of a hierarchy node ([`GpuNodeBox`]).
/// 8: pages are stored coded (`helio-vg-codec`), found through the page directory;
///    a group says when all of its clusters are too coarse ([`GpuGroupRef::min_self_error`]).
/// 10: clusters of volume cells ([`GpuCluster::FLAG_CELLS`]). 9 was never merged.
/// 11: a cell says how long and wide what is in it is ([`CellShape`]).
pub const FORMAT_VERSION: u32 = 11;

// ── Cluster ─────────────────────────────────────────────────────────────────

/// One cluster of up to 128 triangles. 64 bytes.
///
/// Cut rule (no neighbour communication): draw iff
/// `project(self_error, sphere) <= tau && project(parent_error, parent_sphere) > tau`.
/// Builder invariants: `parent_error >= self_error`, `parent_sphere`
/// contains `sphere`; root clusters have `parent_error = f32::INFINITY`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCluster {
    /// Sphere `self_error` is projected at, asset space (xyz, radius). Every
    /// cluster a group produced shares the group's, so all of them switch
    /// together; it is several times larger than the cluster, whose own extent
    /// is its [`GpuClusterBounds`].
    pub sphere: [f32; 4],
    /// Sphere of the group that consumed this cluster (parent error space).
    pub parent_sphere: [f32; 4],
    /// Backface cone: axis xyz as snorm8, `cutoff = cos(half-angle)` of the
    /// cone of triangle normals as snorm8 in w (rounded *down* by the builder,
    /// i.e. widened). A viewer at `cam` may cull the whole cluster iff
    /// `dot(c - cam, axis) >= sqrt(1 - cutoff^2) * |c - cam| + radius`
    /// (see [`cone_culled`]). Cutoff of 1.0 disables the cull.
    pub cone: u32,
    pub self_error: f32,
    pub parent_error: f32,
    /// bits 0..8 triangle count, 8..16 vertex count, 16..32 material slot.
    pub counts_material: u32,
    /// Page-relative byte offset of this cluster's position stream.
    pub vertex_offset: u32,
    /// Page-relative byte offset of its u8 triangle index stream.
    pub index_offset: u32,
    /// Asset-local group-ref index of the group whose simplification
    /// *produced* this cluster, i.e. the hierarchy leaf whose clusters are
    /// this cluster's finer children (`NODE_INVALID` for leaf clusters).
    /// `group_refs[group_id].page_id` is the page that must be resident to
    /// refine this cluster. Add the asset's group-ref base on the GPU.
    pub group_id: u32,
    pub flags: u32,
}

impl GpuCluster {
    pub const FLAG_ROOT: u32 = 1;
    pub const FLAG_LEAF: u32 = 2;
    /// The cluster holds several parts (`helio_vg_build::build_part_chains`):
    /// after its triangle indices (padded to 4 bytes) one byte a vertex names
    /// the vertex's part, as an offset from the cluster's first part row
    /// (`flags >> PART_SHIFT`). Set only in an asset cooked from parts; an
    /// ordinary cluster never has it, and its passes never read the bytes
    /// (WGSL `VG_CLUSTER_FLAG_PARTS`, `vgd_vertex_part`).
    pub const FLAG_PARTS: u32 = 4;
    /// Joints move the cluster's vertices: a block after its attribute records says
    /// which ([`skin`]). Set on every cluster of a skinned asset and on no other.
    pub const FLAG_SKINNED: u32 = 8;
    /// The cluster's vertices are volume cells, one a triangle (whose three corners it is): a
    /// rectangle around the vertex that hides its cover ([`cell_cover`]) of a square of
    /// [`Self::cell_size`], in the shape of what is in it ([`CellShape`]). Never with [`Self::FLAG_PARTS`] or [`Self::FLAG_SKINNED`].
    pub const FLAG_CELLS: u32 = 16;
    /// `flags >> PART_SHIFT`: in an asset cooked from parts with their own
    /// level chains (`helio_vg_build::build_part_chains`), the first part row
    /// of the cluster's parts; a vertex's own row is that plus its part byte
    /// ([`Self::FLAG_PARTS`]). Zero in an asset cooked from one mesh. Read only
    /// for instances with [`INST_COMPOSED`] (WGSL `vg_cluster_part`).
    pub const PART_SHIFT: u32 = 8;
    /// The most parts one cluster may hold (one byte a vertex).
    pub const MAX_CLUSTER_PARTS: u32 = 256;
    /// The most parts one asset may hold.
    pub const MAX_PARTS: u32 = 1 << (32 - Self::PART_SHIFT);

    /// Steps of a doubling of a cell's size, and of its uv density, in the flags.
    const CELL_SIZE_STEPS: f32 = 2048.0;
    const CELL_DENSITY_STEPS: f32 = 4.0;

    /// The flags of a cluster of cells `size` large, over whose surface uv0 goes `uv_density`
    /// a unit: the logarithms, of the size in the upper 16 bits (from 2^-16 on) and of the
    /// density in the 8 below them (from 2^-32 on).
    pub fn cell_flags(size: f32, uv_density: f32) -> u32 {
        let code = |x: f32, least: f32, steps: f32, most: f32| {
            ((x.max(f32::MIN_POSITIVE).log2() - least) * steps)
                .round()
                .clamp(0.0, most) as u32
        };
        Self::FLAG_CELLS
            | code(uv_density, -32.0, Self::CELL_DENSITY_STEPS, 255.0) << 8
            | code(size, -16.0, Self::CELL_SIZE_STEPS, 65535.0) << 16
    }
    /// The size of its cells; 0 of a cluster of triangles.
    pub fn cell_size(&self) -> f32 {
        if self.flags & Self::FLAG_CELLS == 0 {
            return 0.0;
        }
        ((self.flags >> 16) as f32 / Self::CELL_SIZE_STEPS - 16.0).exp2()
    }
    /// How far uv0 goes over a unit of the surface its cells stand for.
    pub fn cell_uv_density(&self) -> f32 {
        (((self.flags >> 8) & 0xff) as f32 / Self::CELL_DENSITY_STEPS - 32.0).exp2()
    }

    pub fn part_index(&self) -> u32 {
        self.flags >> Self::PART_SHIFT
    }

    pub fn pack_counts(tris: u32, verts: u32, material: u32) -> u32 {
        debug_assert!(tris <= CLUSTER_MAX_TRIS && verts <= CLUSTER_MAX_VERTS && material <= 0xffff);
        (tris & 0xff) | ((verts & 0xff) << 8) | ((material & 0xffff) << 16)
    }
    pub fn tri_count(&self) -> u32 {
        self.counts_material & 0xff
    }
    pub fn vert_count(&self) -> u32 {
        (self.counts_material >> 8) & 0xff
    }
    pub fn material_slot(&self) -> u32 {
        self.counts_material >> 16
    }
}

/// What one cluster occupies, for culling it and choosing its rasterizer.
/// 28 bytes, in the page's bounds stream ([`PageHeader::bounds_offset`]), apart
/// from the cluster records: the cut reads a record of every cluster it
/// considers, and only the few it keeps need these.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuClusterBounds {
    /// Centre of the axis-aligned box of the cluster's vertices, asset space.
    pub center: [f32; 3],
    /// The longest triangle edge of the cluster, asset units.
    pub max_edge: f32,
    /// Half the box's size on each axis.
    pub half: [f32; 3],
}

impl GpuClusterBounds {
    /// The bounds of a cluster from its vertices as they decode (on the
    /// lattice, not as the source had them), rounded outwards.
    pub fn of(positions: &[[f32; 3]], tris: impl IntoIterator<Item = [u8; 3]>) -> Self {
        let up = |v: f64| (v as f32).next_up();
        let mut b = Self::default();
        for a in 0..3 {
            let lo = positions.iter().map(|p| p[a]).fold(f32::INFINITY, f32::min);
            let hi = positions
                .iter()
                .map(|p| p[a])
                .fold(f32::NEG_INFINITY, f32::max);
            if lo > hi {
                return Self::default();
            }
            let c = ((f64::from(lo) + f64::from(hi)) * 0.5) as f32;
            b.center[a] = c;
            b.half[a] = up((f64::from(hi) - f64::from(c)).max(f64::from(c) - f64::from(lo)));
        }
        let mut longest = 0.0f64;
        for t in tris {
            let p = t.map(|i| positions[i as usize].map(f64::from));
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                longest = longest.max((0..3).map(|k| (p[a][k] - p[b][k]).powi(2)).sum::<f64>());
            }
        }
        b.max_edge = up(longest.sqrt());
        b
    }
}

/// How long what is in a volume cell is along the way it is longest, and how wide across it, in
/// cell sizes: a twig is long and thin, leaves all over the cell are neither. The way it is longest
/// is the tangent of the cell's record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellShape {
    pub long: f32,
    pub wide: f32,
}

impl CellShape {
    /// What fills its cell every way.
    pub const FULL: Self = Self {
        long: 1.0,
        wide: 1.0,
    };
    /// Steps of a cell's size in the length, of which there are 15, and in the width, 7: a full
    /// cell is exact.
    const STEPS: [f32; 2] = [10.0, 7.0];

    /// The nearest that can be stored of what is within a cube: turned to the view it stays in the
    /// ball around the cell's cube, by which its cluster is culled.
    fn code(self) -> [u8; 2] {
        let long = (self.long * Self::STEPS[0]).round().clamp(0.0, 15.0);
        let room = (3.0 - (long / Self::STEPS[0]).powi(2)).sqrt().min(1.0);
        let wide = (self.wide * Self::STEPS[1]).round();
        [
            long as u8,
            wide.clamp(0.0, (room * Self::STEPS[1]).floor()) as u8,
        ]
    }
}

/// The attribute record of a volume cell ([`GpuCluster::FLAG_CELLS`]) that looks like `attr`,
/// whose tangent is the way what is in it is longest, is as large as `shape` says and covers
/// `cover` of its square: the share in the byte after the normal, the shape below the sign in the
/// byte after the tangent.
pub fn cell_record(attr: &VertexAttr, cover: f32, shape: CellShape) -> [u8; ATTR_STRIDE as usize] {
    let mut out = attr.encode();
    out[3] = (cover.clamp(0.0, 1.0) * 255.0).round().max(1.0) as u8;
    let [long, wide] = shape.code();
    out[7] = (out[7] & 0x80) | long << 3 | wide;
    out
}

/// The shape of what is in a cell.
pub fn cell_shape(record: &[u8]) -> CellShape {
    let code = record.get(7).copied().unwrap_or(0);
    CellShape {
        long: f32::from(code >> 3 & 15) / CellShape::STEPS[0],
        wide: f32::from(code & 7) / CellShape::STEPS[1],
    }
}

/// The rectangle a cell is drawn as, in the plane of the view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellFootprint {
    /// The way it is longest there.
    pub along: [f32; 2],
    /// Its length and width, in cell sizes.
    pub size: [f32; 2],
    /// The share of its pixels it keeps.
    pub keep: f32,
}

/// How a cell of `shape` that hides `seen` of its square is drawn where its axis looks like `on`,
/// which is as long as the axis is turned across the view: `vg_cell_footprint` of
/// [`CELLS_WGSL`], in Rust.
pub fn cell_footprint(on: [f32; 2], shape: CellShape, seen: f32) -> CellFootprint {
    let length = on[0].hypot(on[1]);
    let across = length.min(1.0);
    let along = if length > 1e-4 {
        on.map(|x| x / length)
    } else {
        [1.0, 0.0]
    };
    let mut long = (shape.long * across).hypot(shape.wide * (1.0 - across * across).sqrt());
    let mut wide = shape.wide;
    if long * wide < seen {
        wide = (seen / long.max(1e-4)).min(1.0);
        long = long.max(seen / wide);
    }
    CellFootprint {
        along,
        size: [long, wide],
        keep: seen / (long * wide).max(1e-6),
    }
}

/// The share of its square a cell covers, on average over the ways it is seen (`vg_cell_seen`).
pub fn cell_cover(record: &[u8]) -> f32 {
    record.get(3).map_or(0.0, |&c| f32::from(c) / 255.0)
}

/// The corners of the leaf a cell stands for, where a surface is needed and no square that turns
/// with the view: one triangle of equal sides, flat along the cell's normal and facing along it, seen
/// from all around as large on average as what the cell covers.
pub fn cell_leaf(
    at: [f32; 3],
    attr: &VertexAttr,
    cover: f32,
    size: f32,
    uv_density: f32,
) -> [([f32; 3], VertexAttr); 3] {
    // The frame as stored: a unit normal, and a tangent across it.
    let attr = VertexAttr::decode(&attr.encode()).expect("a whole record");
    let (n, t) = (attr.normal, attr.tangent);
    let across = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];
    // A flat piece turned every way shows half its area; the area of the triangle is
    // 3 sqrt(3) / 4 times its corners' distance from the middle, squared.
    let root = 3.0f32.sqrt();
    let reach = size * (8.0 * cover / (3.0 * root)).sqrt();
    [(-0.5 * root, -0.5), (0.5 * root, -0.5), (0.0, 1.0)].map(|(x, y)| {
        let (x, y) = (x * reach, y * reach);
        let uv0 = [
            attr.uv0[0] + x * uv_density,
            attr.uv0[1] + y * attr.bitangent_sign * uv_density,
        ];
        (
            std::array::from_fn(|a| at[a] + x * t[a] + y * across[a]),
            VertexAttr { uv0, ..attr },
        )
    })
}

fn snorm8(v: f32) -> u32 {
    ((v.clamp(-1.0, 1.0) * 127.0).round() as i32 as i8 as u8) as u32
}
fn unsnorm8(b: u32) -> f32 {
    ((b & 0xff) as u8 as i8) as f32 / 127.0
}

/// Pack a normalized cone axis and cutoff. The builder must widen the cone
/// to cover the quantization error *before* packing; this only quantizes.
pub fn pack_cone(axis: [f32; 3], cutoff: f32) -> u32 {
    snorm8(axis[0]) | (snorm8(axis[1]) << 8) | (snorm8(axis[2]) << 16) | (snorm8(cutoff) << 24)
}
pub fn unpack_cone(c: u32) -> ([f32; 3], f32) {
    (
        [unsnorm8(c), unsnorm8(c >> 8), unsnorm8(c >> 16)],
        unsnorm8(c >> 24),
    )
}

/// Backface cone test shared by the CPU reference and the shader: `axis` is
/// the unit world-space axis, `cutoff = cos(half-angle)`.
pub fn cone_culled(
    cam: [f32; 3],
    center: [f32; 3],
    radius: f32,
    axis: [f32; 3],
    cutoff: f32,
) -> bool {
    if cutoff >= 0.9999 {
        return false;
    }
    let dv = [center[0] - cam[0], center[1] - cam[1], center[2] - cam[2]];
    let len = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
    let dot = dv[0] * axis[0] + dv[1] * axis[1] + dv[2] * axis[2];
    dot >= (1.0 - cutoff * cutoff).max(0.0).sqrt() * len + radius
}

// ── Hierarchy ───────────────────────────────────────────────────────────────

/// An axis-aligned box in asset space that holds every cluster below a child of
/// a hierarchy node. 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuNodeBox {
    pub center: [f32; 3],
    /// Half the box's size on each axis.
    pub half: [f32; 3],
}

impl GpuNodeBox {
    /// The smallest box holding all of `boxes`, rounded outwards.
    pub fn holding(boxes: impl IntoIterator<Item = Self>) -> Self {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for b in boxes {
            for a in 0..3 {
                lo[a] = lo[a].min(f64::from(b.center[a]) - f64::from(b.half[a]));
                hi[a] = hi[a].max(f64::from(b.center[a]) + f64::from(b.half[a]));
            }
        }
        let mut out = Self::default();
        if lo[0] > hi[0] {
            return out;
        }
        for a in 0..3 {
            let c = ((lo[a] + hi[a]) * 0.5) as f32;
            out.center[a] = c;
            out.half[a] = ((hi[a] - f64::from(c)).max(f64::from(c) - lo[a]) as f32).next_up();
        }
        out
    }
}

impl From<GpuClusterBounds> for GpuNodeBox {
    fn from(b: GpuClusterBounds) -> Self {
        Self {
            center: b.center,
            half: b.half,
        }
    }
}

/// 4-wide hierarchy node over cluster groups. 192 bytes. Always resident.
///
/// A child subtree is entered iff `project(max_parent_error[i]) > tau`
/// (something below it may still need drawing) and its box passes the
/// frustum/occlusion tests. The error is projected at the sphere, which holds
/// the spheres of every group below and is several times larger than what they
/// draw, so it answers nothing else.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuHierarchyNode {
    pub spheres: [[f32; 4]; NODE_FANOUT],
    pub max_parent_error: [f32; NODE_FANOUT],
    /// Node index, or `NODE_LEAF_BIT | group_ref_index`, or `NODE_INVALID`.
    pub children: [u32; NODE_FANOUT],
    pub boxes: [GpuNodeBox; NODE_FANOUT],
}

impl Default for GpuHierarchyNode {
    fn default() -> Self {
        Self {
            spheres: [[0.0; 4]; NODE_FANOUT],
            max_parent_error: [0.0; NODE_FANOUT],
            children: [NODE_INVALID; NODE_FANOUT],
            boxes: [GpuNodeBox::default(); NODE_FANOUT],
        }
    }
}

/// Error at or above which a parent error means "no parent" (root clusters).
pub const ROOT_PARENT_ERROR: f32 = 1.0e30;

/// The hierarchy leaves (asset-local group-ref indices) holding the root
/// clusters of an asset, or `None` for a malformed hierarchy. Root clusters have an infinite
/// `parent_error`, so they are exactly the clusters of the leaves reached
/// through slots whose `max_parent_error` is infinite.
///
/// The GPU copy of the asset header carries these leaves (see
/// [`gpu_header`]), which lets the cull draw the roots of a distant instance
/// without walking the hierarchy (see `helio-pass-vg-cull`).
pub fn root_leaves(nodes: &[GpuHierarchyNode], root_node: u32) -> Option<Vec<u32>> {
    let mut found: Vec<u32> = Vec::new();
    let mut stack = vec![root_node];
    let mut visited = 0usize;
    while let Some(n) = stack.pop() {
        visited += 1;
        if visited > nodes.len() + 1 {
            return None; // cycle
        }
        let node = nodes.get(n as usize)?;
        for s in 0..NODE_FANOUT {
            let child = node.children[s];
            if child == NODE_INVALID || node.max_parent_error[s] < ROOT_PARENT_ERROR {
                continue;
            }
            if child & NODE_LEAF_BIT != 0 {
                let leaf = child & !NODE_LEAF_BIT;
                if !found.contains(&leaf) {
                    found.push(leaf);
                }
            } else {
                stack.push(child);
            }
        }
    }
    (!found.is_empty()).then_some(found)
}

/// How large a mesh is on screen, in pixels across its bounding sphere, where its
/// [`crowding`] is told: a tree in the middle distance.
const CROWDING_SPAN_PX: f32 = 256.0;

/// About how many triangles a mesh is drawn with for every pixel of its bounding
/// sphere's disc, cut at an error of one pixel. A solid surface takes few, because
/// they grow with the error (statues of 100 k to 250 k triangles: 0.2 to 0.7); a
/// plant is thousands of pieces that each keep some (trees: 5 to 16), which are
/// far more than the pixels can show. Read off the hierarchy: the clusters whose
/// parents are still too coarse, less the half as many they were simplified into,
/// each counted as full.
pub fn crowding(
    header: &GpuAssetHeader,
    nodes: &[GpuHierarchyNode],
    groups: &[GpuGroupRef],
) -> f32 {
    let error = 2.0 * header.bounds[3] / CROWDING_SPAN_PX;
    let clusters: u32 = nodes
        .iter()
        .flat_map(|n| n.children.iter().zip(&n.max_parent_error))
        .filter(|(child, parent_error)| {
            **child != NODE_INVALID && **child & NODE_LEAF_BIT != 0 && **parent_error > error
        })
        .filter_map(|(child, _)| groups.get((child & !NODE_LEAF_BIT) as usize))
        .map(GpuGroupRef::cluster_count)
        .sum();
    let disc = std::f32::consts::PI * (CROWDING_SPAN_PX * 0.5).powi(2);
    clusters as f32 * 0.5 * CLUSTER_MAX_TRIS as f32 / disc
}

/// Most root leaves a [`gpu_header`] holds.
pub const MAX_ROOT_LEAVES: usize = 3;

/// GPU view of an asset header, with what no shader reads replaced: up to
/// [`MAX_ROOT_LEAVES`] root leaves (`leaf + 1`) in `cluster_count`,
/// `root_page_count` and `flags`, 0 = unused (more leaves than that store none: no
/// early-out for the asset), and the [`crowding`] as float bits in `triangle_count`
/// (WGSL `vg_asset_crowding`).
pub fn gpu_header(
    mut header: GpuAssetHeader,
    nodes: &[GpuHierarchyNode],
    groups: &[GpuGroupRef],
) -> GpuAssetHeader {
    header.triangle_count = crowding(&header, nodes, groups).to_bits();
    let leaves = root_leaves(nodes, header.root_node)
        .filter(|l| l.len() <= MAX_ROOT_LEAVES)
        .unwrap_or_default();
    let word = |i: usize| leaves.get(i).map_or(0, |l| l + 1);
    header.cluster_count = word(0);
    header.root_page_count = word(1);
    header.flags = word(2);
    header
}

/// Leaf payload: where a group's clusters live, and what tells that all of them
/// are too coarse. 28 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuGroupRef {
    pub page_id: u32,
    /// bits 0..16 first cluster index within the page, 16..32 cluster count.
    pub first_cluster_count: u32,
    /// The least [`GpuCluster::self_error`] of its clusters; 0 when one of them
    /// has nothing finer, or `finer_pages` could not name every page.
    pub min_self_error: f32,
    /// The asset's other pages that hold what its clusters were simplified
    /// from, [`Self::NO_PAGE`] past the last.
    pub finer_pages: [u16; GpuGroupRef::FINER_PAGES],
}

impl GpuGroupRef {
    /// Pages [`Self::finer_pages`] can name. A group's sources lie on 2 to 5 for
    /// nearly all groups; the few with more are tested cluster by cluster.
    pub const FINER_PAGES: usize = 8;
    pub const NO_PAGE: u16 = u16::MAX;

    /// This group, whose clusters are all simplified ones with at least
    /// `min_self_error`, from clusters on `pages` (its own page is left out).
    pub fn simplified_from(
        mut self,
        min_self_error: f32,
        pages: impl IntoIterator<Item = u32>,
    ) -> Self {
        let mut slots = self.finer_pages.iter_mut();
        for page in pages.into_iter().filter(|&page| page != self.page_id) {
            match (slots.next(), u16::try_from(page)) {
                (Some(slot), Ok(page)) if page != Self::NO_PAGE => *slot = page,
                _ => return Self::new(self.page_id, self.first_cluster(), self.cluster_count()),
            }
        }
        self.min_self_error = min_self_error;
        self
    }

    pub fn new(page_id: u32, first: u32, count: u32) -> Self {
        debug_assert!(first <= 0xffff && count <= 0xffff);
        Self {
            page_id,
            first_cluster_count: (first & 0xffff) | (count << 16),
            min_self_error: 0.0,
            finer_pages: [Self::NO_PAGE; Self::FINER_PAGES],
        }
    }
    pub fn first_cluster(&self) -> u32 {
        self.first_cluster_count & 0xffff
    }
    pub fn cluster_count(&self) -> u32 {
        self.first_cluster_count >> 16
    }
}

/// Per-asset summary row. 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuAssetHeader {
    pub root_node: u32,
    pub node_count: u32,
    pub group_count: u32,
    pub page_count: u32,
    pub cluster_count: u32,
    /// Pages that must be resident before the asset is VG-active.
    pub root_page_count: u32,
    pub triangle_count: u32,
    pub flags: u32,
    /// Bounding sphere of the asset (object space): centre xyz, radius.
    pub bounds: [f32; 4],
}

impl GpuAssetHeader {
    /// In [`Self::flags`]: joints move the asset's vertices ([`skin`]), so its places and
    /// bounds are those of the rest pose.
    pub const FLAG_SKINNED: u32 = 2;
}

// ── Instances (produced by the VG scene derivation, read by cull) ──────────

/// Which raster tier an instance is locked to (`Auto` = per-cluster choice).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum TierLock {
    #[default]
    Auto = 0,
    HwRaster = 1,
    SwRaster = 2,
}

impl TierLock {
    pub fn from_bits(v: u32) -> Self {
        match v & INST_TIER_MASK {
            1 => Self::HwRaster,
            2 => Self::SwRaster,
            _ => Self::Auto,
        }
    }
}

/// The instance-context accessor of a pass ([`GpuVgInstanceContext`], WGSL `VgInstanceContext`):
/// `fn {name}(id: u32) -> VgInstanceContext` is instance `id`'s row of `{contexts}`
/// (`array<VgInstanceContext>`, the run's [`VgRun::instance_context`]) when the run's cull wrote
/// it this frame (`vg_context_written`), and otherwise the same row built from `{instances}[id]`
/// and its first object row (`vg_context_of`), so a pass draws the same thing whether or not a
/// cull publishes contexts and keeps no copy of the fallback. `{object}` is the pass's
/// [`object_row_wgsl`] accessor; `{model}`, `{parts}`, `{rank}` and `{pose}` are WGSL expressions over
/// the local `row` it returns: the row's model as a `mat4x4<f32>`, the two words of a composed
/// row ([`composed::ROW_PARTS_WORD`], [`composed::ROW_RANK_WORD`]) and the mesh instance the row
/// is of (its first word: a skinned instance's row of the pose table); read for every instance,
/// used for one of its kind. The pass declares `{instances}`, `{contexts}` and the object accessor
/// before this text, and binds [`instance_context_stand_in`] while no cull publishes contexts.
pub fn instance_context_wgsl(
    name: &str,
    instances: &str,
    contexts: &str,
    object: &str,
    model: &str,
    parts: &str,
    rank: &str,
    pose: &str,
) -> String {
    format!(
        "fn {name}(id: u32) -> VgInstanceContext {{\n    if id < arrayLength(&{contexts}) {{\n        let c = {contexts}[id];\n        if vg_context_written(c) {{ return c; }}\n    }}\n    let inst = {instances}[id];\n    let row = {object}(inst, 0u);\n    return vg_context_of(inst, {model}, {parts}, {rank}, {pose});\n}}\n"
    )
}

/// The matrices of a frame without coordinate spaces: its own (slot 0, identity) alone.
pub const COORDINATE_SPACES_STAND_IN: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// One [`GpuVgInstanceContext`], all zero (not written): what a pass binds as its contexts while
/// the run's cull publishes none.
pub fn instance_context_stand_in() -> [u8; std::mem::size_of::<GpuVgInstanceContext>()] {
    [0; std::mem::size_of::<GpuVgInstanceContext>()]
}

pub const INST_ENABLED: u32 = 1;
pub const INST_SHADOW_CASTER: u32 = 2;
pub const INST_FORCE_ROOT_ONLY: u32 = 4;
/// Set on VG-active instances: the authored-LOD selection must skip them.
pub const INST_LOD_SUPPRESS: u32 = 8;
pub const INST_CONE_CULL: u32 = 16;
/// A baked impostor of the mesh is ready (`VG_INST_IMPOSTOR`).
pub const INST_IMPOSTOR: u32 = 32;
/// A composed instance (`VG_INST_COMPOSED`), always a published one
/// ([`INST_PUBLISHED`]): its clusters carry their part index
/// ([`GpuCluster::PART_SHIFT`]) for the composed part rows.
pub const INST_COMPOSED: u32 = 64;
/// The instance's matrix is leaned in the wind and changes every frame (`VG_INST_SWAYS`): a cull that
/// names instances by where they stand (a run of explicit instances) names this one by what the lean
/// leaves alone, so its visibility and level history hold while it sways.
pub const INST_SWAYS: u32 = 1 << 10;
/// The instance's faces are culled the other way round, as a mirror's are (`VG_INST_REVERSED_FACES`).
pub const INST_REVERSED_FACES: u32 = 1 << 11;
/// Joints move the instance's vertices (`VG_INST_SKINNED`): its asset is a skinned one
/// ([`GpuAssetHeader::FLAG_SKINNED`]) and its pose is the row of the pose table
/// ([`skin::PoseRow`]) its mesh instance has.
pub const INST_SKINNED: u32 = 1 << 12;
/// Which of a cull's views the instance is for (`vg_inst_view`), under [`INST_VIEWS`]: 0 but in the
/// seeds of a cull of several, such as the faces of a shadow atlas.
pub const INST_VIEW_SHIFT: u32 = 13;
/// Views one cull holds at the most.
pub const INST_VIEWS: u32 = 8;
/// An instance an owner published ([`VgPublished`], `VG_INST_PUBLISHED`):
/// `object_row` indexes the owner's objects table (`vg_published_objects`, the
/// `StaticObjectRow` layout) instead of the scene join's `static_objects`.
/// Every read of an instance's object row goes through the accessors of
/// [`object_row_wgsl`] and [`object_words_wgsl`]; with the flag clear they read
/// exactly what a direct `objects[object_row]` read does.
pub const INST_PUBLISHED: u32 = 128;
pub const INST_TIER_SHIFT: u32 = 8;
/// The instance's material sections (`static_objects` rows from `object_row`,
/// one per section), in `flags >> INST_SECTION_SHIFT & INST_SECTION_MASK`:
/// what a copy of the instance copies.
pub const INST_SECTION_SHIFT: u32 = 16;
pub const INST_SECTION_MASK: u32 = 0x7fff;
pub const INST_TIER_MASK: u32 = 3;

/// One row per VG-active instance. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVgInstance {
    pub asset_slot: u32,
    pub flags: u32,
    pub lod_error_scale: f32,
    /// Row in the scene join's `static_objects` buffer.
    pub object_row: u32,
}

impl GpuVgInstance {
    pub fn tier_lock(&self) -> TierLock {
        TierLock::from_bits(self.flags >> INST_TIER_SHIFT)
    }
    pub fn with_tier_lock(mut self, tier: TierLock) -> Self {
        self.flags = (self.flags & !(INST_TIER_MASK << INST_TIER_SHIFT))
            | ((tier as u32) << INST_TIER_SHIFT);
        self
    }
}

/// What every job and stage below an instance needs of it, resolved once: one row an instance
/// the run's cull walks, in the registry buffer [`VgRun::instance_context`] (indexed like the
/// run's instances), read by the cull's own later jobs and by the raster in place of the
/// instance's object row. 80 bytes; WGSL `VgInstanceContext`, read through
/// [`instance_context_wgsl`]. A row never written is all zero ([`Self::written`] false).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVgInstanceContext {
    /// Rows of the instance's 3x4 affine model matrix, in the frame (a rigid frame's member is
    /// placed by its frame).
    pub model: [[f32; 4]; 3],
    /// The largest scale of the model's axes.
    pub scale: f32,
    /// The instance's `lod_error_scale`, floored above zero.
    pub err_scale: f32,
    /// The pixel error the instance's cut is taken under, as its cull resolved it; 0 in a row no
    /// cull wrote.
    pub tau: f32,
    /// The instance's `INST_*` flags as its cull resolved them; a written row has [`INST_ENABLED`].
    pub flags: u32,
    pub asset_slot: u32,
    /// The instance's first object row ([`GpuVgInstance::object_row`]).
    pub object_row: u32,
    /// A composed instance's first part row and thinning rank offset (the words
    /// [`composed::ROW_PARTS_WORD`] and [`composed::ROW_RANK_WORD`] of its object row). A skinned
    /// instance's row of the pose table in the first ([`skin::PoseRow`]). 0 for any other.
    pub parts_base: u32,
    pub rank_base: u32,
}

impl GpuVgInstanceContext {
    /// Whether a cull wrote the row (WGSL `vg_context_written`).
    pub const fn written(&self) -> bool {
        self.flags & INST_ENABLED != 0
    }
}

/// Global pipeline mode (`VirtualGeometrySettings`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VgMode {
    #[default]
    Auto,
    ForceHwRaster,
    Off,
}

/// Which visibility tests a run's cull makes of its composed (Clade) instances and their pieces (the
/// project's `clade.cull` setting); every other instance of the run is always tested in full. Every
/// scope draws the same picture: a narrower one rejects less and so draws what is hidden or off
/// screen, which changes no pixel. Where the buffers would change the picture
/// under a narrower scope the cull uses [`Self::Full`] and says so
/// (`helio_pass_vg_cull::VgCullCore::fell_back`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VgCullScope {
    /// Frustum and depth-pyramid tests of instances, hierarchy nodes and clusters.
    #[default]
    Full,
    /// Frustum tests only: a composed piece is not tested against depth.
    Frustum,
    /// A composed piece is tested as its whole plant (frustum and depth) and its hierarchy nodes and
    /// clusters are not tested.
    Plant,
}

// ── Visibility buffer ──────────────────────────────────────────────────────

/// Raster-time id word: `visible_cluster_index << 7 | triangle`.
pub fn vis_pack(visible_cluster: u32, tri: u32) -> u32 {
    debug_assert!(visible_cluster < MAX_VISIBLE_CLUSTERS && tri <= VIS_TRI_MASK);
    (visible_cluster << VIS_TRI_BITS) | (tri & VIS_TRI_MASK)
}
pub fn vis_cluster(id: u32) -> u32 {
    id >> VIS_TRI_BITS
}
pub fn vis_tri(id: u32) -> u32 {
    id & VIS_TRI_MASK
}

/// 64-bit raster key raced on by software tiers: depth bits (reversed-Z, so
/// a larger float is nearer and `atomicMax` wins) in the high word, id in
/// the low word.
pub fn raster_key(depth: f32, id: u32) -> u64 {
    ((depth.to_bits() as u64) << 32) | id as u64
}
pub fn raster_key_depth(key: u64) -> f32 {
    f32::from_bits((key >> 32) as u32)
}
pub fn raster_key_id(key: u64) -> u32 {
    key as u32
}

// ── Files ──────────────────────────────────────────────────────────────────

/// `.vgeo` header. 88 bytes. Section byte offsets are from the start of the
/// file; the section contents are owned by `helio-vg-build` (T2) but must
/// stay expressible through this header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VgeoHeader {
    pub magic: [u8; 4],
    pub version: u32,
    /// Content id of the source mesh geometry (xxh3-128), low then high.
    pub content_id: [u64; 2],
    pub asset: GpuAssetHeader,
    pub hierarchy_offset: u32,
    pub group_refs_offset: u32,
    pub page_dir_offset: u32,
    pub pages_offset: u32,
}

/// Where a page is stored. 16 bytes a page, at `VgeoHeader::page_dir_offset`.
/// A page is stored coded (`helio-vg-codec`), so its size on disk is its own.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PageDirEntry {
    /// Absolute file offset of the stored page.
    pub file_offset: u32,
    pub stored_bytes: u32,
    pub cluster_count: u32,
    /// DAG levels of the clusters in the page: `min | max << 16`.
    pub levels: u32,
}

impl PageDirEntry {
    pub fn pack_levels(min: u32, max: u32) -> u32 {
        min | max << 16
    }
    pub fn min_level(&self) -> u32 {
        self.levels & 0xffff
    }
    pub fn max_level(&self) -> u32 {
        self.levels >> 16
    }
}

/// Header at the start of every 128 KiB page. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PageHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub page_id: u32,
    pub cluster_count: u32,
    pub clusters_offset: u32,
    pub position_stream_offset: u32,
    pub attribute_stream_offset: u32,
    pub index_stream_offset: u32,
}

impl PageHeader {
    /// Page-relative byte offset of cluster record `i` ([`GpuCluster`]).
    pub fn cluster_offset(&self, i: u32) -> usize {
        self.clusters_offset as usize + i as usize * std::mem::size_of::<GpuCluster>()
    }
    /// Page-relative byte offset of the bounds of cluster `i`
    /// ([`GpuClusterBounds`]): a stream of its own right after the records.
    pub fn bounds_offset(&self, i: u32) -> usize {
        self.cluster_offset(self.cluster_count)
            + i as usize * std::mem::size_of::<GpuClusterBounds>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// The leaf of a cell faces along the normal, carries the uv on at the cluster's density, and
    /// seen from all around shows on average what the cell covers. Normal and tangent are stored to
    /// 1/254 a component, so each is up to 0.7 % too long or short, and an area up to 1.4 %.
    #[test]
    fn a_cells_leaf_shows_what_the_cell_covers() {
        let (size, density, at) = (0.5, 3.0, [1.0, 2.0, 3.0]);
        let diagonal = 3.0f32.sqrt().recip();
        for normal in [[0.0, 0.0, 1.0], [diagonal; 3], [0.0, -0.6, 0.8]] {
            for cover in [0.1f32, 0.4, 1.0] {
                let attr = VertexAttr {
                    normal,
                    tangent: [1.0, 0.0, 0.0],
                    bitangent_sign: -1.0,
                    uv0: [0.5, 0.25],
                    uv1: [0.0; 2],
                };
                let corners = cell_leaf(at, &attr, cover, size, density);
                let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let length = |v: [f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                let p = corners.map(|c| c.0);
                let (a, b) = (sub(p[1], p[0]), sub(p[2], p[0]));
                let area = [
                    0.5 * (a[1] * b[2] - a[2] * b[1]),
                    0.5 * (a[2] * b[0] - a[0] * b[2]),
                    0.5 * (a[0] * b[1] - a[1] * b[0]),
                ];
                let whole = length(area);
                let along: f32 = (0..3).map(|k| area[k] * normal[k]).sum();
                assert!(along > 0.999 * whole, "{normal:?}: {area:?}");
                let shown = 0.5 * whole / (size * size);
                assert!((shown / cover - 1.0).abs() < 0.014, "{shown} for {cover}");
                let middle: [f32; 3] = std::array::from_fn(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
                assert!(length(sub(middle, at)) < 1e-5);
                let u = corners[1].1.uv0[0] - corners[0].1.uv0[0];
                assert!((u / (length(a) * density) - 1.0).abs() < 0.008);
                assert!(corners[2].1.uv0[1] < corners[0].1.uv0[1], "a mirrored uv");
            }
        }
    }

    /// A cell keeps its shape beside its cover and its uv's side, to half a step, and says nothing
    /// a decoder of attributes would trip over. None is drawn out of the ball around its cube, and
    /// every one hides what it is asked to.
    #[test]
    fn a_cells_shape_is_kept_and_hides_what_it_covers() {
        let ball = 3.0f32.sqrt();
        for side in [1.0, -1.0] {
            for (long, wide) in (0..=17).flat_map(|l| (0..=10).map(move |w| (l, w))) {
                let shape = CellShape {
                    long: 0.1 * long as f32,
                    wide: 0.1 * wide as f32,
                };
                let attr = VertexAttr {
                    normal: [0.0, 0.0, 1.0],
                    tangent: [0.6, 0.8, 0.0],
                    bitangent_sign: side,
                    uv0: [0.5, 0.25],
                    uv1: [0.0; 2],
                };
                let record = cell_record(&attr, 0.4, shape);
                let kept = cell_shape(&record);
                if shape.long <= 1.5 && shape.long.hypot(shape.wide) < ball {
                    assert!((kept.long - shape.long).abs() < 0.051, "{shape:?} {kept:?}");
                    assert!(kept.wide - shape.wide < 0.072, "{shape:?} {kept:?}");
                    assert!(shape.wide - kept.wide < 0.143, "{shape:?} {kept:?}");
                }
                let read = VertexAttr::decode(&record).unwrap();
                assert_eq!(read.bitangent_sign, side);
                assert!((read.tangent[0] - 0.6).abs() < 0.005);
                assert!((cell_cover(&record) - 0.4).abs() < 0.002);
                for turned in [0.0f32, 0.3, 1.0] {
                    for seen in [0.004f32, 0.1, 0.5, 1.0] {
                        let drawn = cell_footprint([0.0, turned], kept, seen);
                        let [l, w] = drawn.size;
                        assert!(l.hypot(w) <= ball * 1.0001, "{kept:?} {drawn:?}");
                        assert!((drawn.keep * l * w - seen).abs() < 1e-3, "{drawn:?}");
                        assert!(drawn.keep <= 1.0001, "{kept:?} {drawn:?}");
                    }
                }
            }
        }
        let full = cell_shape(&cell_record(
            &VertexAttr::decode(&[0; 16]).unwrap(),
            1.0,
            CellShape::FULL,
        ));
        assert_eq!(full, CellShape::FULL);
    }

    #[test]
    fn root_leaves_follow_infinite_parent_error_slots() {
        let mut root = GpuHierarchyNode::default();
        root.children[0] = 1;
        root.max_parent_error[0] = f32::INFINITY;
        root.children[1] = NODE_LEAF_BIT | 5;
        root.max_parent_error[1] = 3.0; // finite: not a root leaf
        root.children[2] = NODE_LEAF_BIT | 9;
        root.max_parent_error[2] = f32::INFINITY;
        let mut inner = GpuHierarchyNode::default();
        inner.children[0] = NODE_LEAF_BIT | 2;
        inner.max_parent_error[0] = f32::INFINITY;
        let nodes = [root, inner];
        let mut leaves = root_leaves(&nodes, 0).unwrap();
        leaves.sort();
        assert_eq!(leaves, vec![2, 9]);
        let h = gpu_header(
            GpuAssetHeader {
                root_node: 0,
                ..Default::default()
            },
            &nodes,
            &[],
        );
        assert_eq!((h.cluster_count, h.root_page_count, h.flags), (10, 3, 0)); // discovery order
        assert!(root_leaves(&[GpuHierarchyNode::default()], 0).is_none());
    }

    /// Crowding counts the clusters still to refine at an error of one pixel, and is the
    /// same whatever the size of the mesh.
    #[test]
    fn crowding_is_the_triangles_a_pixel_of_the_cut_at_one_pixel() {
        let of = |size: f32, parent_errors: [f32; 2]| {
            let mut node = GpuHierarchyNode::default();
            for (i, e) in parent_errors.into_iter().enumerate() {
                node.children[i] = NODE_LEAF_BIT | i as u32;
                node.max_parent_error[i] = e * size;
            }
            node.children[2] = 7; // an inner node: its leaves are counted, not it
            node.max_parent_error[2] = f32::INFINITY;
            let header = GpuAssetHeader {
                bounds: [0.0, 0.0, 0.0, size],
                ..Default::default()
            };
            crowding(
                &header,
                &[node],
                &[GpuGroupRef::new(0, 0, 32), GpuGroupRef::new(0, 32, 8)],
            )
        };
        let pixel = 2.0 / CROWDING_SPAN_PX;
        let pixels = std::f32::consts::PI * CROWDING_SPAN_PX * CROWDING_SPAN_PX / 4.0;
        let both = of(1.0, [pixel * 1.1, pixel * 4.0]);
        assert!((both - 40.0 * 0.5 * 128.0 / pixels).abs() < 1e-6);
        assert!((of(1.0, [pixel * 0.9, pixel * 4.0]) - both / 5.0).abs() < 1e-6);
        assert!((of(50.0, [pixel * 1.1, pixel * 4.0]) - both).abs() < 1e-6);
    }

    #[test]
    fn vertex_attr_decodes_the_record_layout() {
        // normal (0, 127, -127), tangent x 127 with a negative bitangent sign,
        // uv0 (1.0, -2.0), uv1 (0.5, 0.0) as half floats.
        let mut r = [0u8; 16];
        r[..4].copy_from_slice(&[0, 127, 0x81, 0]);
        r[4..8].copy_from_slice(&[127, 0, 0, 0x81]);
        r[8..12].copy_from_slice(&[0x00, 0x3c, 0x00, 0xc0]);
        r[12..16].copy_from_slice(&[0x00, 0x38, 0x00, 0x00]);
        let a = VertexAttr::decode(&r).unwrap();
        assert_eq!(a.normal, [0.0, 1.0, -1.0]);
        assert_eq!(a.tangent, [1.0, 0.0, 0.0]);
        assert_eq!(a.bitangent_sign, -1.0);
        assert_eq!((a.uv0, a.uv1), ([1.0, -2.0], [0.5, 0.0]));
        assert!(VertexAttr::decode(&r[..15]).is_none());
    }

    #[test]
    fn vertex_attr_encode_round_trips_and_orthonormalises() {
        let a = VertexAttr {
            normal: [0.0, 2.0, 0.0],
            tangent: [1.0, 1.0, 0.0],
            bitangent_sign: -1.0,
            uv0: [0.25, -3.5],
            uv1: [1024.0, 6.0e-5],
        };
        let b = VertexAttr::decode(&a.encode()).unwrap();
        assert_eq!(b.normal, [0.0, 1.0, 0.0]);
        assert_eq!(b.tangent, [1.0, 0.0, 0.0]);
        assert_eq!(b.bitangent_sign, -1.0);
        assert_eq!(b.uv0, [0.25, -3.5]);
        assert_eq!(b.uv1[0], 1024.0);
        assert!((b.uv1[1] - 6.0e-5).abs() < 1e-7);
        // Every finite half survives a round trip through f32.
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if f.is_finite() {
                assert_eq!(f16_to_f32(f32_to_f16(f)).to_bits(), f.to_bits(), "{h:#x}");
            }
        }
        assert_eq!(f32_to_f16(1.0e9), 0x7c00);
        assert_eq!(f32_to_f16(1.0 + 1.0 / 4096.0), 0x3c00, "ties round to even");
    }

    #[test]
    fn layouts_are_stable() {
        assert_eq!(size_of::<GpuCluster>(), 64);
        assert_eq!(size_of::<GpuClusterBounds>(), 28);
        assert_eq!(size_of::<GpuHierarchyNode>(), 192);
        assert_eq!(size_of::<GpuGroupRef>(), 28);
        assert_eq!(size_of::<GpuAssetHeader>(), 48);
        assert_eq!(size_of::<GpuVgInstance>(), 16);
        assert_eq!(size_of::<VgeoHeader>(), 88);
        assert_eq!(size_of::<PageHeader>(), 32);
        assert_eq!(size_of::<GpuAssetQuant>(), 16);
        assert_eq!(size_of::<GpuVisibleCluster>(), 8);
        assert_eq!(size_of::<VgAssetReadyRow>(), 32);
    }

    #[test]
    fn decode_wgsl_validates_and_cone_convention() {
        let src = format!(
            "{WGSL}\n{}\n{DECODE_WGSL}
{DECODE_ATTR_WGSL}\n@compute @workgroup_size(1) fn main() {{
                let c = vgd_load_cluster(5u);
                let e = vgd_load_cluster_bounds(5u);
                let b = vgd_pos_block(5u, c, 0u);
                let p = vgd_pos(b, 0u);
                let t = vgd_tri(5u, c, 0u);
                let a = vgd_attr(5u, b, t.x);
                vg_page_pool[0] = u32(p.x + a.uv0.x + e.max_edge);
            }}",
            decode_bindings_wgsl(0, 0, 1).replace(
                "var<storage, read> vg_page_pool",
                "var<storage, read_write> vg_page_pool"
            )
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
        // cos(half-angle) convention: a cluster whose normals all point along
        // +Z within 30 degrees is culled only from behind the cone's horizon.
        let cut = 30f32.to_radians().cos();
        let axis = [0.0, 0.0, 1.0];
        // Camera far behind (looking along +Z toward the cluster): back-facing.
        assert!(cone_culled(
            [0.0, 0.0, -10.0],
            [0.0, 0.0, 0.0],
            1.0,
            axis,
            cut
        ));
        // Camera in front: front-facing, never culled.
        assert!(!cone_culled(
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
            1.0,
            axis,
            cut
        ));
        // Camera to the side inside the 60-degree-from-horizon band: not culled.
        assert!(!cone_culled(
            [10.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            0.0,
            axis,
            cut
        ));
    }

    #[test]
    fn vis_and_key_round_trip() {
        let id = vis_pack(MAX_VISIBLE_CLUSTERS - 1, 127);
        assert_eq!(
            (vis_cluster(id), vis_tri(id)),
            (MAX_VISIBLE_CLUSTERS - 1, 127)
        );
        let key = raster_key(0.25, id);
        assert_eq!((raster_key_depth(key), raster_key_id(key)), (0.25, id));
        // Reversed-Z: nearer (larger) depth wins an unsigned compare.
        assert!(raster_key(0.5, 1) > raster_key(0.25, u32::MAX));
    }

    /// The box holds every vertex, whatever rounding its centre took, and is no
    /// wider than they are; the edge is the longest of any triangle's.
    #[test]
    fn cluster_bounds_hold_the_cluster_and_no_more() {
        let p = [
            [1.0e6, -3.1, 0.3],
            [1.0e6 + 0.0625, 7.7, 0.1],
            [1.0e6, 7.7, 0.2],
        ];
        let b = GpuClusterBounds::of(&p, [[0, 1, 2]]);
        for v in p {
            for a in 0..3 {
                assert!(
                    (f64::from(v[a]) - f64::from(b.center[a])).abs() <= f64::from(b.half[a]),
                    "{v:?} outside {b:?}"
                );
            }
        }
        for (a, size) in [0.0625f32, 10.8, 0.2].into_iter().enumerate() {
            assert!(b.half[a] * 2.0 <= size + 0.13, "axis {a}: {b:?}");
        }
        assert!(b.max_edge >= 10.8 && b.max_edge < 10.81, "{b:?}");
        assert_eq!(GpuClusterBounds::of(&[], []), GpuClusterBounds::default());
        // The stream sits right behind the records.
        let h = PageHeader {
            cluster_count: 3,
            clusters_offset: 32,
            ..Default::default()
        };
        assert_eq!(
            (h.cluster_offset(2), h.bounds_offset(0), h.bounds_offset(2)),
            (160, 224, 280)
        );
    }

    #[test]
    fn cluster_and_cone_packing() {
        let c = GpuCluster {
            counts_material: GpuCluster::pack_counts(128, 97, 513),
            ..Default::default()
        };
        assert_eq!(
            (c.tri_count(), c.vert_count(), c.material_slot()),
            (128, 97, 513)
        );
        let (a, cut) = unpack_cone(pack_cone([0.0, -1.0, 0.5], 0.75));
        assert!(
            a[0] == 0.0 && a[1] == -1.0 && (a[2] - 0.5).abs() < 0.01 && (cut - 0.75).abs() < 0.01
        );
        let g = GpuGroupRef::new(9, 3, 8);
        assert_eq!((g.page_id, g.first_cluster(), g.cluster_count()), (9, 3, 8));
        let i = GpuVgInstance::default().with_tier_lock(TierLock::SwRaster);
        assert_eq!(i.tier_lock(), TierLock::SwRaster);
    }

    /// The WGSL mirror parses, validates, and its structs have the sizes of
    /// the Rust ones.
    #[test]
    fn wgsl_mirror_matches() {
        let src = format!("{WGSL}\n@compute @workgroup_size(1) fn main() {{}}");
        let module = naga::front::wgsl::parse_str(&src).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let size_of_struct = |name: &str| {
            let (handle, _) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing {name}"));
            layouter[handle].size as usize
        };
        assert_eq!(size_of_struct("VgCluster"), size_of::<GpuCluster>());
        assert_eq!(
            size_of_struct("VgHierarchyNode"),
            size_of::<GpuHierarchyNode>()
        );
        assert_eq!(size_of_struct("VgGroupRef"), size_of::<GpuGroupRef>());
        assert_eq!(size_of_struct("VgAssetHeader"), size_of::<GpuAssetHeader>());
        assert_eq!(size_of_struct("VgInstance"), size_of::<GpuVgInstance>());
        assert_eq!(size_of::<GpuVgInstanceContext>(), 80);
        assert_eq!(
            size_of_struct("VgInstanceContext"),
            size_of::<GpuVgInstanceContext>()
        );
        let (_, count_word) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some("VG_INSTANCE_COUNT_WORD"))
            .expect("VG_INSTANCE_COUNT_WORD");
        assert!(
            matches!(module.global_expressions[count_word.init], naga::Expression::Literal(naga::Literal::U32(v)) if v == run::INSTANCE_COUNT_WORD)
        );
    }

    /// The context accessor validates in a pass with typed object rows, reads the fields at the
    /// Rust offsets, and a zeroed row (the stand-in) is not a written one.
    #[test]
    fn the_instance_context_accessor_validates() {
        let src = format!(
            "{WGSL}\n\
             struct Row {{ transform: mat4x4<f32>, words: array<u32, 44> }}\n\
             @group(0) @binding(0) var<storage, read> objects: array<Row>;\n\
             @group(0) @binding(1) var<storage, read> vg_published_objects: array<Row>;\n\
             @group(0) @binding(2) var<storage, read> vg_instances: array<VgInstance>;\n\
             @group(0) @binding(3) var<storage, read> vg_contexts: array<VgInstanceContext>;\n\
             @group(0) @binding(4) var<storage, read> vg_count: array<u32>;\n\
             @group(0) @binding(5) var<storage, read_write> out: array<f32>;\n\
             {}{}\
             @compute @workgroup_size(1) fn main() {{\n\
                 let n = min(vg_count[VG_INSTANCE_COUNT_WORD], arrayLength(&vg_instances));\n\
                 let c = ctx(n - 1u);\n\
                 out[0] = (vg_context_matrix(c) * vec4<f32>(c.scale, c.err_scale, c.tau, 1.0)).x\n\
                     + f32(c.flags + c.asset_slot + c.object_row + c.parts_base + c.rank_base);\n\
             }}\n",
            object_row_wgsl("obj", "Row", "objects", "vg_published_objects"),
            instance_context_wgsl(
                "ctx",
                "vg_instances",
                "vg_contexts",
                "obj",
                "row.transform",
                "row.words[33]",
                "row.words[32]",
                "row.words[0]"
            ),
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let members = module
            .types
            .iter()
            .find_map(|(_, t)| match &t.inner {
                naga::TypeInner::Struct { members, .. }
                    if t.name.as_deref() == Some("VgInstanceContext") =>
                {
                    Some(members.clone())
                }
                _ => None,
            })
            .expect("VgInstanceContext");
        let offset = |name: &str| {
            members
                .iter()
                .find(|m| m.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("{name}"))
                .offset as usize
        };
        assert_eq!(
            offset("model"),
            std::mem::offset_of!(GpuVgInstanceContext, model)
        );
        assert_eq!(
            offset("scale"),
            std::mem::offset_of!(GpuVgInstanceContext, scale)
        );
        assert_eq!(
            offset("err_scale"),
            std::mem::offset_of!(GpuVgInstanceContext, err_scale)
        );
        assert_eq!(
            offset("tau"),
            std::mem::offset_of!(GpuVgInstanceContext, tau)
        );
        assert_eq!(
            offset("flags"),
            std::mem::offset_of!(GpuVgInstanceContext, flags)
        );
        assert_eq!(
            offset("asset_slot"),
            std::mem::offset_of!(GpuVgInstanceContext, asset_slot)
        );
        assert_eq!(
            offset("object_row"),
            std::mem::offset_of!(GpuVgInstanceContext, object_row)
        );
        assert_eq!(
            offset("parts_base"),
            std::mem::offset_of!(GpuVgInstanceContext, parts_base)
        );
        assert_eq!(
            offset("rank_base"),
            std::mem::offset_of!(GpuVgInstanceContext, rank_base)
        );
        let stand_in: GpuVgInstanceContext =
            bytemuck::pod_read_unaligned(&instance_context_stand_in());
        assert!(!stand_in.written());
        assert!(GpuVgInstanceContext {
            flags: INST_ENABLED | INST_COMPOSED,
            ..Default::default()
        }
        .written());
    }

    /// The bits past the tier are each their own: the WGSL's are the Rust's and no other flag, tier or
    /// section uses them.
    #[test]
    fn the_late_bits_are_their_own() {
        assert!(WGSL.contains(&format!("const VG_INST_SWAYS: u32 = {INST_SWAYS}u;")));
        assert!(WGSL.contains(&format!(
            "const VG_INST_REVERSED_FACES: u32 = {INST_REVERSED_FACES}u;"
        )));
        assert!(WGSL.contains(&format!("const VG_INST_SKINNED: u32 = {INST_SKINNED}u;")));
        assert!(WGSL.contains(&format!(
            "const VG_CLUSTER_FLAG_SKINNED: u32 = {}u;",
            GpuCluster::FLAG_SKINNED
        )));
        assert!(WGSL.contains(&format!(
            "const VG_CLUSTER_FLAG_CELLS: u32 = {}u;",
            GpuCluster::FLAG_CELLS
        )));
        assert!(WGSL.contains(&format!(
            "const VG_CELL_SIZE_STEPS: f32 = {:?};",
            GpuCluster::CELL_SIZE_STEPS
        )));
        assert!(WGSL.contains(&format!(
            "const VG_CELL_DENSITY_STEPS: f32 = {:?};",
            GpuCluster::CELL_DENSITY_STEPS
        )));
        assert!(WGSL.contains(&format!(
            "const VG_CELL_SHAPE_STEPS: vec2<f32> = vec2<f32>({:?}, {:?});",
            CellShape::STEPS[0],
            CellShape::STEPS[1]
        )));
        let used = INST_ENABLED
            | INST_SHADOW_CASTER
            | INST_FORCE_ROOT_ONLY
            | INST_LOD_SUPPRESS
            | INST_CONE_CULL
            | INST_IMPOSTOR
            | INST_COMPOSED
            | INST_PUBLISHED
            | (INST_TIER_MASK << INST_TIER_SHIFT)
            | (INST_SECTION_MASK << INST_SECTION_SHIFT);
        let views = (INST_VIEWS - 1) << INST_VIEW_SHIFT;
        assert!(WGSL.contains(&format!(
            "const VG_INST_VIEW_SHIFT: u32 = {INST_VIEW_SHIFT}u;"
        )));
        assert!(WGSL.contains(&format!("const VG_INST_VIEWS: u32 = {INST_VIEWS}u;")));
        let late = [INST_SWAYS, INST_REVERSED_FACES, INST_SKINNED, views];
        for own in late {
            assert_eq!(used & own, 0);
        }
        assert_eq!(late.iter().sum::<u32>(), late.iter().fold(0, |a, b| a | b));
    }
}
