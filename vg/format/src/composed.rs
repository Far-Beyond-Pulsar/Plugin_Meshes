//! Composed instances ([`crate::INST_COMPOSED`]): what a virtual-geometry pass reads for an
//! instance whose object row is a composed row (one an owner published, beside a
//! composed part table: [`crate::VgPublished::composed_parts`]) and whose
//! asset was cooked from parts with their own level chains (`helio_vg_build::build_part_chains`).
//!
//! - Each cluster of such an asset holds parts of one bundle at one level
//!   ([`crate::GpuCluster::FLAG_PARTS`]): its part index ([`crate::GpuCluster::part_index`]) is the
//!   first of its rows, among the asset's rows of the composed parts table, and each vertex's
//!   byte names its own part's row as an offset from it ([`ComposedPart`], one part at one level).
//! - A cluster's first row is its own ([`KIND_CLUSTER`], [`ComposedPart::cluster`]) and its parts'
//!   follow. A cluster of one never-thinned part (a merged level) has that part's row alone.
//! - The composed object row says where the asset's rows start (word [`ROW_PARTS_WORD`], the row's
//!   `first_index`) and the placement's rank offset (word [`ROW_RANK_WORD`], its `index_count`;
//!   `helio_clade_format::thinning::placement_offset`). A composed row has no mesh range, so
//!   neither word is read as one.
//! - The table's header ([`ComposedHeader`]) holds the part rules' settings
//!   (`helio_clade_format::thinning::Tuning`) and this frame's rotation; the owner of the
//!   composed instances writes it once a frame.
//! - Thinning and enlargement are per part, so per vertex: every stage that places a vertex
//!   applies its part's enlargement, or collapses a part thinned out this frame to its centre (its
//!   triangles cover nothing) ([`WGSL`]: `vg_composed_place`, with the rules of
//!   `helio_clade_format::THINNING_WGSL`, their one owner). The cull tests a cluster's bounds
//!   grown by the most any part may be enlarged (`vg_composed_growth_px`).
//! - Work follows the parts drawn, not the parts there are: the cook fills clusters in the order
//!   of the parts' ranks, so a cluster's parts are a short span of ranks, and at density `d` about
//!   `d` of a bundle's clusters (and one span more) can hold a survivor. The cull drops the rest
//!   from the cluster's own row (`vg_composed_cluster_survives`, [`cluster_survives`]). The test
//!   takes the largest density any part of the cluster can have, so it is conservative: a cluster
//!   with a survivor is never dropped, and one kept in vain draws collapsed parts.
//!
//! - A dither ([`dither_flags`], off by default) trades whole pieces for pixels: the rasters draw
//!   `factor` times a density's pieces, each keeping the matching share of its pixels
//!   ([`part_keep`], the hand-over's mask: it moves with the frame under a jittered view and
//!   stands still otherwise), so the expected covered area is unchanged.
//!
//! The part table is the registry buffer [`crate::VgPublished::composed_parts`] names, published by the
//! pass that publishes the run's instances; passes bind a stand-in while it is absent (no composed
//! instance can read it then).

use bytemuck::{Pod, Zeroable};
pub use helio_clade_format::thinning::{part_rank, placement_offset, span_survives_at};
use helio_clade_format::thinning::{
    rank_of, span_density, survives_at, thin, thin_density, PieceKind, PlantTuning, Tuning,
};

/// [`ComposedHeader::flags`]: survivors rotate every frame.
pub const TEMPORAL: u32 = 1;

/// [`ComposedHeader::flags`]: the dither factor in sixteenths starts at this bit (8 bits; 0: off).
pub const DITHER_SHIFT: u32 = 8;
/// [`ComposedHeader::flags`]: how much of the baked shade is lifted again starts at this bit (6 bits,
/// 1/63; 0: the shade as cooked). WGSL `VG_COMPOSED_SHADE_LIFT_SHIFT`.
pub const SHADE_LIFT_SHIFT: u32 = 2;
/// The bits of the lift after the shift.
pub const SHADE_LIFT_MASK: u32 = 0x3f;

/// [`ComposedHeader::forced_level`]: the bits that hold the level (WGSL `VG_COMPOSED_FORCED_LEVEL_MASK`).
/// The flags word is full, so a table-wide switch of the rasters sits above them.
pub const FORCED_LEVEL_MASK: u32 = 0xff;
/// [`ComposedHeader::forced_level`]: composed plants' cut-outs are tested against the hashed threshold
/// (WGSL `VG_COMPOSED_HASHED_CUT_OUT`).
pub const HASHED_CUT_OUT: u32 = 0x100;

/// The header bits that lift `lift` (0..1) of the indirect light a plant hides from its own leaves and bark
/// (`helio_mesh_api::pack_crown_sky`).
pub fn shade_lift_flags(lift: f32) -> u32 {
    ((lift.clamp(0.0, 1.0) * SHADE_LIFT_MASK as f32).round() as u32) << SHADE_LIFT_SHIFT
}

/// The share of the baked shade that [`ComposedHeader::flags`] leave: 1 as cooked, 0 none.
pub fn shade_kept(flags: u32) -> f32 {
    1.0 - ((flags >> SHADE_LIFT_SHIFT) & SHADE_LIFT_MASK) as f32 / SHADE_LIFT_MASK as f32
}

/// A keep word ([`part_keep`]) whose part keeps every pixel.
pub const KEEP_ALL: u32 = u32::MAX;
/// The whole of a pixel in a keep word's level (`helio_mesh_api::DISSOLVE_ONE`).
pub const KEEP_ONE: u32 = 32768;

/// The bits of [`ComposedHeader::flags`] for a dither factor: how many times the thinned set's
/// pieces the rasters draw, each keeping the matching share of its pixels. 1 or less: off (0).
pub fn dither_flags(factor: f32) -> u32 {
    let sixteenths = (factor.clamp(1.0, 15.0) * 16.0).round() as u32;
    if sixteenths <= 16 {
        0
    } else {
        sixteenths << DITHER_SHIFT
    }
}

/// The factor [`dither_flags`] put in `flags` (WGSL `vg_composed_dither`).
pub fn dither_factor(flags: u32) -> f32 {
    (((flags >> DITHER_SHIFT) & 0xff) as f32 / 16.0).max(1.0)
}

/// [`ComposedPart::kind`]: the row's level starts at this bit (WGSL `VG_COMPOSED_KIND_LEVEL_SHIFT`).
pub const KIND_LEVEL_SHIFT: u32 = 8;

/// [`ComposedPart::kind`]: the row describes a cluster's parts together
/// ([`ComposedPart::cluster`]), not a part (WGSL `VG_COMPOSED_KIND_CLUSTER`).
pub const KIND_CLUSTER: u32 = 8;

/// [`ComposedPart::kind`] of a cluster row: from this bit, the extent of its parts' ranks in units
/// of `2^16`, rounded up; [`EXTENT_ALL`] is the whole circle (WGSL `VG_COMPOSED_KIND_EXTENT_SHIFT`).
pub const KIND_EXTENT_SHIFT: u32 = 16;
pub const EXTENT_ALL: u32 = 0xffff;

/// `MP_KIND_*` of the part rules, the bits of [`ComposedPart::kind`] they read.
const NEEDLE: u32 = 1;
const SOLID: u32 = 2;
const FOLIAGE: u32 = 4;

/// Nearest view depth a part's pixel size is taken at, metres (WGSL `VG_COMPOSED_MIN_DEPTH`).
const MIN_DEPTH: f32 = 0.01;
/// `2^-19`: what the rounding of a point placed and projected may be, over the size of the terms it
/// is summed from (WGSL `VG_COMPOSED_DEPTH_ROUNDING`).
const DEPTH_ROUNDING: f32 = 1.9073486e-6;

/// Word of a composed object row holding the first [`ComposedPart`] row of its asset
/// (`StaticObjectRow::first_index`).
pub const ROW_PARTS_WORD: u32 = 53;
/// Word of a composed object row holding the placement's rank offset
/// (`helio_clade_format::thinning::placement_offset`; `StaticObjectRow::index_count`).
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
    /// The level is under [`FORCED_LEVEL_MASK`]; [`HASHED_CUT_OUT`] is the bit above.
    pub forced_level: u32,
    /// The prototype an editor highlights, as its first part row + 1; 0 none. Read only by the debug pass, in
    /// [`crate::debug_view::VgDebugView::PlantHighlight`].
    pub highlight: u32,
}

/// One part at one level, in its asset's space; or a cluster's parts together ([`KIND_CLUSTER`],
/// [`Self::cluster`] says what each field then is). 48 bytes.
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
    /// The part's index among its asset's parts (its rank is `part_rank(piece, offset)`).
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

impl ComposedPart {
    /// The row of a cluster that holds `parts`: what the cull needs to know that none of them is
    /// drawn, in a part row's 48 bytes.
    ///
    /// - `centre` and `axis[0]`: a sphere that holds every part's sphere; `radius`: the largest of
    ///   the parts' radii.
    /// - `tube_radius`: the largest mean radius times the level's widening; 0 unless every part is a
    ///   tube.
    /// - `piece`: the lowest `rank_of(piece)`; the extent to the highest in `kind`
    ///   ([`KIND_EXTENT_SHIFT`]).
    /// - `kind`: foliage and solid only when every part is, needle when any is, the deepest level.
    ///
    /// Parts of different plants' tunings share no rule: such a cluster is never dropped (no cook
    /// makes one).
    pub fn cluster(parts: &[Self]) -> Self {
        let Some(first) = parts.first() else {
            return Self::default();
        };
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in parts {
            for k in 0..3 {
                lo[k] = lo[k].min(p.centre[k] - p.radius);
                hi[k] = hi[k].max(p.centre[k] + p.radius);
            }
        }
        let centre: [f32; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
        let reach = parts
            .iter()
            .map(|p| {
                (0..3)
                    .map(|k| (f64::from(p.centre[k]) - f64::from(centre[k])).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    + f64::from(p.radius)
            })
            .fold(0.0, f64::max);
        let alike = parts.iter().all(|p| p.exponents == first.exponents);
        let every = |flag: u32| {
            if alike && parts.iter().all(|p| p.kind & flag != 0) {
                flag
            } else {
                0
            }
        };
        let needle = if parts.iter().any(|p| p.kind & NEEDLE != 0) {
            NEEDLE
        } else {
            0
        };
        let tubes = alike && parts.iter().all(|p| p.tube_radius > 0.0);
        let level = parts
            .iter()
            .map(|p| (p.kind >> KIND_LEVEL_SHIFT) & 0xff)
            .max()
            .unwrap_or(0);
        let ranks = || parts.iter().map(|p| rank_of(p.piece));
        let (from, to) = (
            ranks().min().unwrap_or(0),
            ranks().max().unwrap_or(u32::MAX),
        );
        // Rounded up; an extent too long for its bits is the whole circle.
        let extent = (to - from).div_ceil(1 << 16).min(EXTENT_ALL);
        Self {
            centre,
            radius: parts.iter().map(|p| p.radius).fold(0.0, f32::max),
            axis: [(reach * 1.00001) as f32, 0.0, 0.0],
            tube_radius: if tubes {
                parts
                    .iter()
                    .map(|p| p.tube_radius * p.level_widen)
                    .fold(0.0, f32::max)
            } else {
                0.0
            },
            piece: from,
            kind: every(FOLIAGE)
                | every(SOLID)
                | needle
                | KIND_CLUSTER
                | level << KIND_LEVEL_SHIFT
                | extent << KIND_EXTENT_SHIFT,
            level_widen: 1.0,
            exponents: first.exponents,
        }
    }

    /// Whether the row describes a cluster ([`Self::cluster`]).
    pub fn is_cluster(&self) -> bool {
        self.kind & KIND_CLUSTER != 0
    }

    /// A cluster row's span of ranks before any rotation: the lowest, and how far they reach from it.
    pub fn rank_span(&self) -> (u32, u32) {
        let code = self.kind >> KIND_EXTENT_SHIFT;
        (
            self.piece,
            if code == EXTENT_ALL {
                u32::MAX
            } else {
                code << 16
            },
        )
    }

    /// The row as the part rules read it (WGSL `vg_composed_kind`).
    fn piece_kind(&self) -> PieceKind {
        PieceKind {
            radius: self.radius,
            tube_radius: self.tube_radius,
            needle: self.kind & NEEDLE != 0,
            solid: self.kind & SOLID != 0,
            foliage: self.kind & FOLIAGE != 0,
            plant: PlantTuning::from_word(self.exponents).unwrap_or(PlantTuning::NONE),
        }
    }
}

/// A column-major 4x4 matrix, as the shaders index it: `m[column][row]`.
pub type Columns = [[f32; 4]; 4];

fn length3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot_columns(m: &Columns, a: usize, b: usize) -> f32 {
    m[a][0] * m[b][0] + m[a][1] * m[b][1] + m[a][2] * m[b][2]
}

fn row3(m: &Columns, r: usize) -> [f32; 3] {
    [m[0][r], m[1][r], m[2][r]]
}

/// The view depth (clip w through `vp`) of the asset point `p` placed by `m`.
fn depth_of(m: &Columns, vp: &Columns, p: [f32; 3]) -> f32 {
    let c: [f32; 3] =
        std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r]);
    vp[0][3] * c[0] + vp[1][3] * c[1] + vp[2][3] * c[2] + vp[3][3]
}

/// Whether `vp` projects without depth: the CPU twin of `vg_composed_orthographic`.
fn orthographic(vp: &Columns) -> bool {
    row3(vp, 3) == [0.0; 3]
}

/// Pixels one asset unit covers at the nearest point of `part`: the CPU twin of
/// `vg_composed_px_per_unit`.
pub fn px_per_unit(m: &Columns, part: &ComposedPart, vp: &Columns, screen_height: f32) -> f32 {
    let scale = (0..3)
        .map(|c| length3([m[c][0], m[c][1], m[c][2]]))
        .fold(0.0, f32::max);
    let d = if orthographic(vp) {
        1.0
    } else {
        (depth_of(m, vp, part.centre) - part.radius * scale).max(MIN_DEPTH)
    };
    scale * length3(row3(vp, 1)) * 0.5 * screen_height / d
}

/// At least [`px_per_unit`] of every part of the cluster row `row`: the CPU twin of
/// `vg_composed_cluster_px_per_unit` (its comment says why it is a bound).
pub fn cluster_px_per_unit(
    m: &Columns,
    row: &ComposedPart,
    vp: &Columns,
    screen_height: f32,
) -> f32 {
    let (xx, yy, zz) = (
        dot_columns(m, 0, 0),
        dot_columns(m, 1, 1),
        dot_columns(m, 2, 2),
    );
    let (xy, yz, zx) = (
        dot_columns(m, 0, 1).abs(),
        dot_columns(m, 1, 2).abs(),
        dot_columns(m, 2, 0).abs(),
    );
    let scale = xx.max(yy).max(zz).sqrt();
    let stretch = (xx + xy + zx).max(yy + xy + yz).max(zz + yz + zx).sqrt();
    let reach = row.axis[0] * stretch;
    let terms = length3(row3(vp, 3))
        * (length3([m[3][0], m[3][1], m[3][2]]) + length3(row.centre) * stretch + reach)
        + vp[3][3].abs();
    let d = if orthographic(vp) {
        1.0
    } else {
        (depth_of(m, vp, row.centre) - reach - terms * DEPTH_ROUNDING).max(MIN_DEPTH)
    };
    scale * length3(row3(vp, 1)) * 0.5 * screen_height / d
}

/// The frame survivors are rotated by under `header`, when they are.
fn rotation_frame(header: &ComposedHeader) -> Option<u32> {
    (header.flags & TEMPORAL != 0).then_some(header.frame)
}

/// Whether `part` is drawn this frame in a placement of rank offset `offset` when `dither` times
/// its density of the pieces are: the CPU twin of `vg_composed_drawn`.
fn drawn_at(
    header: &ComposedHeader,
    offset: u32,
    part: &ComposedPart,
    m: &Columns,
    vp: &Columns,
    screen_height: f32,
    dither: f32,
) -> bool {
    let tuning = Tuning::from_gpu(&header.tuning);
    let ppu = px_per_unit(m, part, vp, screen_height);
    let (kind, rank) = (part.piece_kind(), part_rank(part.piece, offset));
    if dither <= 1.0 {
        return thin(
            &kind,
            part.level_widen,
            ppu,
            rank,
            rotation_frame(header),
            &tuning,
        )
        .0 > 0.0;
    }
    survives_at(
        rank,
        (thin_density(&kind, part.level_widen, ppu, &tuning) * dither).min(1.0),
        rotation_frame(header),
    )
}

/// Whether some drawer draws `part` this frame: the CPU twin of `vg_composed_survives`.
pub fn part_survives(
    header: &ComposedHeader,
    offset: u32,
    part: &ComposedPart,
    m: &Columns,
    vp: &Columns,
    screen_height: f32,
) -> bool {
    drawn_at(
        header,
        offset,
        part,
        m,
        vp,
        screen_height,
        dither_factor(header.flags),
    )
}

/// What a raster keeps of `part`'s pixels: the CPU twin of `vg_composed_keep` (the share in the low
/// 16 bits of [`KEEP_ONE`], the dither key above; [`KEEP_ALL`] for every pixel).
pub fn part_keep(
    header: &ComposedHeader,
    offset: u32,
    part: &ComposedPart,
    m: &Columns,
    vp: &Columns,
    screen_height: f32,
) -> u32 {
    let dither = dither_factor(header.flags);
    if dither <= 1.0 {
        return KEEP_ALL;
    }
    let ppu = px_per_unit(m, part, vp, screen_height);
    let density = thin_density(
        &part.piece_kind(),
        part.level_widen,
        ppu,
        &Tuning::from_gpu(&header.tuning),
    );
    let drawn = (density * dither).min(1.0);
    if density >= drawn {
        return KEEP_ALL;
    }
    let level = (density / drawn * KEEP_ONE as f32 + 0.5) as u32;
    if level >= KEEP_ONE {
        return KEEP_ALL;
    }
    level | (rank_of(part_rank(part.piece, offset)) & 0xffff_0000)
}

/// Where `part` puts its vertices this frame in a placement of rank offset `offset`: the enlargement about its
/// centre, in the asset's space (rows of a 3x4), or `None` when it is thinned out. The CPU twin of
/// `vg_composed_place` (the undithered set).
pub fn part_placed(
    header: &ComposedHeader,
    offset: u32,
    part: &ComposedPart,
    m: &Columns,
    vp: &Columns,
    screen_height: f32,
) -> Option<[[f32; 4]; 3]> {
    if !drawn_at(header, offset, part, m, vp, screen_height, 1.0) {
        return None;
    }
    let tuning = Tuning::from_gpu(&header.tuning);
    let (scale, widen, only_across) = thin(
        &part.piece_kind(),
        part.level_widen,
        px_per_unit(m, part, vp, screen_height),
        0,
        None,
        &tuning,
    );
    let along = if only_across { 1.0 } else { scale };
    let across = if part.axis == [0.0; 3] {
        along
    } else {
        scale * widen / part.level_widen.max(1.0e-6)
    };
    let (a, c) = (part.axis, part.centre);
    Some(std::array::from_fn(|r| {
        let l: [f32; 3] = std::array::from_fn(
            |q| if r == q { across } else { 0.0 } + (along - across) * a[r] * a[q],
        );
        [
            l[0],
            l[1],
            l[2],
            c[r] - (l[0] * c[0] + l[1] * c[1] + l[2] * c[2]),
        ]
    }))
}

/// Whether any part of the cluster row `row` may be drawn this frame: the CPU twin of
/// `vg_composed_cluster_survives`. Never false while [`part_survives`] holds for a part of it.
pub fn cluster_survives(
    header: &ComposedHeader,
    offset: u32,
    row: &ComposedPart,
    m: &Columns,
    vp: &Columns,
    screen_height: f32,
) -> bool {
    let mut density = span_density(
        &row.piece_kind(),
        cluster_px_per_unit(m, row, vp, screen_height),
        &Tuning::from_gpu(&header.tuning),
    );
    let dither = dither_factor(header.flags);
    if dither > 1.0 {
        density = (density * dither).min(1.0);
    }
    let (from, extent) = row.rank_span();
    span_survives_at(
        from.wrapping_add(offset),
        extent,
        density,
        rotation_frame(header),
    )
}

/// The composed instances' WGSL (the part rules' twin, then `vg_composed_*`). Needs
/// [`crate::WGSL`] and a `vg_composed_parts: VgComposedTable` binding.
pub fn wgsl() -> String {
    format!("{}\n{}", helio_clade_format::thinning::THINNING_WGSL, WGSL)
}

/// `vg_composed_*` alone (see [`wgsl`]).
pub const WGSL: &str = include_str!("../shaders/vg_composed.wgsl");

/// A table holding only a header, all zero: what a pass binds while no owner publishes one.
pub fn stand_in(
) -> [u8; std::mem::size_of::<ComposedHeader>() + std::mem::size_of::<ComposedPart>()] {
    [0; std::mem::size_of::<ComposedHeader>() + std::mem::size_of::<ComposedPart>()]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The WGSL validates with both object accessors and a pass's bindings, and its rows have the
    /// Rust sizes.
    /// The rasters' switch shares a word with the forced level: neither reads the other's bits.
    #[test]
    fn the_hashed_cut_out_sits_above_every_level() {
        assert_eq!(HASHED_CUT_OUT & FORCED_LEVEL_MASK, 0);
        for (name, value) in [
            ("VG_COMPOSED_HASHED_CUT_OUT", HASHED_CUT_OUT),
            ("VG_COMPOSED_FORCED_LEVEL_MASK", FORCED_LEVEL_MASK),
        ] {
            assert!(WGSL.contains(&format!("const {name}: u32 = {value:#x}u;")));
        }
    }

    #[test]
    fn wgsl_validates_and_matches_the_rows() {
        assert_eq!(std::mem::size_of::<ComposedHeader>(), 48);
        assert_eq!(std::mem::size_of::<ComposedPart>(), 48);
        let src = format!(
            "{}\n{}\n{}\n{}\n{}\n\
             struct Row {{ words: array<u32, 60> }}\n\
             struct Camera {{ view: mat4x4<f32>, proj: mat4x4<f32>, position_near: vec4<f32> }}\n\
             @group(0) @binding(0) var<storage, read> objects: array<Row>;\n\
             @group(0) @binding(1) var<storage, read> vg_published_objects: array<Row>;\n\
             @group(0) @binding(2) var<storage, read> words: array<vec4<u32>>;\n\
             @group(0) @binding(3) var<storage, read> composed_words: array<vec4<u32>>;\n\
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
                 out[1] = vg_composed_matrix(r, 0u, mat4x4<f32>(), cam.proj * cam.view, 720.0)[3].x + vg_composed_matrix_dithered(r, 0u, mat4x4<f32>(), cam.proj * cam.view, 720.0)[3].x + f32(vg_composed_keep(r, 0u, mat4x4<f32>(), cam.proj * cam.view, 720.0));\n\
                 out[2] = vg_composed_growth_px(r, 0u) + f32(VG_CLUSTER_FLAG_PARTS) + select(0.0, 1.0, vg_composed_cluster_survives(r, part, mat4x4<f32>(), cam.proj * cam.view, 720.0));\n\
             }}\n\
             fn crate_flags() -> u32 {{ return VG_INST_COMPOSED; }}\n",
            crate::WGSL,
            wgsl(),
            crate::object_row_wgsl("obj", "Row", "objects", "vg_published_objects"),
            crate::object_words_wgsl("obj_words", 60, "words", "composed_words"),
            "",
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let size = |name: &str| {
            let (h, _) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .expect(name);
            layouter[h].size as usize
        };
        assert_eq!(size("VgComposedHeader"), 48);
        assert_eq!(size("VgComposedPart"), 48);
        // The WGSL constants are the Rust ones.
        let constant = |name: &str| -> u32 {
            let (_, c) = module
                .constants
                .iter()
                .find(|(_, c)| c.name.as_deref() == Some(name))
                .expect(name);
            match module.global_expressions[c.init] {
                naga::Expression::Literal(naga::Literal::U32(v)) => v,
                ref e => panic!("{name}: {e:?}"),
            }
        };
        assert_eq!(
            constant("VG_CLUSTER_FLAG_PARTS"),
            crate::GpuCluster::FLAG_PARTS
        );
        assert_eq!(
            constant("VG_CLUSTER_PART_SHIFT"),
            crate::GpuCluster::PART_SHIFT
        );
        assert_eq!(constant("VG_COMPOSED_KIND_LEVEL_SHIFT"), KIND_LEVEL_SHIFT);
        assert_eq!(constant("VG_COMPOSED_KIND_CLUSTER"), KIND_CLUSTER);
        assert_eq!(constant("VG_COMPOSED_KIND_EXTENT_SHIFT"), KIND_EXTENT_SHIFT);
        assert_eq!(constant("VG_COMPOSED_EXTENT_ALL"), EXTENT_ALL);
        assert_eq!(
            (
                constant("MP_KIND_NEEDLE"),
                constant("MP_KIND_SOLID"),
                constant("MP_KIND_FOLIAGE")
            ),
            (NEEDLE, SOLID, FOLIAGE)
        );
        // The bits of a kind word do not overlap.
        assert_eq!((NEEDLE | SOLID | FOLIAGE) & KIND_CLUSTER, 0);
        for kind in [NEEDLE, SOLID, FOLIAGE, KIND_CLUSTER] {
            assert!(kind < 1 << KIND_LEVEL_SHIFT);
        }
        let real = |name: &str| -> f32 {
            let (_, c) = module
                .constants
                .iter()
                .find(|(_, c)| c.name.as_deref() == Some(name))
                .expect(name);
            match module.global_expressions[c.init] {
                naga::Expression::Literal(naga::Literal::F32(v)) => v,
                ref e => panic!("{name}: {e:?}"),
            }
        };
        assert_eq!(
            (
                real("VG_COMPOSED_MIN_DEPTH"),
                real("VG_COMPOSED_DEPTH_ROUNDING")
            ),
            (MIN_DEPTH, DEPTH_ROUNDING)
        );
        assert_eq!(
            real("MP_SPAN_SLACK"),
            helio_clade_format::thinning::SPAN_SLACK
        );
    }

    /// A stream of numbers in 0..1 for the randomised tests.
    struct Rng(u64);

    impl Rng {
        fn bits(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rank_of((self.0 >> 32) as u32)
        }

        fn unit(&mut self) -> f32 {
            (self.bits() >> 8) as f32 / (1u32 << 24) as f32
        }

        fn signed(&mut self) -> f32 {
            self.unit() * 2.0 - 1.0
        }

        /// Three orthonormal axes.
        fn axes(&mut self) -> [[f32; 3]; 3] {
            let unit = |v: [f32; 3]| v.map(|x| x / length3(v).max(1.0e-6));
            let a = unit([self.signed() + 0.01, self.signed(), self.signed()]);
            let b = [self.signed(), self.signed() + 0.02, self.signed()];
            let k = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let b = unit(std::array::from_fn(|i| b[i] - k * a[i]));
            [
                a,
                b,
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ],
            ]
        }
    }

    /// The cull's rule never drops a cluster that holds a drawn part: leaves, needles, twigs and
    /// both at once, of unequal sizes, in random runs of the prototype's rank order; placements
    /// turned, stretched, mirrored and sheared, up to kilometres from the origin; cameras inside
    /// the cluster and far away; every offset and frame, so spans that pass `2^32` too. And it
    /// does drop: most of the clusters none of whose parts is drawn.
    #[test]
    fn a_cluster_with_a_drawn_part_is_never_dropped() {
        let mut rng = Rng(5);
        let (mut survivors, mut empty, mut dropped, mut wrapped) = (0u32, 0u32, 0u32, 0u32);
        for case in 0..60_000u32 {
            let kind = [FOLIAGE, FOLIAGE | NEEDLE, SOLID, FOLIAGE][case as usize % 4];
            let tubes = case % 4 >= 2;
            let exponents = PlantTuning {
                exponents: [1.0; 2],
                twig_cap: [0.0, 4.0, 16.0][case as usize % 3],
                part_px: [0.0, 1.5][case as usize / 4 % 2],
                twig_px: [0.0, 0.75, 0.5][case as usize / 8 % 3],
                max_boost: [0.0, 4.0, 8.0][case as usize / 2 % 3],
            }
            .word();
            // Neighbours of the rank order of a bundle of 256 pieces.
            let bundle = rng.bits() % 1000;
            let mut order: Vec<u32> = (0..256).map(|p| bundle * 256 + p).collect();
            order.sort_by_key(|&p| rank_of(p));
            let n = 1 + rng.bits() as usize % 32;
            let at = rng.bits() as usize % (256 - n);
            let size = 0.01 + rng.unit() * 0.05;
            let spread = 0.02 + rng.unit() * 2.0;
            let parts: Vec<ComposedPart> = order[at..at + n]
                .iter()
                .map(|&piece| ComposedPart {
                    centre: std::array::from_fn(|_| rng.signed() * spread),
                    radius: size * (0.3 + rng.unit()),
                    axis: [0.0, 1.0, 0.0],
                    tube_radius: if tubes {
                        size * (0.02 + rng.unit() * 0.1)
                    } else {
                        0.0
                    },
                    piece,
                    kind: kind | 2 << KIND_LEVEL_SHIFT,
                    level_widen: 1.0 + rng.unit(),
                    exponents,
                })
                .collect();
            let row = ComposedPart::cluster(&parts);
            // The placement: a turn, a stretch an axis, sometimes a shear, somewhere.
            let axes = rng.axes();
            let far = [1.0f32, 100.0, 4000.0][rng.bits() as usize % 3];
            let stretch: [f32; 3] = std::array::from_fn(|_| {
                (0.4 + rng.unit()) * if rng.unit() < 0.2 { -1.0 } else { 1.0 }
            });
            let shear = if rng.unit() < 0.3 {
                rng.signed() * 0.6
            } else {
                0.0
            };
            let position: [f32; 3] = std::array::from_fn(|_| rng.signed() * far);
            let mut m: Columns = [[0.0; 4]; 4];
            for c in 0..3 {
                for r in 0..3 {
                    m[c][r] =
                        axes[c][r] * stretch[c] + if c == 1 { shear * axes[0][r] } else { 0.0 };
                }
                m[3][c] = position[c];
            }
            m[3][3] = 1.0;
            // The camera, looking about at the placement from a distance that thins it.
            let view = rng.axes();
            let distance = spread + rng.unit() * rng.unit() * size * 4000.0;
            let eye: [f32; 3] = std::array::from_fn(|k| position[k] - view[2][k] * distance);
            let cot = 1.0 / (0.3 + rng.unit() * 0.4);
            let mut vp: Columns = [[0.0; 4]; 4];
            let along = |a: [f32; 3]| -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
            for c in 0..3 {
                vp[c] = [cot * 0.6 * view[0][c], cot * view[1][c], 0.0, view[2][c]];
            }
            vp[3] = [
                cot * 0.6 * along(view[0]),
                cot * along(view[1]),
                0.1,
                along(view[2]),
            ];
            let header = ComposedHeader {
                tuning: Tuning {
                    max_boost: 1.0 + rng.unit() * 4.0,
                    min_part_px: 1.0 + rng.unit() * 3.0,
                    ..Tuning::DEFAULT
                }
                .to_gpu(),
                frame: case,
                flags: if case % 5 == 0 { 0 } else { TEMPORAL },
                ..Default::default()
            };
            let offset = placement_offset(rng.bits());
            let any = parts
                .iter()
                .any(|p| part_survives(&header, offset, p, &m, &vp, 1440.0));
            let kept = cluster_survives(&header, offset, &row, &m, &vp, 1440.0);
            assert!(
                kept || !any,
                "case {case}: a drawn part's cluster was dropped ({row:?})"
            );
            let worst = parts
                .iter()
                .map(|p| px_per_unit(&m, p, &vp, 1440.0))
                .fold(0.0, f32::max);
            assert!(
                cluster_px_per_unit(&m, &row, &vp, 1440.0)
                    * helio_clade_format::thinning::SPAN_SLACK
                    >= worst,
                "case {case}"
            );
            survivors += u32::from(any);
            empty += u32::from(!any);
            dropped += u32::from(!kept);
            let (from, extent) = row.rank_span();
            let rotated =
                from.wrapping_add(offset)
                    .wrapping_add(rotation_frame(&header).map_or(0, |f| {
                        f.wrapping_mul(helio_clade_format::thinning::GOLDEN_STEP)
                    }));
            wrapped += u32::from(any && rotated.checked_add(extent).is_none());
        }
        assert!(
            survivors > 5_000 && empty > 5_000 && wrapped > 200,
            "{survivors} with a drawn part ({wrapped} past 2^32), {empty} without"
        );
        assert!(
            dropped * 2 > empty,
            "{dropped} dropped of {empty} without a drawn part"
        );
    }

    /// The dither draws more pieces at a lower coverage each: the pieces drawn times the share of
    /// pixels each keeps is the undithered density, the wider set holds the undithered one, the
    /// cull's cluster test keeps it, and off it is exactly the rule without a dither.
    #[test]
    fn the_dither_keeps_the_expected_coverage() {
        let m: Columns = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // Looking down +z from 40 m: a leaf of 2 cm is under a pixel.
        let vp: Columns = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.7, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.1, 40.0],
        ];
        let parts: Vec<ComposedPart> = (0..4000)
            .map(|piece| ComposedPart {
                centre: [0.0; 3],
                radius: 0.02,
                axis: [0.0, 1.0, 0.0],
                tube_radius: 0.0,
                piece,
                kind: FOLIAGE,
                level_widen: 1.0,
                exponents: 0,
            })
            .collect();
        let row = ComposedPart::cluster(&parts);
        let plain = ComposedHeader {
            tuning: Tuning::DEFAULT.to_gpu(),
            ..Default::default()
        };
        let offset = placement_offset(7);
        let ppu = px_per_unit(&m, &parts[0], &vp, 1080.0);
        let density = thin_density(&parts[0].piece_kind(), 1.0, ppu, &Tuning::DEFAULT);
        assert!(density > 0.05 && density < 0.3, "{density}");
        for factor in [1.0f32, 2.0, 4.0, 15.0] {
            let header = ComposedHeader {
                flags: dither_flags(factor),
                ..plain
            };
            assert_eq!(dither_factor(header.flags), factor);
            let (mut covered, mut drawn) = (0.0f64, 0u32);
            for p in &parts {
                let survives = part_survives(&header, offset, p, &m, &vp, 1080.0);
                assert!(
                    survives || part_placed(&header, offset, p, &m, &vp, 1080.0).is_none(),
                    "the wider set holds the undithered one"
                );
                if survives {
                    assert!(cluster_survives(&header, offset, &row, &m, &vp, 1080.0));
                    let keep = part_keep(&header, offset, p, &m, &vp, 1080.0);
                    covered += if keep == KEEP_ALL {
                        1.0
                    } else {
                        f64::from(keep & 0xffff) / f64::from(KEEP_ONE)
                    };
                    drawn += 1;
                }
                if factor == 1.0 {
                    assert_eq!(
                        survives,
                        part_placed(&header, offset, p, &m, &vp, 1080.0).is_some()
                    );
                    assert_eq!(part_keep(&header, offset, p, &m, &vp, 1080.0), KEEP_ALL);
                }
            }
            let share = covered / parts.len() as f64;
            assert!(
                (share - f64::from(density)).abs() < 0.02,
                "factor {factor}: {share} covered for {density}"
            );
            let want = f64::from((density * factor).min(1.0));
            assert!(
                (f64::from(drawn) / parts.len() as f64 - want).abs() < 0.02,
                "factor {factor}: {drawn} drawn"
            );
        }
        assert_eq!(
            (
                dither_flags(0.0),
                dither_flags(1.0),
                dither_factor(TEMPORAL)
            ),
            (0, 0, 1.0)
        );
    }

    /// Through an orthographic view (a shadow face) depth changes nothing: a part covers the view's
    /// pixels per unit wherever it stands, and the cluster bound is that too.
    #[test]
    fn an_orthographic_view_takes_sizes_without_depth() {
        let part = ComposedPart {
            centre: [0.0; 3],
            radius: 0.5,
            piece: 0,
            ..bytemuck::Zeroable::zeroed()
        };
        // 4 world units across the view's height, depth 0..100 along -z.
        let vp = [
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, -0.01, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for z in [-5.0, -90.0] {
            let m = [
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, z, 1.0],
            ];
            assert_eq!(
                px_per_unit(&m, &part, &vp, 1024.0),
                2.0 * 0.5 * 0.5 * 1024.0
            );
            assert_eq!(
                cluster_px_per_unit(&m, &part, &vp, 1024.0),
                2.0 * 0.5 * 0.5 * 1024.0
            );
        }
    }

    /// A cluster row: the span holds every part's rank, the sphere every part's sphere, the sizes
    /// are the largest, and what only holds for some parts is not claimed for all.
    #[test]
    fn a_cluster_row_bounds_its_parts() {
        let part = |piece: u32, x: f32, radius: f32, tube_radius: f32, kind: u32| ComposedPart {
            centre: [x, 0.0, 0.0],
            radius,
            axis: [0.0; 3],
            tube_radius,
            piece,
            kind,
            level_widen: 2.0,
            exponents: 0,
        };
        let parts = [
            part(3, 0.0, 0.1, 0.01, SOLID | 1 << KIND_LEVEL_SHIFT),
            part(9, 4.0, 0.3, 0.02, SOLID | 2 << KIND_LEVEL_SHIFT),
            part(70, 1.0, 0.2, 0.005, SOLID),
        ];
        let row = ComposedPart::cluster(&parts);
        assert!(row.is_cluster() && parts.iter().all(|p| !p.is_cluster()));
        let (from, extent) = row.rank_span();
        for p in &parts {
            assert!(rank_of(p.piece).wrapping_sub(from) <= extent);
            assert!((p.centre[0] - row.centre[0]).abs() + p.radius <= row.axis[0]);
        }
        assert!(row.axis[0] < 2.3, "no larger than it must be: {row:?}");
        assert_eq!(
            (row.radius, row.tube_radius, row.level_widen),
            (0.3, 0.04, 1.0)
        );
        assert_eq!(
            row.kind & 0xffff,
            SOLID | KIND_CLUSTER | 2 << KIND_LEVEL_SHIFT
        );
        // One part: a span no longer than the rounding of the extent.
        assert_eq!(
            ComposedPart::cluster(&parts[..1]).rank_span(),
            (rank_of(3), 0)
        );
        // A leaf among tubes: neither rule thins them all.
        let mixed = ComposedPart::cluster(&[parts[0], part(5, 0.0, 0.1, 0.0, FOLIAGE | NEEDLE)]);
        assert_eq!(
            (mixed.kind & (SOLID | FOLIAGE | NEEDLE), mixed.tube_radius),
            (NEEDLE, 0.0)
        );
        // Ranks across the whole circle: the extent that says so.
        let mut all: Vec<ComposedPart> = (0..200_000)
            .map(|p| part(p, 0.0, 0.1, 0.0, FOLIAGE))
            .collect();
        assert_eq!(ComposedPart::cluster(&all).rank_span().1, u32::MAX);
        all.truncate(1);
        assert_eq!(ComposedPart::cluster(&all).rank_span().1, 0);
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
