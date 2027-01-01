//! Virtual-geometry offline builder (plan: `docs/public/docs/engine-dev/geometry/virtual-geometry.md`,
//! section 2.1 / task T2).
//!
//! Pure CPU: an indexed triangle mesh goes in, a `.vgeo` byte blob comes out
//! (cluster DAG + always-resident hierarchy + 128 KiB pages). No GPU
//! dependencies; the output is a deterministic function of the input and the
//! [`BuildOptions`].
//!
//! Pipeline: [`mesh::weld`] -> per-material [`cluster`] -> repeat
//! { [`partition`] (`meshopt_partitionClusters`), [`simplify`] toward half
//! the triangles with the group border locked, attribute-aware quadrics,
//! optimal vertex placement and an error limit (see [`dag`]), split,
//! [`deviation`] } -> [`pack::write_vgeo`]. Loose leaves go on as volume [`cells`] once
//! those are fewer.
//!
//! Error metric: every group's error is a rigorous two-sided Hausdorff bound
//! between its simplified surface and the original (level-0) surface it
//! stands for, with the normal / uv change converted to the same unit
//! (module `deviation`); parent error is `max(children, measured)`, never a
//! sum and never a safety factor. The simplifier's own estimate only steers
//! the collapses.

pub mod batch;
mod cells;
mod charts;
mod cluster;
mod dag;
mod deviation;
mod explain;
mod file;
mod math;
mod mesh;
mod nearest;
mod pack;
mod part_chains;
mod partition;
mod parts;
mod reader;
mod simplify;
mod skin;
mod thin;
mod widen;
// meshopt's C++ allocator on wasm32 (no C++ standard library there).
#[cfg(target_arch = "wasm32")]
mod wasm_cpp_alloc;

pub use cells::Cells;
pub use dag::{build_dag, ClusterNode, Dag, Group, Stage, NONE};
pub use explain::explain;
pub use file::{
    DecodedCluster, Projection, SelectedCluster, VgeoMeta, LATTICE_BITS, LATTICE_MAX,
    POS_BLOCK_HEADER_WORDS,
};
pub use helio_vg_format::skin::Influences;
pub use math::sphere_contains;
pub use mesh::{BuildError, MeshInput, VertexStore};
// Nearest-triangle queries, also for measuring how far a simpler mesh is off.
pub use nearest::{Near, Stack, TriSet};
pub use pack::{write_vgeo, BuildOptions, MAX_ROOT_PAGES};
pub use part_chains::{
    build_part_chains, part_chain_dag, part_row, PartChain, PartChainsAsset, PartChainsInput,
    PartLevel, PartRow, BUNDLE_TRIANGLES,
};
pub use parts::{group_parts, Grouping, Instance, PartsOptions, PartsStats};
pub use reader::{PageView, ParseError, VgeoReader};
pub use skin::Skin;

/// Builder revision stored in the upper 16 bits of asset flags. The binary
/// format stays readable, but derived caches from older algorithms must cook
/// again. Revision 2 fixed accumulated QEM error and premature hierarchy stop;
/// revision 3 measures each group's error against the original surface
/// (`deviation`), reduces 40% per level and stops stalled levels. Revision 5 builds a real DAG for disconnected/island geometry (floating pieces, proximity merging, appearance error) and bounds the pinned root set to `MAX_ROOT_PAGES`.
/// Revision 7 restores revision 5 foliage simplification and coverage error.
/// Revision 6 produced distorted foliage and excessive refinement; recook it.
/// Revision 12 stores the true deviation (position, normal and uv, no baked density relaxation).
/// Revision 13 simplifies with attribute-aware quadrics and optimal vertex
/// placement under an error limit, partitions with meshoptimizer and stores a
/// rigorous two-sided deviation from the original surface.
/// Revision 16 stores each cluster's own box and longest edge (`GpuClusterBounds`).
/// Revision 17 builds the hierarchy a level at a time and stores a box of what is below each child.
/// Revision 18 simplifies small solid pieces as surfaces and bounds the deviation from the
/// triangles each one lies over.
/// Revision 19 is that with plants' middle levels (`thin`) and the cover of thin shapes kept.
/// Revision 20 leaves out triangles that fell onto an edge, which kept what is around them
/// from being simplified.
/// Revision 22 (21 is taken by work not yet merged) leaves out specks, such as closed leaf
/// stalks, also from groups that simplified well enough, and measures a two-sided sheet
/// as wide as one side.
/// Revision 26 (23 to 25 were never merged) goes on in volume cells where the loose pieces of a
/// mesh take fewer of them, with trunks once they are thinner than a cell, and lets clusters
/// that waited two levels move further.
/// Revision 27 keeps the facet of each of the mesh's vertices
/// ([`helio_vg_format::VertexAttr::facet`]), which every earlier cook has as 0: none.
pub const COOK_REVISION: u32 = 27;

pub fn is_current_cook(header: &helio_vg_format::VgeoHeader) -> bool {
    header.asset.flags >> 16 == COOK_REVISION
}

/// Set in [`helio_vg_format::GpuAssetHeader::flags`] of a build asked to keep the cover of
/// thin things ([`build_vgeo_observed`]).
const KEEP_COVER: u32 = 1;

/// Whether the build was asked to keep the cover of thin things.
pub fn keeps_cover(header: &helio_vg_format::VgeoHeader) -> bool {
    header.asset.flags & KEEP_COVER != 0
}

/// Build a `.vgeo` from a mesh. Same input and options give the same bytes
/// regardless of thread count.
pub fn build_vgeo(mesh: &MeshInput, opts: &BuildOptions) -> Result<Vec<u8>, BuildError> {
    build_vgeo_observed(mesh, None, opts, false, &mut |_| {})
}

/// [`build_vgeo`], telling `done` each stage as it ends (a level's stages once a level).
///
/// `keep_cover`: simplified tubes and leaves are widened so that they cover what
/// they did and do not fade out with distance, at the cost of a slightly
/// different shape. A mesh that only becomes virtual geometry with more freedom
/// (see `dag`) gets this either way.
///
/// With a `skin` the file also says which joints move each vertex, and its errors are bounds
/// for every pose of a skeleton whose joints turn about their pivots (see [`Skin`]).
pub fn build_vgeo_observed(
    mesh: &MeshInput,
    skin: Option<&Skin>,
    opts: &BuildOptions,
    keep_cover: bool,
    done: &mut dyn FnMut(Stage),
) -> Result<Vec<u8>, BuildError> {
    let mut file = Err(BuildError::EmptyMesh);
    dag::build_dag_observed(mesh, skin, keep_cover, done, &mut |dag| {
        file = write_vgeo(dag, mesh.attributes, mesh.attribute_stride, opts);
        !matches!(file, Err(BuildError::RootTooLarge { .. }))
    })?;
    done(Stage::Pack);
    let mut file = file?;
    if keep_cover {
        use helio_vg_format::{GpuAssetHeader, VgeoHeader};
        let at =
            std::mem::offset_of!(VgeoHeader, asset) + std::mem::offset_of!(GpuAssetHeader, flags);
        file[at] |= KEEP_COVER as u8;
    }
    Ok(file)
}
