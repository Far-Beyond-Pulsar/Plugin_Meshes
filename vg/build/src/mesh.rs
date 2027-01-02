//! Input mesh, vertex welding and the builder's global vertex store.
//!
//! The builder works on *unified* vertices: one per distinct
//! (position, attribute bytes) pair. Vertices that share a position but not
//! attributes (UV seams, hard edges) keep separate ids but share a *position
//! id* (`pid`). Topology (edge adjacency, crack checks) is decided on `pid`
//! so a seam is still a closed surface, while simplification treats every
//! seam vertex as locked so attribute discontinuities are never smeared.
//! The joints that move a skinned mesh's vertex are told apart like its attributes.

use std::collections::HashMap;
use std::fmt;

use helio_vg_format::{skin::Influences, VertexAttr, ATTR_STRIDE, COLORED_STRIDE};
use rayon::prelude::*;

use crate::math::{edge_key, pos_key, V3};
use crate::skin::Skin;
use crate::widen::Piece;

/// Indexed triangle mesh handed to the builder.
pub struct MeshInput<'a> {
    pub positions: &'a [[f32; 3]],
    /// Opaque per-vertex attribute bytes (normals, uvs, tangents ... packed
    /// however the caller likes): `positions.len() * attribute_stride` bytes.
    /// Copied verbatim into the page attribute stream. The builder knows two
    /// layouts ([`ATTR_STRIDE`], and [`COLORED_STRIDE`] of a painted mesh without a
    /// skin): it measures them and simplifies with them.
    pub attributes: &'a [u8],
    pub attribute_stride: usize,
    pub indices: &'a [u32],
    /// Material section per triangle; empty means "all section 0".
    pub tri_material: &'a [u32],
}

#[derive(Debug, PartialEq, Eq)]
pub enum BuildError {
    EmptyMesh,
    BadIndexCount,
    IndexOutOfRange,
    BadMaterialArray,
    BadAttributeArray,
    MaterialTooLarge,
    NonFinitePosition,
    /// A cluster group's streams do not fit in one 128 KiB page (attribute
    /// stride too large).
    GroupTooLarge,
    FileTooLarge,
    /// The DAG could not be reduced below [`crate::MAX_ROOT_PAGES`] root pages
    /// (geometry that does not simplify): the asset must not be pinned.
    RootTooLarge {
        pages: u32,
    },
    /// More part rows than `GpuCluster::MAX_PARTS` (`crate::build_part_chains`).
    TooManyParts,
    /// Two parts index the same vertex (`crate::build_part_chains`: a vertex names one part).
    SharedPartVertex,
    /// A skin without influences for each vertex, naming a joint it does not have, or whose
    /// joints are their own ancestors.
    BadSkin,
    /// More joints move one cluster than it can list (`helio_vg_format::skin`).
    TooManyJoints,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for BuildError {}

impl MeshInput<'_> {
    pub fn validate(&self) -> Result<(), BuildError> {
        if self.positions.iter().flatten().any(|x| !x.is_finite()) {
            return Err(BuildError::NonFinitePosition);
        }
        if !self.indices.len().is_multiple_of(3) {
            return Err(BuildError::BadIndexCount);
        }
        if self
            .indices
            .iter()
            .any(|&i| i as usize >= self.positions.len())
        {
            return Err(BuildError::IndexOutOfRange);
        }
        let tris = self.indices.len() / 3;
        if !self.tri_material.is_empty() && self.tri_material.len() != tris {
            return Err(BuildError::BadMaterialArray);
        }
        if self.tri_material.iter().any(|&m| m > 0xffff) {
            return Err(BuildError::MaterialTooLarge);
        }
        if self.positions.len().checked_mul(self.attribute_stride) != Some(self.attributes.len()) {
            return Err(BuildError::BadAttributeArray);
        }
        Ok(())
    }
}

/// A triangle over unified vertex ids with its material section.
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub v: [u32; 3],
    pub mat: u32,
}

/// What a connected piece of the source mesh may do in coarser levels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PieceKind {
    /// So small that it usually lies inside one group (a leaf, a stem).
    pub small: bool,
    /// Its open border is an outline of its own, not one another mesh may meet.
    pub outlined: bool,
    /// Of a small one, how large it looks across (`widen::Piece::size`).
    pub size: f32,
}

/// A piece with a larger share of open edges than this is a leaf or frond cut
/// out along its outline. Of a surface that merely ends somewhere (a wall, a
/// piece of terrain) few edges are open.
const OUTLINED: f32 = 0.1;

/// Growing vertex table. Simplification appends the vertices it places; ids
/// of existing vertices never change, so child clusters keep referring to the
/// geometry they were built from.
pub struct VertexStore {
    pub pos: Vec<V3>,
    /// Attribute record of this vertex: below [`Self::source_records`] the
    /// index of a source vertex (its bytes in [`MeshInput::attributes`]),
    /// from there on a record the builder wrote (see [`Self::add_record`]).
    pub attr: Vec<u32>,
    /// Number of source vertices (records in the input attribute array).
    pub source_records: u32,
    /// Records written by the builder for vertices whose attributes
    /// simplification updated, `stride` bytes each.
    built: Vec<u8>,
    stride: usize,
    /// Canonical id of the (bit-exact) position.
    pub pid: Vec<u32>,
    /// True if another vertex shares this position (attribute seam).
    pub seam: Vec<bool>,
    /// The connected piece of the source mesh the vertex belongs to, an index
    /// into [`Self::pieces`] (see [`mark_pieces`]); follows it up the DAG.
    pub piece: Vec<u32>,
    pub pieces: Vec<PieceKind>,
    /// The joints that move each vertex; empty when the mesh has no skin.
    pub skin: Vec<Influences>,
    /// Bounds of the source: nothing a coarser level places lies outside.
    pub bounds: [V3; 2],
    pid_map: HashMap<[u32; 3], u32>,
    pid_first: Vec<u32>,
}

impl VertexStore {
    pub(crate) fn new(source_records: u32, stride: usize) -> Self {
        Self {
            pos: Vec::new(),
            attr: Vec::new(),
            source_records,
            built: Vec::new(),
            stride,
            pid: Vec::new(),
            seam: Vec::new(),
            piece: Vec::new(),
            pieces: Vec::new(),
            skin: Vec::new(),
            bounds: [[f32::MIN; 3], [f32::MAX; 3]],
            pid_map: HashMap::new(),
            pid_first: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn kind(&self, v: u32) -> PieceKind {
        self.pieces
            .get(self.piece[v as usize] as usize)
            .copied()
            .unwrap_or_default()
    }

    /// `p`, or the nearest point to it inside the source's bounds.
    pub fn inside(&self, p: V3) -> V3 {
        std::array::from_fn(|k| p[k].max(self.bounds[0][k]).min(self.bounds[1][k]))
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Free the position->pid lookup once welding is done (the map is the
    /// largest transient of a 14M-vertex mesh). The DAG adds vertices only
    /// through [`Self::push_placed`] afterwards, with its own position ids.
    pub fn release_lookup(&mut self) {
        self.pid_map = HashMap::new();
    }

    /// Attribute bytes of vertex `v` (`source` is the input's attribute array).
    pub fn record<'a>(&'a self, v: u32, source: &'a [u8]) -> &'a [u8] {
        let r = self.attr[v as usize];
        if r < self.source_records {
            let at = r as usize * self.stride;
            &source[at..at + self.stride]
        } else {
            let at = (r - self.source_records) as usize * self.stride;
            &self.built[at..at + self.stride]
        }
    }

    /// Whether the records hold a colour ([`COLORED_STRIDE`]).
    pub fn painted(&self) -> bool {
        self.stride == COLORED_STRIDE as usize
    }

    /// The attributes of vertex `v`, where the records use the format's layout.
    pub fn attributes(&self, v: u32, source: &[u8]) -> Option<VertexAttr> {
        if self.painted() {
            VertexAttr::decode_colored(self.record(v, source))
        } else if self.stride == ATTR_STRIDE as usize {
            VertexAttr::decode(self.record(v, source))
        } else {
            None
        }
    }

    /// Store a builder-written attribute record, as much of `bytes` as the
    /// asset's records hold (`stride`); returns its index for [`Self::attr`].
    pub fn add_record(&mut self, bytes: &[u8]) -> u32 {
        let bytes = &bytes[..self.stride];
        let id = self.source_records + (self.built.len() / self.stride.max(1)) as u32;
        self.built.extend_from_slice(bytes);
        id
    }

    /// A fresh position id, for the wedges (vertices at one position with
    /// different attributes) of one vertex the builder placed.
    pub fn new_pid(&mut self) -> u32 {
        let pid = self.pid_first.len() as u32;
        self.pid_first.push(self.pos.len() as u32);
        pid
    }

    /// Append a vertex the builder placed, at position id `pid` (from
    /// [`Self::new_pid`]); `seam` when the position has several wedges, `skin` in a
    /// skinned mesh.
    pub fn push_placed(
        &mut self,
        pos: V3,
        attr: u32,
        pid: u32,
        seam: bool,
        piece: u32,
        skin: Option<Influences>,
    ) -> u32 {
        let id = self.pos.len() as u32;
        self.skin.extend(skin);
        debug_assert!(self.skin.is_empty() || self.skin.len() == self.pos.len() + 1);
        self.pos.push(pos);
        self.attr.push(attr);
        self.pid.push(pid);
        self.seam.push(seam);
        self.piece.push(piece);
        id
    }

    /// How much the table holds, for [`Self::rewind`].
    pub(crate) fn mark(&self) -> [usize; 3] {
        [self.pos.len(), self.built.len(), self.pid_first.len()]
    }

    /// Drops what was added since `mark`.
    pub(crate) fn rewind(&mut self, [vertices, built, pids]: [usize; 3]) {
        self.pos.truncate(vertices);
        self.attr.truncate(vertices);
        self.pid.truncate(vertices);
        self.seam.truncate(vertices);
        self.piece.truncate(vertices);
        self.skin.truncate(vertices);
        self.built.truncate(built);
        self.pid_first.truncate(pids);
    }

    /// Number of position ids handed out so far.
    pub fn pid_count(&self) -> u32 {
        self.pid_first.len() as u32
    }

    pub fn push(&mut self, pos: V3, attr: u32) -> u32 {
        let id = self.pos.len() as u32;
        let next = self.pid_first.len() as u32;
        let mut seam = false;
        let pid = match self.pid_map.get(&pos_key(pos)) {
            Some(&p) => {
                // Two distinct vertices at one position: both are seams from
                // now on so neither is ever moved.
                seam = true;
                self.seam[self.pid_first[p as usize] as usize] = true;
                p
            }
            None => {
                self.pid_map.insert(pos_key(pos), next);
                self.pid_first.push(id);
                next
            }
        };
        self.pos.push(pos);
        self.attr.push(attr);
        self.pid.push(pid);
        self.seam.push(seam);
        self.piece.push(0);
        id
    }
}

/// Weld identical (position, attribute, influences) vertices, drop triangles that are
/// degenerate in position, and return the unified store + triangle list.
pub(crate) fn weld(mesh: &MeshInput, skin: Option<&Skin>) -> (VertexStore, Vec<Tri>) {
    let n = mesh.positions.len();
    let stride = mesh.attribute_stride;
    let attr = |i: u32| &mesh.attributes[i as usize * stride..(i as usize + 1) * stride];
    let moved = |i: u32| skin.map(|s| s.influences[i as usize]);

    let mut order: Vec<u32> = (0..n as u32).collect();
    // Index is the final tiebreak, so the sort is total and deterministic.
    order.par_sort_unstable_by(|&a, &b| {
        pos_key(mesh.positions[a as usize])
            .cmp(&pos_key(mesh.positions[b as usize]))
            .then_with(|| attr(a).cmp(attr(b)))
            .then_with(|| moved(a).cmp(&moved(b)))
            .then(a.cmp(&b))
    });
    // rep[i] = smallest source index with identical (pos, attr, influences).
    let mut rep = vec![0u32; n];
    let mut run_start = 0;
    for k in 0..n {
        let i = order[k];
        let same = k > 0 && {
            let p = order[run_start];
            pos_key(mesh.positions[p as usize]) == pos_key(mesh.positions[i as usize])
                && attr(p) == attr(i)
                && moved(p) == moved(i)
        };
        if !same {
            run_start = k;
        }
        rep[i as usize] = order[run_start];
    }
    // Unified ids in ascending representative order (keeps source locality).
    let mut store = VertexStore::new(n as u32, stride);
    let mut unified = vec![u32::MAX; n];
    for i in 0..n {
        if rep[i] as usize == i {
            unified[i] = store.push(mesh.positions[i], i as u32);
            store.skin.extend(moved(i as u32));
        }
    }
    for i in 0..n {
        unified[i] = unified[rep[i] as usize];
    }

    let mut tris = Vec::with_capacity(mesh.indices.len() / 3);
    for (t, c) in mesh.indices.chunks_exact(3).enumerate() {
        let v = [
            unified[c[0] as usize],
            unified[c[1] as usize],
            unified[c[2] as usize],
        ];
        let p = [
            store.pid[v[0] as usize],
            store.pid[v[1] as usize],
            store.pid[v[2] as usize],
        ];
        if p[0] == p[1] || p[1] == p[2] || p[0] == p[2] {
            continue;
        }
        let mat = if mesh.tri_material.is_empty() {
            0
        } else {
            mesh.tri_material[t]
        };
        tris.push(Tri { v, mat });
    }
    (store, tris)
}

/// Finds the source's connected pieces (by position id) and what kind they are;
/// those with at most `max_tris` triangles are small. Decided once on the source
/// mesh so that a coarse level's small remainder of a big surface is never
/// mistaken for a small piece.
pub fn mark_pieces(vs: &mut VertexStore, tris: &[Tri], max_tris: usize) {
    let np = vs.pid.iter().copied().max().map_or(0, |m| m as usize + 1);
    let mut parent: Vec<u32> = (0..np as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    let mut edges: Vec<u64> = Vec::with_capacity(tris.len() * 3);
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in tris {
        let p = t.v.map(|v| vs.pid[v as usize]);
        let a = find(&mut parent, p[0]);
        for k in 1..3 {
            let a = find(&mut parent, a);
            let b = find(&mut parent, p[k]);
            if a != b {
                parent[b as usize] = a;
            }
        }
        for k in 0..3 {
            edges.push(edge_key(p[k], p[(k + 1) % 3]));
            let at = vs.pos[t.v[k] as usize];
            for x in 0..3 {
                lo[x] = lo[x].min(at[x]);
                hi[x] = hi[x].max(at[x]);
            }
        }
    }
    vs.bounds = [lo, hi];
    edges.par_sort_unstable();
    let mut index = vec![u32::MAX; np];
    let mut count: Vec<[u32; 3]> = Vec::new();
    let mut of = |parent: &mut [u32], pid: u32, count: &mut Vec<[u32; 3]>| {
        let at = &mut index[find(parent, pid) as usize];
        if *at == u32::MAX {
            *at = count.len() as u32;
            count.push([0; 3]);
        }
        *at
    };
    for i in 0..vs.len() {
        vs.piece[i] = of(&mut parent, vs.pid[i], &mut count);
    }
    for t in tris {
        count[vs.piece[t.v[0] as usize] as usize][0] += 1;
    }
    for uses in edges.chunk_by(|a, b| a == b) {
        let c = &mut count[of(&mut parent, uses[0] as u32, &mut Vec::new()) as usize];
        c[1] += 1;
        c[2] += u32::from(uses.len() == 1);
    }
    let mut small: Vec<Vec<[u32; 3]>> = vec![Vec::new(); count.len()];
    for t in tris {
        let piece = vs.piece[t.v[0] as usize] as usize;
        if count[piece][0] as usize <= max_tris {
            small[piece].push(t.v);
        }
    }
    vs.pieces = count
        .par_iter()
        .zip(&small)
        .map(|(&[tris, edges, open], own)| {
            let small = tris > 0 && tris as usize <= max_tris;
            let size = if small {
                let pos = own
                    .iter()
                    .flatten()
                    .map(|&v| (vs.pid[v as usize], vs.pos[v as usize]))
                    .collect();
                let own = own.iter().map(|t| t.map(|v| vs.pid[v as usize])).collect();
                Piece::of(own, &pos, &|_| false).size()
            } else {
                0.0
            };
            PieceKind {
                small,
                outlined: small || open as f32 > OUTLINED * edges as f32,
                size,
            }
        })
        .collect();
}
