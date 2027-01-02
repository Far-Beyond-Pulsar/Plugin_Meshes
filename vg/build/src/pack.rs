//! `.vgeo` writer: cluster encoding, page packing, hierarchy, container.

use bytemuck::bytes_of;
use helio_vg_format::skin::{self, Influences};
use helio_vg_format::*;
use rayon::prelude::*;

use crate::dag::{Dag, NONE};
use crate::file::*;
use crate::math::*;
use crate::mesh::BuildError;

/// Builder knobs. Everything that changes the output bytes lives here so
/// "same input + same options => same bytes" is checkable.
/// Most pages an asset may pin as its always-resident root set (2 MiB).
pub const MAX_ROOT_PAGES: u32 = 16;

#[derive(Clone, Debug)]
pub struct BuildOptions {
    /// Content id of the source geometry (xxh3-128, low then high); stored
    /// verbatim in the header and used by callers as the cache key.
    pub content_id: [u64; 2],
    /// How many of the coarsest DAG levels must be resident before the asset
    /// is VG-active (`GpuAssetHeader::root_page_count`). The root level alone
    /// already guarantees a hole-free cut; more levels give a nicer first
    /// image. Clamped to at least 1.
    pub resident_levels: u32,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            content_id: [0; 2],
            resident_levels: 2,
        }
    }
}

#[derive(Default)]
struct Enc {
    tris: u32,
    verts: u32,
    pos: Vec<u8>,
    attr: Vec<u8>,
    idx: Vec<u8>,
    cone: u32,
    bounds: GpuClusterBounds,
}

impl Enc {
    fn bytes(&self) -> usize {
        std::mem::size_of::<GpuCluster>()
            + std::mem::size_of::<GpuClusterBounds>()
            + self.pos.len()
            + self.attr.len()
            + self.idx.len()
    }
}

fn put_bits(words: &mut [u32], bitpos: usize, value: u32, nbits: u32) {
    if nbits == 0 {
        return;
    }
    let (w, o) = (bitpos / 32, (bitpos % 32) as u32);
    words[w] |= value << o;
    if o + nbits > 32 {
        words[w + 1] |= value >> (32 - o);
    }
}

/// Backface cone (`cutoff = cos(half-angle)`) with the widening the format requires: the axis is quantized
/// first, the half-angle is measured against the *quantized* axis, then padded
/// for the shader's own rounding and the cos cutoff is rounded down (a wider cone
/// only ever culls less).
fn cone_for(dag: &Dag, tris: &[[u32; 3]]) -> u32 {
    let mut normals = Vec::with_capacity(tris.len());
    let mut sum = [0.0f32; 3];
    for t in tris {
        let (a, b, c) = (
            dag.vs.pos[t[0] as usize],
            dag.vs.pos[t[1] as usize],
            dag.vs.pos[t[2] as usize],
        );
        let n = normalize(cross(sub(b, a), sub(c, a)));
        if n != [0.0; 3] {
            sum = add(sum, n);
            normals.push(n);
        }
    }
    let disabled = pack_cone([0.0, 0.0, 1.0], 1.0);
    // Of several joints each turns its part of the cluster its own way.
    let mut moved = tris
        .iter()
        .flatten()
        .filter_map(|&v| dag.vs.skin.get(v as usize));
    if let Some(first) = moved.next() {
        if first.weights[1] > 0 || moved.any(|m| m != first) {
            return disabled;
        }
    }
    let axis = normalize(sum);
    if normals.is_empty() || axis == [0.0; 3] {
        return disabled;
    }
    let (qa, _) = unpack_cone(pack_cone(axis, 0.0));
    let qa = normalize(qa);
    if qa == [0.0; 3] {
        return disabled;
    }
    let mindp = normals.iter().map(|&n| dot(n, qa)).fold(1.0f32, f32::min);
    let alpha = mindp.clamp(-1.0, 1.0).acos() + 0.02;
    if mindp <= 0.05 || alpha >= std::f32::consts::FRAC_PI_2 - 0.02 {
        return disabled;
    }
    // cutoff = cos(half-angle), rounded DOWN (smaller cos = wider cone = culls less).
    let cutoff = ((alpha.cos() * 127.0).floor() / 127.0).clamp(0.0, 1.0);
    pack_cone(axis, cutoff)
}

struct Lattice {
    origin: [f32; 3],
    step: f32,
}

impl Lattice {
    /// What a reader decodes `q` to.
    fn decode(&self, q: [u32; 3]) -> V3 {
        helio_vg_format::testing::dequantize(
            q,
            &GpuAssetQuant {
                origin: self.origin,
                step: self.step,
            },
        )
    }

    fn quantize(&self, p: V3) -> [u32; 3] {
        let mut q = [0u32; 3];
        for i in 0..3 {
            let v = ((p[i] as f64 - self.origin[i] as f64) / self.step as f64).round();
            q[i] = v.clamp(0.0, LATTICE_MAX as f64) as u32;
        }
        q
    }
}

/// Bytes of a vertex's attribute record in a page, of a mesh cooked from records of
/// `stride`.
fn stored_stride(stride: usize) -> usize {
    if stride == COLORED_STRIDE as usize {
        ATTR_STRIDE as usize
    } else {
        stride
    }
}

fn encode_cluster(
    dag: &Dag,
    ci: usize,
    attrs: &[u8],
    stride: usize,
    lat: &Lattice,
) -> Result<Enc, BuildError> {
    let c = &dag.clusters[ci];
    let mut verts: Vec<u32> = Vec::new();
    let mut idx = Vec::with_capacity(c.tris.len() * 3 + 3);
    let walked = if c.cells.is_none() {
        helio_vg_codec::walk(&c.tris)
    } else {
        c.tris.clone()
    };
    for t in walked {
        for v in t {
            let li = match verts.iter().position(|&x| x == v) {
                Some(p) => p,
                None => {
                    verts.push(v);
                    verts.len() - 1
                }
            };
            idx.push(li as u8);
        }
    }
    debug_assert!(verts.len() <= CLUSTER_MAX_VERTS as usize);
    while idx.len() % 4 != 0 {
        idx.push(0);
    }
    // An asset cooked from parts: each vertex's part after the indices (`GpuCluster::FLAG_PARTS`).
    if !dag.vertex_part.is_empty() {
        idx.extend(verts.iter().map(|&v| dag.vertex_part[v as usize]));
        while idx.len() % 4 != 0 {
            idx.push(0);
        }
    }

    let q: Vec<[u32; 3]> = verts
        .iter()
        .map(|&v| lat.quantize(dag.vs.pos[v as usize]))
        .collect();
    let mut lo = [u32::MAX; 3];
    let mut hi = [0u32; 3];
    for p in &q {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let bits: Vec<u32> = (0..3)
        .map(|i| 32 - (hi[i] - lo[i]).leading_zeros())
        .collect();
    let per_vert = (bits[0] + bits[1] + bits[2]) as usize;
    let stream_words = (per_vert * q.len()).div_ceil(32);
    let mut words = vec![0u32; POS_BLOCK_HEADER_WORDS + stream_words];
    words[0..3].copy_from_slice(&lo);
    words[3] = bits[0] | (bits[1] << 8) | (bits[2] << 16);
    // words[4] (attribute offset) is patched once the page layout is known.
    let mut bitpos = 0;
    for p in &q {
        for i in 0..3 {
            put_bits(
                &mut words[POS_BLOCK_HEADER_WORDS..],
                bitpos,
                p[i] - lo[i],
                bits[i],
            );
            bitpos += bits[i] as usize;
        }
    }

    let mut attr = Vec::with_capacity(verts.len() * stride + 3);
    // A painted mesh's colours lie apart from the records (`GpuCluster::FLAG_COLORED`).
    let record = stored_stride(stride);
    for &v in &verts {
        attr.extend_from_slice(&dag.vs.record(v, attrs)[..record]);
    }
    for &v in &verts {
        attr.extend_from_slice(&dag.vs.record(v, attrs)[record..]);
    }
    while attr.len() % 4 != 0 {
        attr.push(0);
    }

    if !dag.vs.skin.is_empty() {
        let moved: Vec<Influences> = verts.iter().map(|&v| dag.vs.skin[v as usize]).collect();
        attr.extend(skin::encode(&moved).ok_or(BuildError::TooManyJoints)?);
    }

    let decoded: Vec<V3> = q.iter().map(|&q| lat.decode(q)).collect();
    let tris = idx[..c.tris.len() * 3]
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]]);
    let mut bounds = GpuClusterBounds::of(&decoded, tris);
    if let Some(cells) = c.cells {
        // A cell's square faces the view, so it stays in the ball around its cube.
        let reach = cells.size * 0.5 * 3.0f32.sqrt();
        bounds.half = bounds.half.map(|h| (h + reach).next_up());
        bounds.max_edge = cells.size;
    }

    Ok(Enc {
        bounds,
        tris: c.tris.len() as u32,
        verts: verts.len() as u32,
        pos: bytemuck::cast_slice(&words).to_vec(),
        attr,
        idx,
        cone: cone_for(dag, &c.tris),
    })
}

/// What a child of a hierarchy node stands for: a group or a subtree.
#[derive(Clone, Copy)]
struct Item {
    /// As in [`GpuHierarchyNode::children`].
    child: u32,
    sphere: [f32; 4],
    err: f32,
    bounds: GpuNodeBox,
}

/// Fills node `idx` with `items` (at most [`NODE_FANOUT`]); the item that stands for it.
fn fill_node(idx: usize, items: &[Item], nodes: &mut [GpuHierarchyNode]) -> Item {
    let node = &mut nodes[idx];
    for (p, it) in items.iter().enumerate() {
        node.children[p] = it.child;
        node.spheres[p] = it.sphere;
        node.max_parent_error[p] = it.err;
        node.boxes[p] = it.bounds;
    }
    Item {
        child: idx as u32,
        sphere: items[1..]
            .iter()
            .fold(items[0].sphere, |s, it| sphere_union(s, it.sphere)),
        err: items.iter().fold(0.0, |e, it| e.max(it.err)),
        bounds: GpuNodeBox::holding(items.iter().map(|it| it.bounds)),
    }
}

/// The subtree over `items`, in their order; the item itself when there is one.
fn build_subtree(items: &[Item], nodes: &mut Vec<GpuHierarchyNode>) -> Item {
    if let [item] = items {
        return *item;
    }
    let idx = nodes.len();
    nodes.push(GpuHierarchyNode::default());
    let n = items.len();
    let parts = n.min(NODE_FANOUT);
    let children: Vec<Item> = (0..parts)
        .map(|p| build_subtree(&items[p * n / parts..(p + 1) * n / parts], nodes))
        .collect();
    fill_node(idx, &children, nodes)
}

/// The hierarchy over an asset's groups, `levels` from the finest to the
/// coarsest; the root is node 0.
///
/// Every level has a subtree of its own. Groups of different levels overlap in
/// space, so a subtree of mixed levels would hold a coarse group's box and a
/// fine group's together: too large to be hidden or outside the view, and with
/// the coarse group's error, too large for the fine groups to be left out by.
/// The finest levels hang nearest the root: they hold the most groups.
fn build_hierarchy(levels: &[Vec<Item>]) -> Vec<GpuHierarchyNode> {
    let mut nodes = vec![GpuHierarchyNode::default()];
    let mut roots: Vec<Item> = levels
        .iter()
        .filter(|l| !l.is_empty())
        .map(|l| build_subtree(l, &mut nodes))
        .collect();
    while roots.len() > NODE_FANOUT {
        let idx = nodes.len();
        nodes.push(GpuHierarchyNode::default());
        let tail = roots.split_off(roots.len() - NODE_FANOUT);
        roots.push(fill_node(idx, &tail, &mut nodes));
    }
    fill_node(0, &roots, &mut nodes);
    nodes
}

fn align(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

pub fn write_vgeo(
    dag: &Dag,
    attrs: &[u8],
    stride: usize,
    opts: &BuildOptions,
) -> Result<Vec<u8>, BuildError> {
    // ── lattice ────────────────────────────────────────────────────────────
    let used = dag
        .clusters
        .iter()
        .flat_map(|c| c.tris.iter().flatten())
        .map(|&v| dag.vs.pos[v as usize]);
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in used {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let ext = (0..3).map(|i| (hi[i] - lo[i]) as f64).fold(0.0, f64::max);
    let step = if ext > 0.0 {
        (ext * (1.0 + 1e-6) / LATTICE_MAX as f64) as f32
    } else {
        1.0
    };
    let lat = Lattice { origin: lo, step };

    let skinned = !dag.vs.skin.is_empty();

    // ── encode clusters ────────────────────────────────────────────────────
    let enc: Vec<Enc> = (0..dag.clusters.len())
        .into_par_iter()
        .map(|ci| encode_cluster(dag, ci, attrs, stride, &lat))
        .collect::<Result<_, _>>()?;

    // ── page packing ───────────────────────────────────────────────────────
    // Coarsest level first so root/coarse pages are a resident prefix; within
    // a level, Morton order keeps spatially close groups in the same page so a
    // view-dependent request touches few pages.
    let frame = morton_frame(
        dag.groups
            .iter()
            .map(|g| [g.sphere[0], g.sphere[1], g.sphere[2]]),
    );
    let mut order: Vec<usize> = (0..dag.groups.len()).collect();
    let key = |g: usize| {
        let s = dag.groups[g].sphere;
        (
            std::cmp::Reverse(dag.groups[g].level),
            morton3([s[0], s[1], s[2]], frame),
            g,
        )
    };
    order.sort_by_key(|&g| key(g));

    let page_payload = PAGE_BYTES as usize - std::mem::size_of::<PageHeader>();
    let mut pages: Vec<Vec<usize>> = Vec::new();
    let mut used_bytes = usize::MAX;
    for &g in &order {
        let sz: usize = dag.groups[g]
            .clusters
            .iter()
            .map(|&c| enc[c as usize].bytes())
            .sum();
        if sz > page_payload {
            return Err(BuildError::GroupTooLarge);
        }
        if used_bytes == usize::MAX || used_bytes + sz > page_payload {
            pages.push(Vec::new());
            used_bytes = 0;
        }
        pages.last_mut().unwrap().push(g);
        used_bytes += sz;
    }
    let level_count = dag
        .groups
        .iter()
        .filter(|g| g.is_root)
        .map(|g| g.level)
        .max()
        .unwrap_or(0)
        + 1;

    // Group-ref ids follow page order.
    let mut group_id = vec![NONE; dag.groups.len()];
    let mut refs: Vec<GpuGroupRef> = Vec::with_capacity(dag.groups.len());
    let mut group_page = vec![0u32; dag.groups.len()];

    // Assign every group its ref id first: a cluster stores the ref of the
    // group that PRODUCED it, which lives on a later (finer) page.
    for (pid, groups) in pages.iter().enumerate() {
        let mut first = 0usize;
        for &g in groups {
            group_id[g] = refs.len() as u32;
            group_page[g] = pid as u32;
            refs.push(GpuGroupRef::new(
                pid as u32,
                first as u32,
                dag.groups[g].clusters.len() as u32,
            ));
            first += dag.groups[g].clusters.len();
        }
    }
    // What a group's clusters were simplified from, once every group has its page.
    for (g, grp) in dag.groups.iter().enumerate() {
        let clusters = grp.clusters.iter().map(|&c| &dag.clusters[c as usize]);
        if clusters.clone().any(|c| c.producer == NONE) {
            continue;
        }
        let finer: std::collections::BTreeSet<u32> = clusters
            .clone()
            .map(|c| group_page[c.producer as usize])
            .collect();
        let least = clusters.map(|c| c.self_error).fold(f32::INFINITY, f32::min);
        let r = &mut refs[group_id[g] as usize];
        *r = r.simplified_from(least, finer);
    }
    // Page dependencies: a page may only be resident if the pages holding the
    // PARENTS of its clusters are (parents = clusters produced by the groups
    // whose members live here; they are members of their consumer groups).
    let mut deps: Vec<std::collections::BTreeSet<u32>> = vec![Default::default(); pages.len()];
    for (g, grp) in dag.groups.iter().enumerate() {
        for &p in &grp.produced {
            let consumer = dag.clusters[p as usize].consumer;
            if consumer != NONE && group_page[consumer as usize] != group_page[g] {
                deps[group_page[g] as usize].insert(group_page[consumer as usize]);
            }
        }
    }

    // ── hierarchy over groups ──────────────────────────────────────────────
    // Along a Morton curve through the boxes of each level's groups.
    let boxes: Vec<GpuNodeBox> = dag
        .groups
        .iter()
        .map(|g| GpuNodeBox::holding(g.clusters.iter().map(|&c| enc[c as usize].bounds.into())))
        .collect();
    let box_frame = morton_frame(boxes.iter().map(|b| b.center));
    let level_total = dag.groups.iter().map(|g| g.level + 1).max().unwrap_or(0);
    let mut levels: Vec<Vec<(u64, Item)>> = vec![Vec::new(); level_total as usize];
    for (g, grp) in dag.groups.iter().enumerate() {
        levels[grp.level as usize].push((
            morton3(boxes[g].center, box_frame),
            Item {
                child: NODE_LEAF_BIT | group_id[g],
                sphere: grp.sphere,
                err: grp.error,
                bounds: boxes[g],
            },
        ));
    }
    let levels: Vec<Vec<Item>> = levels
        .into_iter()
        .map(|mut l| {
            l.sort_by_key(|(m, it)| (*m, it.child));
            l.into_iter().map(|x| x.1).collect()
        })
        .collect();
    let nodes = build_hierarchy(&levels);

    // Pages that must be resident: everything in the top `resident_levels`.
    // Bounded by a page budget: take as many top levels as fit in
    // `MAX_ROOT_PAGES` (at most `resident_levels`); the root level alone must fit.
    let top = level_count - 1;
    let pages_for = |levels: u32| -> u32 {
        let min_resident = top.saturating_sub(levels - 1);
        dag.groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.level >= min_resident)
            .map(|(g, _)| group_page[g] + 1)
            .max()
            .unwrap_or(1)
    };
    let root_page_count = pages_for(1);
    if root_page_count > MAX_ROOT_PAGES {
        return Err(BuildError::RootTooLarge {
            pages: root_page_count,
        });
    }
    let mut root_page_count = root_page_count;
    for levels in 2..=opts.resident_levels.max(1).min(level_count) {
        let p = pages_for(levels);
        if p > MAX_ROOT_PAGES {
            break;
        }
        root_page_count = p;
    }

    // ── container ──────────────────────────────────────────────────────────
    let hierarchy_offset = align(
        std::mem::size_of::<VgeoHeader>() + std::mem::size_of::<VgeoMeta>(),
        16,
    );
    let group_refs_offset =
        hierarchy_offset + nodes.len() * std::mem::size_of::<GpuHierarchyNode>();
    let page_dir_offset = group_refs_offset + refs.len() * std::mem::size_of::<GpuGroupRef>();
    let page_deps_offset = align(
        page_dir_offset + pages.len() * std::mem::size_of::<PageDirEntry>(),
        4,
    );
    let mut deps_csr: Vec<u32> = Vec::with_capacity(pages.len() + 1);
    let mut deps_flat: Vec<u32> = Vec::new();
    for d in &deps {
        deps_csr.push(deps_flat.len() as u32);
        deps_flat.extend(d.iter().copied());
    }
    deps_csr.push(deps_flat.len() as u32);
    let deps_end = page_deps_offset + (deps_csr.len() + deps_flat.len()) * 4;
    let stored: Vec<(Vec<u8>, PageDirEntry)> = pages
        .par_iter()
        .enumerate()
        .map(|(pid, groups)| {
            // Page-local cluster order: groups in packing order, each group's
            // clusters contiguous (that is what a GpuGroupRef addresses).
            let mut members: Vec<usize> = Vec::new();
            for &g in groups {
                members.extend(dag.groups[g].clusters.iter().map(|&c| c as usize));
            }
            let n = members.len();
            let clusters_off = std::mem::size_of::<PageHeader>();
            let pos_off = clusters_off
                + n * (std::mem::size_of::<GpuCluster>() + std::mem::size_of::<GpuClusterBounds>());
            let attr_off = pos_off + members.iter().map(|&c| enc[c].pos.len()).sum::<usize>();
            let idx_off = attr_off + members.iter().map(|&c| enc[c].attr.len()).sum::<usize>();
            let end = idx_off + members.iter().map(|&c| enc[c].idx.len()).sum::<usize>();
            debug_assert!(end <= PAGE_BYTES as usize);

            let mut page = vec![0u8; PAGE_BYTES as usize];
            let hdr = PageHeader {
                magic: PAGE_MAGIC,
                version: FORMAT_VERSION,
                page_id: pid as u32,
                cluster_count: n as u32,
                clusters_offset: clusters_off as u32,
                position_stream_offset: pos_off as u32,
                attribute_stream_offset: attr_off as u32,
                index_stream_offset: idx_off as u32,
            };
            page[..clusters_off].copy_from_slice(bytes_of(&hdr));
            let (mut po, mut ao, mut io) = (pos_off, attr_off, idx_off);
            let (mut min_l, mut max_l) = (u32::MAX, 0u32);
            for (slot, &ci) in members.iter().enumerate() {
                let e = &enc[ci];
                let c = &dag.clusters[ci];
                let mut pos = e.pos.clone();
                pos[16..20].copy_from_slice(&(ao as u32).to_le_bytes());
                page[po..po + pos.len()].copy_from_slice(&pos);
                page[ao..ao + e.attr.len()].copy_from_slice(&e.attr);
                page[io..io + e.idx.len()].copy_from_slice(&e.idx);
                let mut flags = 0;
                if c.consumer != NONE && dag.groups[c.consumer as usize].is_root {
                    flags |= GpuCluster::FLAG_ROOT;
                }
                if c.leaf {
                    flags |= GpuCluster::FLAG_LEAF;
                }
                if !dag.vertex_part.is_empty() {
                    flags |= GpuCluster::FLAG_PARTS;
                }
                if skinned {
                    flags |= GpuCluster::FLAG_SKINNED;
                }
                if dag.vs.painted() {
                    flags |= GpuCluster::FLAG_COLORED;
                }
                flags |= match c.cells {
                    Some(cells) => GpuCluster::cell_flags(cells.size, cells.uv_density),
                    None => c.part << GpuCluster::PART_SHIFT,
                };
                let rec = GpuCluster {
                    sphere: c.sphere,
                    parent_sphere: c.parent_sphere,
                    cone: e.cone,
                    self_error: c.self_error,
                    parent_error: c.parent_error,
                    counts_material: GpuCluster::pack_counts(e.tris, e.verts, c.mat),
                    vertex_offset: po as u32,
                    index_offset: io as u32,
                    group_id: if c.producer == NONE {
                        NODE_INVALID
                    } else {
                        group_id[c.producer as usize]
                    },
                    flags,
                };
                let at = hdr.cluster_offset(slot as u32);
                page[at..at + 64].copy_from_slice(bytes_of(&rec));
                let at = hdr.bounds_offset(slot as u32);
                page[at..at + 28].copy_from_slice(bytes_of(&e.bounds));
                po += pos.len();
                ao += e.attr.len();
                io += e.idx.len();
                min_l = min_l.min(c.level);
                max_l = max_l.max(c.level);
            }
            let coded = helio_vg_codec::encode_page(&page);
            let entry = PageDirEntry {
                file_offset: 0,
                stored_bytes: coded.len() as u32,
                cluster_count: n as u32,
                levels: PageDirEntry::pack_levels(min_l, max_l),
            };
            (coded, entry)
        })
        .collect();

    let pages_offset = deps_end;
    let total = pages_offset + stored.iter().map(|(coded, _)| coded.len()).sum::<usize>();
    if total > u32::MAX as usize {
        return Err(BuildError::FileTooLarge);
    }
    let mut out = vec![0u8; pages_offset];
    out.reserve_exact(total - pages_offset);
    let mut dir: Vec<PageDirEntry> = Vec::with_capacity(stored.len());
    for (coded, entry) in stored {
        dir.push(PageDirEntry {
            file_offset: out.len() as u32,
            ..entry
        });
        out.extend_from_slice(&coded);
    }
    let cluster_total = dir.iter().map(|d| d.cluster_count).sum();

    let bounds = root_bounds(dag);
    let header = VgeoHeader {
        magic: VGEO_MAGIC,
        version: FORMAT_VERSION,
        content_id: opts.content_id,
        asset: GpuAssetHeader {
            root_node: 0,
            node_count: nodes.len() as u32,
            group_count: refs.len() as u32,
            page_count: pages.len() as u32,
            cluster_count: cluster_total,
            root_page_count,
            triangle_count: dag.source_tris as u32,
            flags: crate::COOK_REVISION << 16
                | if skinned {
                    GpuAssetHeader::FLAG_SKINNED
                } else {
                    0
                },
            bounds,
        },
        hierarchy_offset: hierarchy_offset as u32,
        group_refs_offset: group_refs_offset as u32,
        page_dir_offset: page_dir_offset as u32,
        pages_offset: pages_offset as u32,
    };
    let meta = VgeoMeta {
        origin: lat.origin,
        step: lat.step,
        attribute_stride: stored_stride(stride) as u32,
        lattice_bits: LATTICE_BITS,
        level_count,
        page_deps_offset: page_deps_offset as u32,
    };

    out[..VGEO_META_OFFSET].copy_from_slice(bytes_of(&header));
    out[VGEO_META_OFFSET..VGEO_META_OFFSET + 32].copy_from_slice(bytes_of(&meta));
    out[hierarchy_offset..group_refs_offset].copy_from_slice(bytemuck::cast_slice(&nodes));
    out[group_refs_offset..page_dir_offset].copy_from_slice(bytemuck::cast_slice(&refs));
    out[page_dir_offset..page_dir_offset + dir.len() * 16]
        .copy_from_slice(bytemuck::cast_slice(&dir));
    out[page_deps_offset..page_deps_offset + deps_csr.len() * 4]
        .copy_from_slice(bytemuck::cast_slice(&deps_csr));
    let fo = page_deps_offset + deps_csr.len() * 4;
    out[fo..fo + deps_flat.len() * 4].copy_from_slice(bytemuck::cast_slice(&deps_flat));
    Ok(out)
}

/// Bounding sphere of the roots (zero for an empty DAG).
fn root_bounds(dag: &Dag) -> [f32; 4] {
    dag.clusters
        .iter()
        .filter(|c| c.parent_error.is_infinite())
        .map(|c| c.sphere)
        .reduce(crate::math::sphere_union)
        .unwrap_or([0.0; 4])
}
