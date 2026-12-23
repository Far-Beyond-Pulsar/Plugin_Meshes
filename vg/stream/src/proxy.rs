//! Proxy triangle meshes: one uniform cut of an asset's cluster DAG, expanded
//! to plain triangles, for what cannot read clusters (a BLAS of the scene's
//! TLAS, a mesh's classic stand-in).
//!
//! * [`build_proxy`] is pure CPU. It reads the asset through [`VgeoSource`]
//!   (the root pages for the bounding radius, then every page once) and selects
//!   the clusters with `self_error <= E < parent_error` for its error bound `E`.
//!   Builder invariants (`parent >= self`, strict order along a path) make this
//!   a consistent DAG cut: every leaf-to-root path contributes exactly one
//!   cluster, so there are no cracks or double coverage between clusters of
//!   different depth. Positions are expanded with the same lattice decode the
//!   GPU uses (`origin + q * step`, [`helio_vg_format::testing::dequantize`]).
//! * [`ProxyCache`] runs builds on background threads (never the render
//!   thread), keeps finished builds under a byte budget, and evicts the least
//!   recently used entries that are not in active use.
//!
//! The cut is *uniform*, so its error is bounded in object space, not per
//! pixel, and the bound is authoritative: no triangle cap coarsens it. What it
//! costs is the caller's to budget and to report. [`ProxyOptions::vertices`]
//! says what each vertex carries besides its position: nothing, its uv0 (the
//! attribute stream's, decoded from f16, so alpha-tested materials can be
//! tested at a hit), or its whole attribute record (normal, tangent, both uvs:
//! what a classic draw of the cut needs). Vertices weld on lattice coordinate
//! and on what they carry, so UV and normal seams stay apart.

use crate::source::VgeoSource;
use helio_vg_format::testing::dequantize;
use helio_vg_format::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

/// What each proxy vertex carries besides its position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyVertexData {
    /// Positions only.
    Positions,
    /// Its uv0, in [`ProxyBuild::uvs`].
    Uv0,
    /// Its uv0, and its whole attribute record in [`ProxyBuild::records`].
    Records,
}

/// Controls of [`build_proxy`].
#[derive(Clone, Copy, Debug)]
pub struct ProxyOptions {
    /// Error bound of the cut, as a fraction of the asset's bounding radius.
    pub relative_error: f32,
    /// Error bound of the cut at most, in the asset's units, where
    /// [`Self::relative_error`] allows more (a large asset).
    /// `f32::INFINITY`: no such limit.
    pub largest_error: f32,
    /// What each vertex carries besides its position.
    pub vertices: ProxyVertexData,
}

impl ProxyOptions {
    /// The default error bound, as a fraction of the asset's
    /// bounding radius: 1 cm on a statue 2 m across, 10 cm on a building
    /// 20 m across. GI probes are 0.5 m apart at the finest and integrate
    /// whole hemispheres; a ray-traced shadow of a surface displaced this
    /// little stays on it. A coarser bound shows as light leaking through
    /// thin walls and creases; a finer one only costs memory. A project and
    /// each mesh asset may set their own (the meshes' virtual-geometry
    /// settings). It says nothing about a large asset: 1 % of a terrain tile
    /// is metres, more than its hills are high, so
    /// [`Self::DEFAULT_LARGEST_ERROR`] holds there.
    pub const DEFAULT_RELATIVE_ERROR: f32 = 0.01;

    /// The default limit of a cut's error in metres. What is seen of an error
    /// is its size, not its share of the asset: 2 cm shift a shadow's edge by
    /// about two pixels at 10 m (1440 rows, 60 degrees). Assets of up to 2 m
    /// radius stay under it at [`Self::DEFAULT_RELATIVE_ERROR`].
    pub const DEFAULT_LARGEST_ERROR: f32 = 0.02;

    fn within(relative_error: f32, vertices: ProxyVertexData) -> Self {
        Self { relative_error, largest_error: f32::INFINITY, vertices }
    }

    /// The same cut, never more than `error` (the asset's units) off.
    pub fn at_most(self, error: f32) -> Self {
        Self { largest_error: error.max(f32::MIN_POSITIVE), ..self }
    }

    /// One proxy per asset for a scene's TLAS, at most `relative_error` of
    /// the asset's bounding radius off its surface, each vertex with its uv0
    /// (rays alpha-test cut-out materials on it). Its size is what the bound
    /// costs: a tracer budgets proxies scene-wide and reports what does not
    /// fit; it never coarsens one.
    pub fn trace(relative_error: f32) -> Self {
        Self::within(relative_error, ProxyVertexData::Uv0)
    }

    /// A mesh's classic stand-in for its virtual geometry: one cut at most
    /// `relative_error` of the asset's bounding radius off its surface, each
    /// vertex with its attribute record (what a classic draw shades with).
    pub fn fallback(relative_error: f32) -> Self {
        Self::within(relative_error, ProxyVertexData::Records)
    }
}

/// A proxy in CPU memory.
#[derive(Clone, Debug)]
pub struct ProxyBuild {
    /// Object-space error the cut was made at (units of `GpuCluster::self_error`).
    pub error: f32,
    /// How far off the asset's surface it really is: the largest
    /// `GpuCluster::self_error` in it, at most [`Self::error`]. Zero for flat
    /// ground, however few triangles it kept.
    pub surface_error: f32,
    pub positions: Vec<[f32; 3]>,
    /// Per vertex, uv0 ([`ProxyVertexData::Uv0`] or
    /// [`ProxyVertexData::Records`]; else empty).
    pub uvs: Vec<[f32; 2]>,
    /// Per vertex, its attribute record as the asset stores it
    /// ([`ProxyVertexData::Records`]; else empty); decode with
    /// `helio_vg_format::VertexAttr::decode`.
    pub records: Vec<[u8; ATTR_STRIDE as usize]>,
    pub indices: Vec<u32>,
    /// The triangles by material section, in order: `indices` holds each
    /// section's triangles together (`GpuCluster::material_slot` of their
    /// clusters), so a tracer gives each section its material as a BLAS
    /// segment.
    pub sections: Vec<ProxySection>,
    /// Triangles of the original asset (finest cut in the file).
    pub source_triangles: u32,
    /// The bounding radius the relative error bound is taken of (the root
    /// cut's).
    pub radius: f32,
}

/// A material section of a proxy: the asset's material slot (its mesh's
/// section ordinal, `GpuCluster::material_slot`) and its triangles' range of
/// [`ProxyBuild::indices`] (first index, index count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProxySection {
    pub material: u32,
    pub first_index: u32,
    pub index_count: u32,
}

impl ProxyBuild {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Bytes of its vertices, what they carry and its indices.
    pub fn bytes(&self) -> usize {
        self.positions.len() * 12
            + self.uvs.len() * 8
            + self.records.len() * ATTR_STRIDE as usize
            + self.indices.len() * 4
    }
}

fn largest_finite_parent_error(nodes: &[GpuHierarchyNode]) -> f32 {
    let mut m = 0.0f32;
    for n in nodes {
        for i in 0..NODE_FANOUT {
            if n.children[i] != NODE_INVALID && n.max_parent_error[i].is_finite() {
                m = m.max(n.max_parent_error[i]);
            }
        }
    }
    m
}

/// Bounding radius of an asset: of its root cut's vertices (the root cut
/// covers the whole asset and lives in the small, always-resident root
/// pages; the hierarchy's spheres nest loosely, several times too big).
fn root_cut_radius(source: &dyn VgeoSource, quant: &GpuAssetQuant) -> Result<f32, String> {
    let mut points = Vec::new();
    for page_id in source.root_pages() {
        let bytes = source.read_page(page_id)?;
        let ph: PageHeader = bytes
            .get(..std::mem::size_of::<PageHeader>())
            .map(bytemuck::pod_read_unaligned)
            .ok_or_else(|| format!("proxy: page {page_id} truncated"))?;
        for local in 0..ph.cluster_count {
            let co =
                ph.clusters_offset as usize + local as usize * std::mem::size_of::<GpuCluster>();
            let c: GpuCluster = bytes
                .get(co..co + std::mem::size_of::<GpuCluster>())
                .map(bytemuck::pod_read_unaligned)
                .ok_or_else(|| format!("proxy: page {page_id} cluster {local} out of range"))?;
            if c.flags & GpuCluster::FLAG_ROOT != 0 {
                points.extend(decode_cluster(&bytes, &c, quant, ProxyVertexData::Positions)?.positions);
            }
        }
    }
    Ok(bounding_sphere(&points)[3])
}

/// Build the proxy of one asset. Reads every page once; run it on a worker
/// thread. `cancel` (when set) aborts early with an error.
pub fn build_proxy(
    source: &dyn VgeoSource,
    opts: &ProxyOptions,
    cancel: Option<&AtomicBool>,
) -> Result<ProxyBuild, String> {
    let header = source.header();
    let quant = source.quant();
    let nodes = source.hierarchy()?;
    let radius = root_cut_radius(source, &quant)?;
    // Just above the root's error at most: the root cut (roots' parents are
    // infinite), which is the one cut of an asset with a single level.
    let top = largest_finite_parent_error(&nodes) * 1.0001;
    let error = (opts.relative_error.max(f32::MIN_POSITIVE) * radius)
        .min(opts.largest_error)
        .min(top);

    let mut surface_error = 0.0f32;
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut records = Vec::new();
    // Triangles by material section.
    let mut by_material: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    // Lattice coordinate and what the vertex carries (zero without it) to
    // vertex.
    let mut weld: HashMap<([u32; 3], [u8; ATTR_STRIDE as usize]), u32> = HashMap::new();
    let mut source_triangles = 0u32;

    for page_id in 0..header.asset.page_count {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err("proxy: cancelled".into());
        }
        let bytes = source.read_page(page_id)?;
        let ph_size = std::mem::size_of::<PageHeader>();
        if bytes.len() < ph_size {
            return Err(format!("proxy: page {page_id} truncated"));
        }
        let ph: PageHeader = bytemuck::pod_read_unaligned(&bytes[..ph_size]);
        if ph.magic != PAGE_MAGIC {
            return Err(format!("proxy: page {page_id} bad magic"));
        }
        for local in 0..ph.cluster_count {
            let co =
                ph.clusters_offset as usize + local as usize * std::mem::size_of::<GpuCluster>();
            let c: GpuCluster = bytes
                .get(co..co + std::mem::size_of::<GpuCluster>())
                .map(bytemuck::pod_read_unaligned)
                .ok_or_else(|| format!("proxy: page {page_id} cluster {local} out of range"))?;
            if c.flags & GpuCluster::FLAG_LEAF != 0 {
                source_triangles += c.tri_count();
            }
            if !(c.self_error <= error && error < c.parent_error) {
                continue;
            }
            surface_error = surface_error.max(c.self_error);
            let d = decode_cluster(&bytes, &c, &quant, opts.vertices)?;
            // Shared vertices decode bit-identically across clusters
            // (asset-global lattice); a seam's two sides differ in what they
            // carry and stay apart.
            let mut map = [0u32; 128];
            for (v, (p, q)) in d.positions.iter().zip(&d.lattice).enumerate() {
                let record = d.records.get(v).copied().unwrap_or_default();
                let next = positions.len() as u32;
                let id = *weld.entry((*q, record)).or_insert(next);
                if id == next {
                    positions.push(*p);
                    match opts.vertices {
                        ProxyVertexData::Positions => {}
                        ProxyVertexData::Uv0 => uvs.push(uv0(&record)),
                        ProxyVertexData::Records => {
                            uvs.push(uv0(&record));
                            records.push(record);
                        }
                    }
                }
                map[v] = id;
            }
            by_material
                .entry(c.material_slot())
                .or_default()
                .extend(d.tris.iter().flatten().map(|&i| map[i as usize]));
        }
    }

    let mut indices = Vec::with_capacity(by_material.values().map(Vec::len).sum());
    let mut sections = Vec::with_capacity(by_material.len());
    for (material, triangles) in by_material {
        if triangles.is_empty() {
            continue;
        }
        sections.push(ProxySection {
            material,
            first_index: indices.len() as u32,
            index_count: triangles.len() as u32,
        });
        indices.extend(triangles);
    }
    if indices.is_empty() {
        return Err("proxy: the cut is empty".into());
    }
    Ok(ProxyBuild {
        error,
        surface_error,
        positions,
        uvs,
        records,
        indices,
        sections,
        source_triangles,
        radius,
    })
}

// ── What the cuts of an asset cost ───────────────────────────────────────────

/// Steps of a [`CutTable`] coarser than [`CutTable::REFERENCE`].
const COARSER_STEPS: usize = 6;
/// All steps of a [`CutTable`]: the finest is under 0.1 mm on an asset of
/// 500 m radius.
const CUT_STEPS: usize = 30;

/// One counted cut of a [`CutTable`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CutStep {
    triangles: u32,
    /// The largest `self_error` of its clusters: how far it really is off.
    surface_error: f32,
    /// Its surface area; zero where not measured ([`CutTable::area_at`]).
    area: f32,
}

/// What the cuts of an asset hold, by their error, so which one to keep can
/// be decided without making any: triangles, how far off the surface, how
/// much of the surface is left. Counted at fixed steps, a third of a power of
/// five apart, so one of them is 1 % of the radius and another 5 %.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CutTable {
    /// The asset's bounding radius (its root cut's).
    pub radius: f32,
    /// Triangles of the original asset.
    pub source_triangles: u32,
    /// Coarsest first.
    steps: [CutStep; CUT_STEPS],
}

impl CutTable {
    /// The step the others are counted from, as a share of the radius.
    pub const REFERENCE: f32 = ProxyOptions::DEFAULT_RELATIVE_ERROR;

    /// The factor between the errors of two neighbouring steps: 5^(1/3).
    pub const RATIO: f32 = 1.709_976;

    /// The steps' errors as shares of the radius.
    const SHARES: [f32; CUT_STEPS] = {
        // Coarsest first: REFERENCE * RATIO^COARSER_STEPS = 0.01 * 5^2.
        let mut shares = [0.25; CUT_STEPS];
        let mut step = 1;
        while step < CUT_STEPS {
            shares[step] = shares[step - 1] / Self::RATIO;
            step += 1;
        }
        shares
    };

    fn step_error(&self, step: usize) -> f32 {
        self.radius * Self::SHARES[step]
    }

    /// The coarsest step at most `error` off, but for rounding.
    fn step_within(&self, error: f32) -> Option<usize> {
        (0..CUT_STEPS).find(|&step| self.step_error(step) <= error * 1.0001)
    }

    /// Triangles of the cut at `error`, at most: those of the counted cut
    /// next finer.
    pub fn triangles_at(&self, error: f32) -> u32 {
        self.step_within(error)
            .map_or(self.source_triangles, |step| self.steps[step].triangles)
    }

    /// How far off the surface the cut at `error` is, at most.
    pub fn surface_error_at(&self, error: f32) -> f32 {
        // The counted cut next coarser, or the one at `error` itself.
        (0..CUT_STEPS)
            .rev()
            .find(|&step| self.step_error(step) * 1.0001 >= error)
            .map_or(error, |step| self.steps[step].surface_error.min(error))
    }

    /// Surface area of the cut at `error`: of the counted cut next finer.
    /// `None` for one much finer than [`Self::REFERENCE`], which keeps its
    /// whole surface.
    pub fn area_at(&self, error: f32) -> Option<f32> {
        self.step_within(error)
            .map(|step| self.steps[step].area)
            .filter(|&area| area > 0.0)
    }

    /// The coarsest error up to `most` whose cut keeps at least `share` of
    /// the surface area the cut at `reference` has; `reference` itself where
    /// none coarser does. A simplified cluster can be close to the surface
    /// and still have lost leaves or slats, which the error does not see.
    pub fn coarsest_keeping(&self, reference: f32, most: f32, share: f32) -> f32 {
        let Some(area) = self.area_at(reference) else {
            return reference;
        };
        (0..CUT_STEPS)
            .take_while(|&step| self.step_error(step) > reference * 1.0001)
            .filter(|&step| self.step_error(step) <= most * 1.0001)
            // A cut coarser still may keep more by chance: all from the
            // reference to it must hold.
            .fold(None, |kept: Option<usize>, step| {
                if self.steps[step].area >= share * area {
                    kept.or(Some(step))
                } else {
                    None
                }
            })
            .map_or(reference, |step| self.step_error(step))
    }
}

/// Measure the cuts of one asset ([`CutTable`]). Reads every page once and
/// decodes only the clusters of cuts near [`CutTable::REFERENCE`] or coarser;
/// run it on a worker thread and keep the result.
pub fn measure_cuts(
    source: &dyn VgeoSource,
    cancel: Option<&AtomicBool>,
) -> Result<CutTable, String> {
    let header = source.header();
    let quant = source.quant();
    let mut table = CutTable {
        radius: root_cut_radius(source, &quant)?,
        ..CutTable::default()
    };
    // The coarser steps, the reference and two finer ones.
    let measured = COARSER_STEPS + 3;
    // As `build_proxy`: no cut is coarser than the root's.
    let top = largest_finite_parent_error(&source.hierarchy()?) * 1.0001;
    let errors: [f32; CUT_STEPS] = std::array::from_fn(|step| table.step_error(step).min(top));
    let mut areas = [0.0f64; CUT_STEPS];
    for page_id in 0..header.asset.page_count {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err("proxy: cancelled".into());
        }
        let bytes = source.read_page(page_id)?;
        let ph: PageHeader = bytes
            .get(..std::mem::size_of::<PageHeader>())
            .map(bytemuck::pod_read_unaligned)
            .ok_or_else(|| format!("proxy: page {page_id} truncated"))?;
        if ph.magic != PAGE_MAGIC {
            return Err(format!("proxy: page {page_id} bad magic"));
        }
        for local in 0..ph.cluster_count {
            let co =
                ph.clusters_offset as usize + local as usize * std::mem::size_of::<GpuCluster>();
            let c: GpuCluster = bytes
                .get(co..co + std::mem::size_of::<GpuCluster>())
                .map(bytemuck::pod_read_unaligned)
                .ok_or_else(|| format!("proxy: page {page_id} cluster {local} out of range"))?;
            if c.flags & GpuCluster::FLAG_LEAF != 0 {
                table.source_triangles += c.tri_count();
            }
            let mut area = None;
            for (step, &error) in errors.iter().enumerate() {
                if !(c.self_error <= error && error < c.parent_error) {
                    continue;
                }
                let counted = &mut table.steps[step];
                counted.triangles += c.tri_count();
                counted.surface_error = counted.surface_error.max(c.self_error);
                if step < measured {
                    if area.is_none() {
                        let d = decode_cluster(&bytes, &c, &quant, ProxyVertexData::Positions)?;
                        area = Some(surface_area(&d));
                    }
                    areas[step] += area.unwrap_or_default();
                }
            }
        }
    }
    for (step, area) in table.steps.iter_mut().zip(areas) {
        step.area = area as f32;
    }
    Ok(table)
}

fn surface_area(cluster: &Decoded) -> f64 {
    cluster
        .tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| cluster.positions[i as usize].map(f64::from));
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
        })
        .sum()
}

fn bounding_sphere(points: &[[f32; 3]]) -> [f32; 4] {
    if points.is_empty() {
        return [0.0; 4];
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in points {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let c = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let r2 = points
        .iter()
        .map(|p| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2))
        .fold(0.0, f32::max);
    [c[0], c[1], c[2], r2.sqrt()]
}

/// One cluster, decoded.
struct Decoded {
    positions: Vec<[f32; 3]>,
    lattice: Vec<[u32; 3]>,
    /// The attribute records as stored, when asked for: the uv0 alone (the
    /// rest zero) for [`ProxyVertexData::Uv0`], whole for
    /// [`ProxyVertexData::Records`].
    records: Vec<[u8; ATTR_STRIDE as usize]>,
    tris: Vec<[u8; 3]>,
}

/// The uv0 of an attribute record (`helio_vg_format::VertexAttr`).
fn uv0(record: &[u8; ATTR_STRIDE as usize]) -> [f32; 2] {
    VertexAttr::decode(record).map_or([0.0; 2], |a| a.uv0)
}

/// CPU decode of one cluster's positions (lattice + dequantized), its
/// attribute records (`vertices`; the [`ATTR_STRIDE`] record stream starts
/// at the position block's word 4) and indices; the mirror of
/// `vg_decode.wgsl` / `vg_alpha_uv.wgsl` / `VgeoReader::decode_cluster`.
fn decode_cluster(
    page: &[u8],
    c: &GpuCluster,
    quant: &GpuAssetQuant,
    vertices: ProxyVertexData,
) -> Result<Decoded, String> {
    let (nv, nt) = (c.vert_count() as usize, c.tri_count() as usize);
    let po = c.vertex_offset as usize;
    let word = |k: usize| -> Result<u32, String> {
        page.get(po + k * 4..po + k * 4 + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .ok_or_else(|| "proxy: position block out of range".to_string())
    };
    let anchor = [word(0)?, word(1)?, word(2)?];
    let packed = word(3)?;
    let bits = [packed & 0xff, (packed >> 8) & 0xff, (packed >> 16) & 0xff];
    let per_vert = (bits[0] + bits[1] + bits[2]) as usize;
    let total_words = (per_vert * nv).div_ceil(32);
    let mut stream = Vec::with_capacity(total_words + 1);
    for i in 0..total_words {
        stream.push(word(POS_BLOCK_HEADER_WORDS + i)?);
    }
    stream.push(0);
    let get = |bitpos: usize, n: u32| -> u32 {
        if n == 0 {
            return 0;
        }
        let (wi, o) = (bitpos / 32, (bitpos % 32) as u32);
        let mut v = stream[wi] >> o;
        if o + n > 32 {
            v |= stream[wi + 1] << (32 - o);
        }
        if n < 32 {
            v &= (1 << n) - 1;
        }
        v
    };
    let mut positions = Vec::with_capacity(nv);
    let mut lattice = Vec::with_capacity(nv);
    let mut bitpos = 0usize;
    for _ in 0..nv {
        let mut q = [0u32; 3];
        for a in 0..3 {
            q[a] = anchor[a] + get(bitpos, bits[a]);
            bitpos += bits[a] as usize;
        }
        lattice.push(q);
        positions.push(dequantize(q, quant));
    }
    let io = c.index_offset as usize;
    let raw = page
        .get(io..io + nt * 3)
        .ok_or_else(|| "proxy: index stream out of range".to_string())?;
    let tris: Vec<[u8; 3]> = raw.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    if tris.iter().flatten().any(|&i| i as usize >= nv) {
        return Err("proxy: triangle index out of range".into());
    }
    let mut records = Vec::new();
    if vertices != ProxyVertexData::Positions {
        let attributes = word(4)? as usize;
        let stride = ATTR_STRIDE as usize;
        for v in 0..nv {
            let at = attributes + v * stride;
            let bytes = page
                .get(at..at + stride)
                .ok_or_else(|| "proxy: attribute stream out of range".to_string())?;
            let mut record = [0u8; ATTR_STRIDE as usize];
            match vertices {
                // The uv0 alone (bytes 8..12 of a `VertexAttr` record), so
                // vertices still weld across normal seams.
                ProxyVertexData::Uv0 => record[8..12].copy_from_slice(&bytes[8..12]),
                _ => record.copy_from_slice(bytes),
            }
            records.push(record);
        }
    }
    Ok(Decoded {
        positions,
        lattice,
        records,
        tris,
    })
}

// ── Cache ────────────────────────────────────────────────────────────────────

/// State of one asset in a [`ProxyCache`].
#[derive(Clone)]
pub enum ProxyState {
    /// A worker is building it.
    Building,
    /// Finished; CPU data available until the owner takes it with
    /// [`ProxyCache::take_ready`] (after upload the cache only tracks bytes).
    Ready,
    /// Build failed or the result did not fit the budget.
    Failed(String),
}

struct Entry {
    state: ProxyState,
    bytes: usize,
    last_used: u64,
    pinned_until: u64,
}

/// Counters of a [`ProxyCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProxyCacheStats {
    pub jobs_started: u64,
    pub jobs_finished: u64,
    pub jobs_failed: u64,
    pub in_flight: u32,
    pub entries: u32,
    pub bytes: u64,
    pub budget_bytes: u64,
    pub evictions: u64,
    pub rejected_over_budget: u64,
}

/// Background proxy builder with a memory budget. All methods are cheap and
/// non-blocking; the heavy work runs on spawned threads.
pub struct ProxyCache {
    budget_bytes: usize,
    max_jobs: usize,
    options: ProxyOptions,
    entries: HashMap<u64, Entry>,
    queued: Vec<(u64, Arc<dyn VgeoSource>)>,
    tx: mpsc::Sender<(u64, Result<ProxyBuild, String>)>,
    rx: std::sync::Mutex<mpsc::Receiver<(u64, Result<ProxyBuild, String>)>>,
    cancel: Arc<AtomicBool>,
    in_flight: usize,
    ready: Vec<(u64, Arc<ProxyBuild>)>,
    stats: ProxyCacheStats,
}

impl ProxyCache {
    pub fn new(budget_bytes: usize, options: ProxyOptions) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            budget_bytes,
            max_jobs: 2,
            options,
            entries: HashMap::new(),
            queued: Vec::new(),
            tx,
            rx: std::sync::Mutex::new(rx),
            cancel: Arc::new(AtomicBool::new(false)),
            in_flight: 0,
            ready: Vec::new(),
            stats: ProxyCacheStats {
                budget_bytes: budget_bytes as u64,
                ..Default::default()
            },
        }
    }

    pub fn set_budget(&mut self, budget_bytes: usize) {
        self.budget_bytes = budget_bytes;
        self.stats.budget_bytes = budget_bytes as u64;
    }

    pub fn state(&self, key: u64) -> Option<&ProxyState> {
        self.entries.get(&key).map(|e| &e.state)
    }

    /// Ask for `key`'s proxies. A no-op when it is known (building, ready or
    /// failed). Failed entries are not retried until [`Self::forget`].
    pub fn request(&mut self, key: u64, source: Arc<dyn VgeoSource>, frame: u64) {
        if let Some(e) = self.entries.get_mut(&key) {
            e.last_used = frame;
            return;
        }
        self.entries.insert(
            key,
            Entry {
                state: ProxyState::Building,
                bytes: 0,
                last_used: frame,
                pinned_until: 0,
            },
        );
        self.queued.push((key, source));
    }

    /// Mark `key` as used this frame (LRU) and protect it from eviction for
    /// `hold` more frames.
    pub fn touch(&mut self, key: u64, frame: u64, hold: u64) {
        if let Some(e) = self.entries.get_mut(&key) {
            e.last_used = frame;
            e.pinned_until = e.pinned_until.max(frame + hold);
        }
    }

    pub fn forget(&mut self, key: u64) {
        self.entries.remove(&key);
        self.queued.retain(|(k, _)| *k != key);
        self.ready.retain(|(k, _)| *k != key);
    }

    /// Start queued jobs (up to the concurrency limit), collect finished ones
    /// and enforce the budget. Returns the keys evicted this call (the owner
    /// must drop its GPU copies).
    pub fn poll(&mut self, frame: u64) -> Vec<u64> {
        while self.in_flight < self.max_jobs && !self.queued.is_empty() {
            let (key, source) = self.queued.remove(0);
            let tx = self.tx.clone();
            let opts = self.options;
            let cancel = self.cancel.clone();
            self.in_flight += 1;
            self.stats.jobs_started += 1;
            helio_tasks::submit(
                helio_tasks::JobSpec::new("Build a virtual geometry proxy").owner("meshes"),
                move |_| {
                    let r = build_proxy(source.as_ref(), &opts, Some(&cancel));
                    let _ = tx.send((key, r));
                },
            );
        }
        loop {
            let received = self.rx.lock().unwrap_or_else(|p| p.into_inner()).try_recv();
            let Ok((key, result)) = received else { break };
            self.in_flight = self.in_flight.saturating_sub(1);
            self.stats.jobs_finished += 1;
            let Some(e) = self.entries.get_mut(&key) else {
                continue;
            };
            match result {
                Ok(build) => {
                    let bytes = build.bytes();
                    if bytes > self.budget_bytes {
                        self.stats.rejected_over_budget += 1;
                        self.stats.jobs_failed += 1;
                        e.state = ProxyState::Failed(format!(
                            "proxy needs {bytes} bytes, over the {} byte budget",
                            self.budget_bytes
                        ));
                    } else {
                        e.bytes = bytes;
                        e.state = ProxyState::Ready;
                        e.last_used = e.last_used.max(frame);
                        self.ready.push((key, Arc::new(build)));
                    }
                }
                Err(message) => {
                    self.stats.jobs_failed += 1;
                    e.state = ProxyState::Failed(message);
                }
            }
        }
        // Evict least recently used, unprotected, finished entries until the
        // accounted bytes fit. Entries still protected stay (the budget is
        // soft for the working set; new builds over budget are rejected above).
        let mut evicted = Vec::new();
        let mut total: usize = self.entries.values().map(|e| e.bytes).sum();
        while total > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| {
                    matches!(e.state, ProxyState::Ready) && e.pinned_until < frame && e.bytes > 0
                })
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            let Some(k) = victim else { break };
            let e = self.entries.remove(&k).unwrap();
            total -= e.bytes;
            self.ready.retain(|(key, _)| *key != k);
            self.stats.evictions += 1;
            evicted.push(k);
        }
        self.stats.in_flight = self.in_flight as u32;
        self.stats.entries = self.entries.len() as u32;
        self.stats.bytes = total as u64;
        evicted
    }

    /// Finished builds not yet taken (each is returned once).
    pub fn take_ready(&mut self) -> Vec<(u64, Arc<ProxyBuild>)> {
        std::mem::take(&mut self.ready)
    }

    pub fn stats(&self) -> ProxyCacheStats {
        self.stats
    }
}

impl Drop for ProxyCache {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Cache key of an asset: its content id words mixed to one `u64`.
pub fn proxy_key(content: [u64; 2]) -> u64 {
    let mut z = content[0] ^ content[1].rotate_left(29) ^ 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
