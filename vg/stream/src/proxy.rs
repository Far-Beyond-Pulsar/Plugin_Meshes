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
        Self {
            relative_error,
            largest_error: f32::INFINITY,
            vertices,
        }
    }

    /// The same cut, never more than `error` (the asset's units) off.
    pub fn at_most(self, error: f32) -> Self {
        Self {
            largest_error: error.max(f32::MIN_POSITIVE),
            ..self
        }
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
    /// Per vertex, its colour's word (`helio_vg_format::pack_color`), where `records`
    /// has one and the asset is painted; else empty.
    pub colors: Vec<u32>,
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
            + self.colors.len() * 4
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

/// Bounding sphere of an asset: of its root cut's vertices (the root cut
/// covers the whole asset and lives in the small, always-resident root
/// pages; the hierarchy's spheres nest loosely, several times too big).
fn root_cut_sphere(source: &dyn VgeoSource, quant: &GpuAssetQuant) -> Result<[f32; 4], String> {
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
                points.extend(
                    decode_cluster(&bytes, &c, quant, ProxyVertexData::Positions)?.positions,
                );
            }
        }
    }
    Ok(bounding_sphere(&points))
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
    let radius = root_cut_sphere(source, &quant)?[3];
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
    let mut colors = Vec::new();
    // Triangles by material section.
    let mut by_material: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    // Lattice coordinate and what the vertex carries (zero without it) to
    // vertex.
    let mut weld: HashMap<([u32; 3], [u8; ATTR_STRIDE as usize], Option<u32>), u32> =
        HashMap::new();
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
            let mut map = vec![0u32; d.positions.len()];
            for (v, (p, q)) in d.positions.iter().zip(&d.lattice).enumerate() {
                let record = d.records.get(v).copied().unwrap_or_default();
                let color = d.colors.get(v).copied();
                let next = positions.len() as u32;
                let id = *weld.entry((*q, record, color)).or_insert(next);
                if id == next {
                    positions.push(*p);
                    match opts.vertices {
                        ProxyVertexData::Positions => {}
                        ProxyVertexData::Uv0 => uvs.push(uv0(&record)),
                        ProxyVertexData::Records => {
                            uvs.push(uv0(&record));
                            records.push(record);
                            colors.extend(color);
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
        colors,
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
/// The steps whose [`CutStep::cover`] is measured: down to about 0.1 % of the radius.
const COVERED_STEPS: usize = COARSER_STEPS + 5;

/// One counted cut of a [`CutTable`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CutStep {
    triangles: u32,
    /// The largest `self_error` of its clusters: how far it really is off.
    surface_error: f32,
    /// Its surface area; zero where not measured ([`CutTable::area_at`]).
    area: f32,
    /// What its silhouettes cover, as a share of the original's ([`Silhouettes`]); zero past
    /// [`COVERED_STEPS`].
    cover: f32,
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

    /// `error`, or where its cut (the counted one next finer) covers less than
    /// `share` of what the original does, the coarsest finer step that covers
    /// it; the finest measured one where none does. Thin stems simplified
    /// within the error can still be gone. Area does not tell them from a
    /// rock whose fine roughness was smoothed, which covers all it did.
    pub fn error_covering(&self, error: f32, share: f32) -> f32 {
        let Some(first) = self.step_within(error).filter(|&step| step < COVERED_STEPS) else {
            return error;
        };
        let step = (first..COVERED_STEPS)
            .find(|&step| self.steps[step].cover >= share)
            .unwrap_or(COVERED_STEPS - 1);
        if step == first {
            error
        } else {
            self.step_error(step)
        }
    }
}

/// What several cuts of an asset cover, seen from three sides: per pixel of
/// each view, a bit for every cut that has something there.
struct Silhouettes {
    origin: [f32; 3],
    pixels_per_unit: f32,
    views: [Vec<u16>; 3],
}

impl Silhouettes {
    /// Pixels along a side: one is half the reference error, so what the
    /// error allows to move does not matter and what is lost does.
    const SIDE: usize = 512;

    /// Views of what `sphere` holds, with a margin for coarse cuts.
    fn new(sphere: [f32; 4]) -> Self {
        let half = 1.2 * sphere[3].max(f32::MIN_POSITIVE);
        Self {
            origin: std::array::from_fn(|a| sphere[a] - half),
            pixels_per_unit: Self::SIDE as f32 / (2.0 * half),
            views: std::array::from_fn(|_| vec![0; Self::SIDE * Self::SIDE]),
        }
    }

    /// Draw a triangle for the cuts of `bits`.
    fn add(&mut self, corners: [[f32; 3]; 3], bits: u16) {
        let at = corners.map(|p| -> [f32; 3] {
            // Pixel centres are at whole numbers.
            std::array::from_fn(|a| (p[a] - self.origin[a]) * self.pixels_per_unit - 0.5)
        });
        for (axis, view) in self.views.iter_mut().enumerate() {
            let [a, b, c] = at.map(|p| [p[(axis + 1) % 3], p[(axis + 2) % 3]]);
            let range = |k: usize| {
                let first = a[k].min(b[k]).min(c[k]).ceil().max(0.0);
                let last = a[k]
                    .max(b[k])
                    .max(c[k])
                    .floor()
                    .min((Self::SIDE - 1) as f32);
                (first <= last).then_some(first as usize..=last as usize)
            };
            let (Some(columns), Some(rows)) = (range(0), range(1)) else {
                continue;
            };
            let side = |p: [f32; 2], q: [f32; 2], x: f32, y: f32| {
                (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
            };
            if side(a, b, c[0], c[1]) == 0.0 {
                continue;
            }
            for row in rows {
                for column in columns.clone() {
                    let (x, y) = (column as f32, row as f32);
                    let sides = [side(a, b, x, y), side(b, c, x, y), side(c, a, x, y)];
                    if sides.iter().all(|&s| s >= 0.0) || sides.iter().all(|&s| s <= 0.0) {
                        view[row * Self::SIDE + column] |= bits;
                    }
                }
            }
        }
    }

    /// Pixels the cut of `bit` covers, all views together.
    fn covered(&self, bit: u16) -> usize {
        self.views
            .iter()
            .flatten()
            .filter(|&&pixel| pixel & bit != 0)
            .count()
    }
}

/// Measure the cuts of one asset ([`CutTable`]). Reads every page once and
/// decodes the original's clusters and those of cuts near
/// [`CutTable::REFERENCE`] or coarser; run it on a worker thread and keep the
/// result.
pub fn measure_cuts(
    source: &dyn VgeoSource,
    cancel: Option<&AtomicBool>,
) -> Result<CutTable, String> {
    let header = source.header();
    let quant = source.quant();
    let sphere = root_cut_sphere(source, &quant)?;
    let mut table = CutTable {
        radius: sphere[3],
        ..CutTable::default()
    };
    let mut silhouettes = Silhouettes::new(sphere);
    // The bit of the original in them; the steps have theirs below it.
    const ORIGINAL: u16 = 1 << COVERED_STEPS;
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
            let mut covers = 0;
            if c.flags & GpuCluster::FLAG_LEAF != 0 {
                table.source_triangles += c.tri_count();
                covers |= ORIGINAL;
            }
            let mut in_area = false;
            for (step, &error) in errors.iter().enumerate() {
                if !(c.self_error <= error && error < c.parent_error) {
                    continue;
                }
                let counted = &mut table.steps[step];
                counted.triangles += c.tri_count();
                counted.surface_error = counted.surface_error.max(c.self_error);
                in_area |= step < measured;
                if step < COVERED_STEPS {
                    covers |= 1 << step;
                }
            }
            if covers == 0 {
                continue;
            }
            let d = decode_cluster(&bytes, &c, &quant, ProxyVertexData::Positions)?;
            for t in &d.tris {
                silhouettes.add(t.map(|i| d.positions[i as usize]), covers);
            }
            if in_area {
                let area = surface_area(&d);
                for (step, total) in areas.iter_mut().enumerate().take(measured) {
                    if covers & 1 << step != 0 {
                        *total += area;
                    }
                }
            }
        }
    }
    for (step, area) in table.steps.iter_mut().zip(areas) {
        step.area = area as f32;
    }
    let original = silhouettes.covered(ORIGINAL);
    for (bit, step) in table.steps.iter_mut().enumerate().take(COVERED_STEPS) {
        step.cover = match original {
            0 => 1.0,
            all => silhouettes.covered(1 << bit) as f32 / all as f32,
        };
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

/// One cluster, decoded: volume cells as the leaves they stand for ([`cell_leaf`]).
struct Decoded {
    positions: Vec<[f32; 3]>,
    lattice: Vec<[u32; 3]>,
    /// The attribute records as stored, when asked for: the uv0 alone (the
    /// rest zero) for [`ProxyVertexData::Uv0`], whole for
    /// [`ProxyVertexData::Records`].
    records: Vec<[u8; ATTR_STRIDE as usize]>,
    /// The colours' words, for [`ProxyVertexData::Records`] of a painted asset.
    colors: Vec<u32>,
    tris: Vec<[u32; 3]>,
}

/// The uv0 of an attribute record (`helio_vg_format::VertexAttr`).
fn uv0(record: &[u8; ATTR_STRIDE as usize]) -> [f32; 2] {
    VertexAttr::decode(record).map_or([0.0; 2], |a| a.uv0)
}

/// What a proxy vertex keeps of the record `bytes`.
fn carried(
    bytes: [u8; ATTR_STRIDE as usize],
    vertices: ProxyVertexData,
) -> [u8; ATTR_STRIDE as usize] {
    match vertices {
        ProxyVertexData::Records => bytes,
        // The uv0 alone (bytes 8..12 of a `VertexAttr` record), so vertices still weld across
        // normal seams.
        _ => {
            let mut kept = [0u8; ATTR_STRIDE as usize];
            kept[8..12].copy_from_slice(&bytes[8..12]);
            kept
        }
    }
}

/// A cluster of volume cells at `cells` as a leaf each: nothing that reads a stand-in turns
/// squares to the view.
fn decode_cells(
    c: &GpuCluster,
    quant: &GpuAssetQuant,
    vertices: ProxyVertexData,
    cells: &[[f32; 3]],
    record: impl Fn(usize) -> Result<[u8; ATTR_STRIDE as usize], String>,
    colors: &[u32],
) -> Result<Decoded, String> {
    let (size, uv_density) = (c.cell_size(), c.cell_uv_density());
    let mut out = Decoded {
        positions: Vec::with_capacity(cells.len() * 3),
        lattice: Vec::with_capacity(cells.len() * 3),
        records: Vec::new(),
        colors: colors.iter().flat_map(|&c| [c; 3]).collect(),
        tris: Vec::with_capacity(cells.len()),
    };
    for (v, &at) in cells.iter().enumerate() {
        let bytes = record(v)?;
        let attr = VertexAttr::decode(&bytes).expect("a whole record");
        let first = out.positions.len() as u32;
        for (corner, attr) in cell_leaf(at, &attr, cell_cover(&bytes), size, uv_density) {
            // On the asset's lattice like every vertex.
            let q: [u32; 3] = std::array::from_fn(|a| {
                ((corner[a] - quant.origin[a]) / quant.step)
                    .round()
                    .max(0.0) as u32
            });
            out.lattice.push(q);
            out.positions.push(dequantize(q, quant));
            if vertices != ProxyVertexData::Positions {
                out.records.push(carried(attr.encode(), vertices));
            }
        }
        out.tris.push([first, first + 1, first + 2]);
    }
    Ok(out)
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
    let tris: Vec<[u32; 3]> = raw
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]].map(u32::from))
        .collect();
    if tris.iter().flatten().any(|&i| i as usize >= nv) {
        return Err("proxy: triangle index out of range".into());
    }
    let attributes = word(4)? as usize;
    let record = |v: usize| -> Result<[u8; ATTR_STRIDE as usize], String> {
        let at = attributes + v * ATTR_STRIDE as usize;
        page.get(at..at + ATTR_STRIDE as usize)
            .map(|b| b.try_into().expect("a record's bytes"))
            .ok_or_else(|| "proxy: attribute stream out of range".to_string())
    };
    let mut colors = Vec::new();
    if vertices == ProxyVertexData::Records && c.flags & GpuCluster::FLAG_COLORED != 0 {
        let at = c.color_block(attributes as u32) as usize;
        colors = page
            .get(at..at + nv * 4)
            .ok_or_else(|| "proxy: colours out of range".to_string())?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
    }
    if c.flags & GpuCluster::FLAG_CELLS != 0 {
        return decode_cells(c, quant, vertices, &positions, record, &colors);
    }
    let mut records = Vec::new();
    if vertices != ProxyVertexData::Positions {
        for v in 0..nv {
            records.push(carried(record(v)?, vertices));
        }
    }
    Ok(Decoded {
        positions,
        lattice,
        records,
        colors,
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

/// A job's way back. Dropped unused (the job panicked, or never ran), it answers that the build
/// failed, so the job's place is free again.
struct Reply(u64, Option<mpsc::Sender<(u64, Result<ProxyBuild, String>)>>);

impl Reply {
    fn send(mut self, result: Result<ProxyBuild, String>) {
        if let Some(tx) = self.1.take() {
            let _ = tx.send((self.0, result));
        }
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if let Some(tx) = self.1.take() {
            let failed = "the job that built the proxy ended without it";
            log::warn!("virtual geometry: {failed} (key {:x})", self.0);
            let _ = tx.send((self.0, Err(failed.into())));
        }
    }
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
            let reply = Reply(key, Some(self.tx.clone()));
            let opts = self.options;
            let cancel = self.cancel.clone();
            self.in_flight += 1;
            self.stats.jobs_started += 1;
            helio_tasks::submit(
                helio_tasks::JobSpec::new("Build a virtual geometry proxy").owner("meshes"),
                move |_| {
                    let r = build_proxy(source.as_ref(), &opts, Some(&cancel));
                    reply.send(r);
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

#[cfg(test)]
mod cover_tests {
    use super::*;

    fn quad(view: &mut Silhouettes, min: [f32; 2], max: [f32; 2], bits: u16) {
        let p = |x: f32, y: f32| [x, y, 0.0];
        let [a, b, c, d] = [
            p(min[0], min[1]),
            p(max[0], min[1]),
            p(max[0], max[1]),
            p(min[0], max[1]),
        ];
        view.add([a, b, c], bits);
        // Facing the other way counts as well.
        view.add([a, d, c], bits);
    }

    /// Each cut covers its own part, whichever way its triangles face.
    #[test]
    fn silhouettes_tell_the_cuts_apart() {
        let mut view = Silhouettes::new([0.0, 0.0, 0.0, 1.0]);
        quad(&mut view, [-0.6, -0.6], [0.6, 0.6], 1);
        quad(&mut view, [-0.6, -0.6], [0.6, 0.0], 2);
        quad(&mut view, [-0.6, -0.6], [0.6, 0.0], 2);
        let whole = (Silhouettes::SIDE * Silhouettes::SIDE) as f32;
        assert!((view.covered(1) as f32 / whole - 0.25).abs() < 0.005);
        assert!((view.covered(2) as f32 / whole - 0.125).abs() < 0.005);
        assert_eq!(view.covered(4), 0);
        // Outside the views, and edge on in all of them.
        view.add([[9.0; 3], [9.0, 8.0, 9.0], [8.0, 9.0, 9.0]], 4);
        view.add([[0.0; 3], [0.5; 3], [0.2; 3]], 4);
        assert_eq!(view.covered(4), 0);
    }

    fn table(covers: [f32; 5]) -> CutTable {
        let mut table = CutTable {
            radius: 10.0,
            ..CutTable::default()
        };
        for (step, cover) in table.steps[COARSER_STEPS..].iter_mut().zip(covers) {
            step.cover = cover;
        }
        table
    }

    /// A copy gets finer only where it lost cover, and only as far as it needs.
    #[test]
    fn a_cut_that_lost_cover_is_made_finer() {
        let steps = |table: &CutTable, error: f32| {
            let got = table.error_covering(error, 0.9);
            ((error / got).ln() / CutTable::RATIO.ln()).round() as i32
        };
        assert_eq!(
            table([0.95, 0.97, 1.0, 1.0, 1.0]).error_covering(0.1, 0.9),
            0.1
        );
        assert_eq!(steps(&table([0.8, 0.88, 0.93, 1.0, 1.0]), 0.1), 2);
        assert_eq!(
            steps(&table([0.1, 0.2, 0.3, 0.4, 0.5]), 0.1),
            4,
            "the finest measured"
        );
        // Finer than anything measured: what was asked for.
        assert_eq!(table([0.0; 5]).error_covering(0.001, 0.9), 0.001);
    }
}

#[cfg(test)]
mod job_tests {
    use super::*;

    /// A file whose reading panics.
    struct Broken;

    impl VgeoSource for Broken {
        fn header(&self) -> VgeoHeader {
            panic!("expected by the test");
        }
        fn hierarchy(&self) -> Result<Vec<GpuHierarchyNode>, String> {
            unreachable!()
        }
        fn group_refs(&self) -> Result<Vec<GpuGroupRef>, String> {
            unreachable!()
        }
        fn read_page(&self, _: u32) -> Result<Vec<u8>, String> {
            unreachable!()
        }
    }

    #[test]
    fn a_dead_build_fails_its_entry_and_frees_its_place() {
        let mut cache = ProxyCache::new(1 << 20, ProxyOptions::trace(0.1));
        cache.request(7, Arc::new(Broken), 0);
        let started = std::time::Instant::now();
        cache.poll(0);
        while cache.in_flight != 0 {
            assert!(started.elapsed().as_secs() < 30, "still waiting");
            std::thread::yield_now();
            cache.poll(1);
        }
        assert!(matches!(cache.state(7), Some(ProxyState::Failed(_))));
        cache.request(7, Arc::new(Broken), 2);
        cache.poll(2);
        assert_eq!(cache.stats.jobs_started, 1, "not started again");
    }
}
