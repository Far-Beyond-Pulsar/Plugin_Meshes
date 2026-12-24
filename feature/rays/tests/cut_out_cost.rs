//! What cut-out materials (leaves) cost the meshes' tracer, and how much of it
//! knowing their alpha ahead of the ray could save.
//!
//! A leaf's triangle is a candidate the shader decides by its alpha
//! (`mesh_ray_cut_out`), for every ray that meets it. An opacity micromap
//! (`VK_EXT_opacity_micromap`, DXR 1.2) tells the traversal which parts of the
//! triangle are there and which are not, so only the parts on the leaf's edge
//! are still candidates. [`cut`] makes the same division in triangles: it
//! splits each one until its parts are wholly there (opaque geometry), wholly
//! absent (left out) or as small as asked (still candidates). Tracing that is
//! what a micromap of the same level would leave to the shader, on any
//! hardware, plus the cost of the extra triangles.
//!
//! `a_cut_leaf_stops_the_rays_its_alpha_does` checks the division: rays answer
//! the same against the cut mesh and the whole one. `cut_out_cost` measures.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3};
use helio_core::{BlasGeometry, BlasManager, BlasSegment, TlasInstanceInput, TlasManager};
use helio_frame_api::rays::stream::{
    RayClass, SceneHit, SceneRay, Stream, StreamBuffers, TracerId, MASK_ALL,
};
use helio_mesh_api::{
    RayInstance, RAY_INSTANCE_MASKED, RAY_INSTANCE_PROXY, RAY_INSTANCE_TWO_SIDED,
};
use helio_pass_mesh_rays::{MeshRayScene, MeshRayTracer, StreamBindings};
use wgpu::util::DeviceExt;

const CUTOFF: f32 = 0.5;

// ── Leaves ──────────────────────────────────────────────────────────────────

/// A square alpha map, repeating, sampled bilinearly as the tracer does at the
/// finest mip.
#[derive(Clone)]
struct Alpha {
    size: u32,
    texels: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum There {
    /// Every sample passes the cutoff.
    All,
    /// None does.
    None,
    Some,
}

impl Alpha {
    /// The cells between four texel centres that hold only samples that pass,
    /// only ones that do not, or either: a bilinear sample lies between its
    /// four texels. Cell (x, y) runs from the centre of texel (x, y) to that
    /// of texel (x + 1, y + 1).
    fn cells(&self) -> Vec<There> {
        let n = self.size;
        let at = |x: u32, y: u32| {
            f32::from(self.texels[((y % n) * n + x % n) as usize]) / 255.0 >= CUTOFF
        };
        (0..n * n)
            .map(|i| {
                let (x, y) = (i % n, i / n);
                let corners = [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)];
                match corners.iter().filter(|&&there| there).count() {
                    4 => There::All,
                    0 => There::None,
                    _ => There::Some,
                }
            })
            .collect()
    }
}

/// Whether the triangle `uv` (texture coordinates) is all there, not there at
/// all, or neither. Never wrong about the first two: every cell the triangle
/// touches is looked at.
fn there(uv: [Vec2; 3], cells: &[There], size: u32) -> There {
    // In cells: a texel's centre is at half a texel.
    let p = uv.map(|c| c * size as f32 - 0.5);
    let low = (p[0].min(p[1]).min(p[2]) - 1e-3).floor();
    let high = (p[0].max(p[1]).max(p[2]) + 1e-3).floor();
    let edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])];
    let turn = (p[1] - p[0]).perp_dot(p[2] - p[0]).signum();
    let mut found = None;
    let mut y = low.y;
    while y <= high.y {
        let mut x = low.x;
        while x <= high.x {
            // Outside an edge with its whole square: not touched.
            let centre = Vec2::new(x + 0.5, y + 0.5);
            let touched = turn == 0.0
                || edges.iter().all(|&(a, b)| {
                    let e = (b - a) * turn;
                    let reach = 0.5 * (e.x.abs() + e.y.abs()) + 1e-3 * (1.0 + e.length());
                    e.perp_dot(centre - a) >= -reach
                });
            if touched {
                let wrap = |v: f32| (v as i64).rem_euclid(i64::from(size)) as usize;
                let cell = cells[wrap(y) * size as usize + wrap(x)];
                if cell == There::Some || found.is_some_and(|f| f != cell) {
                    return There::Some;
                }
                found = Some(cell);
            }
            x += 1.0;
        }
        y += 1.0;
    }
    found.unwrap_or(There::Some)
}

/// A position and its texture coordinates.
type Corner = [f32; 5];

#[derive(Clone, Default)]
struct Triangles {
    corners: Vec<Corner>,
    indices: Vec<u32>,
}

impl Triangles {
    fn count(&self) -> usize {
        self.indices.len() / 3
    }

    fn triangle(&self, t: usize) -> [Corner; 3] {
        std::array::from_fn(|k| self.corners[self.indices[3 * t + k] as usize])
    }

    /// The triangles of `soup`, each distinct corner once.
    fn of(soup: impl Iterator<Item = [Corner; 3]>) -> Self {
        let mut out = Self::default();
        let mut known = HashMap::<[u32; 5], u32>::new();
        for corner in soup.flatten() {
            let index = *known.entry(corner.map(f32::to_bits)).or_insert_with(|| {
                out.corners.push(corner);
                out.corners.len() as u32 - 1
            });
            out.indices.push(index);
        }
        out
    }
}

/// The parts of a leaf mesh that are wholly there, and those that may be.
#[derive(Clone, Default)]
struct Cut {
    solid: Triangles,
    mixed: Triangles,
}

/// `leaves` divided by their alpha, each triangle halved along its edges up to
/// `levels` times. Parts that come out alike are one triangle.
fn cut(leaves: &Triangles, alpha: &Alpha, levels: u32) -> Cut {
    #[derive(Default)]
    struct Parts {
        solid: Vec<[Corner; 3]>,
        mixed: Vec<[Corner; 3]>,
    }
    fn split(t: [Corner; 3], levels: u32, cells: &[There], size: u32, out: &mut Parts) -> There {
        let uv = t.map(|c| Vec2::new(c[3], c[4]));
        let whole = there(uv, cells, size);
        if whole != There::Some {
            if whole == There::All {
                out.solid.push(t);
            }
            return whole;
        }
        if levels > 0 {
            let half =
                |a: Corner, b: Corner| -> Corner { std::array::from_fn(|k| (a[k] + b[k]) * 0.5) };
            let [a, b, c] = t;
            let (ab, bc, ca) = (half(a, b), half(b, c), half(c, a));
            let before = out.mixed.len();
            let parts = [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
                .map(|part| split(part, levels - 1, cells, size, out));
            // Four parts that each stayed whole and undecided: the split
            // decided nothing.
            if parts == [There::Some; 4] && out.mixed.len() == before + 4 {
                out.mixed.truncate(before);
                out.mixed.push(t);
            }
        } else {
            out.mixed.push(t);
        }
        There::Some
    }
    let cells = alpha.cells();
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let share = leaves.count().div_ceil(threads).max(1);
    let parts: Vec<Parts> = std::thread::scope(|scope| {
        let runs: Vec<_> = (0..leaves.count())
            .step_by(share)
            .map(|first| {
                let cells = &cells;
                scope.spawn(move || {
                    let mut out = Parts::default();
                    for t in first..(first + share).min(leaves.count()) {
                        split(leaves.triangle(t), levels, cells, alpha.size, &mut out);
                    }
                    out
                })
            })
            .collect();
        runs.into_iter().map(|run| run.join().unwrap()).collect()
    });
    Cut {
        solid: Triangles::of(parts.iter().flat_map(|p| p.solid.iter().copied())),
        mixed: Triangles::of(parts.iter().flat_map(|p| p.mixed.iter().copied())),
    }
}

// ── Trees ───────────────────────────────────────────────────────────────────

struct Tree {
    name: String,
    wood: Triangles,
    leaves: Triangles,
    alpha: Alpha,
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn unit(&mut self) -> Vec3 {
        let (z, a) = (2.0 * self.next() - 1.0, std::f32::consts::TAU * self.next());
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin())
    }
}

/// A twig with leaves along it, 512 texels a side: about a third of the card.
fn twig() -> Alpha {
    const N: u32 = 512;
    let leaves: Vec<(Vec2, Vec2, f32)> = (0..11)
        .map(|k| {
            let along = 0.1 + 0.08 * k as f32;
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let way = Vec2::new(side * 0.85, 0.5).normalize();
            (Vec2::new(0.5, along) + way * 0.17, way, 0.17)
        })
        .collect();
    let texels = (0..N * N)
        .map(|i| {
            let p = Vec2::new((i % N) as f32 + 0.5, (i / N) as f32 + 0.5) / N as f32;
            let stem = (p.x - 0.5).abs() < 0.006 && p.y < 0.95;
            let leaf = leaves.iter().any(|&(centre, way, reach)| {
                let d = p - centre;
                let (u, v) = (d.dot(way) / reach, d.perp_dot(way) / (reach * 0.36));
                u * u + v * v < 1.0
            });
            if stem || leaf {
                255
            } else {
                0
            }
        })
        .collect();
    Alpha { size: N, texels }
}

/// A tree of `cards` twig cards around a trunk, as many games draw one.
fn card_tree(cards: u32) -> Tree {
    let mut lcg = Lcg(3);
    let mut wood = Vec::new();
    let ring = |k: usize, y: f32, r: f32| -> Corner {
        let a = k as f32 / 12.0 * std::f32::consts::TAU;
        [r * a.cos(), y, r * a.sin(), 0.0, 0.0]
    };
    for k in 0..12 {
        let (a, b) = (ring(k, 0.0, 0.22), ring(k + 1, 0.0, 0.22));
        let (c, d) = (ring(k, 6.0, 0.06), ring(k + 1, 6.0, 0.06));
        wood.extend([[a, c, b], [b, c, d]]);
    }
    let mut leaves = Vec::new();
    for _ in 0..cards {
        let out = lcg.unit() * lcg.next().cbrt();
        let at = Vec3::new(0.0, 5.0, 0.0) + out * Vec3::new(2.4, 2.8, 2.4);
        let u = lcg.unit();
        let v = u.cross(lcg.unit()).normalize_or(Vec3::Y);
        let (u, v) = (u * 0.22, v * 0.22);
        let corner = |a: f32, b: f32| -> Corner {
            let p = at + u * (2.0 * a - 1.0) + v * (2.0 * b - 1.0);
            [p.x, p.y, p.z, a, b]
        };
        let (a, b, c, d) = (
            corner(0.0, 0.0),
            corner(1.0, 0.0),
            corner(1.0, 1.0),
            corner(0.0, 1.0),
        );
        leaves.extend([[a, b, c], [a, c, d]]);
    }
    Tree {
        name: "twig cards".into(),
        wood: Triangles::of(wood.into_iter()),
        leaves: Triangles::of(leaves.into_iter()),
        alpha: twig(),
    }
}

/// A tree from a file: five `u32` (wood corners and indices, leaf corners and
/// indices, the alpha map's side), then those in that order, corners as five
/// `f32`, the alpha map a byte a texel.
fn tree_file(path: &str) -> Tree {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let words = |at: usize, n: usize| -> Vec<u32> {
        bytes[at..at + 4 * n]
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    };
    let head: Vec<usize> = words(0, 5).into_iter().map(|w| w as usize).collect();
    let mut at = 20;
    let mut part = |corners: usize, indices: usize| {
        let c = words(at, 5 * corners);
        at += 20 * corners;
        let i = words(at, indices);
        at += 4 * indices;
        Triangles {
            corners: c
                .chunks_exact(5)
                .map(|c| std::array::from_fn(|k| f32::from_bits(c[k])))
                .collect(),
            indices: i,
        }
    };
    let (wood, leaves) = (part(head[0], head[1]), part(head[2], head[3]));
    Tree {
        name: std::path::Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        wood,
        leaves,
        alpha: Alpha {
            size: head[4] as u32,
            texels: bytes[at..at + head[4] * head[4]].to_vec(),
        },
    }
}

// ── The device ──────────────────────────────────────────────────────────────

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: wgpu::Queue,
}

/// A device with ray queries and `more`; none without them.
fn gpu(more: wgpu::Features) -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let wanted = wgpu::Features::EXPERIMENTAL_RAY_QUERY | more;
    let info = adapter.get_info();
    if !adapter.features().contains(wanted) {
        eprintln!("skipped: {} lacks {wanted:?}", info.name);
        return None;
    }
    eprintln!("{} ({:?}, {})", info.name, info.backend, info.driver_info);
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wanted | (adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES),
        required_limits: wgpu::Limits {
            max_buffer_size: limits.max_buffer_size.min(u64::from(u32::MAX)),
            ..limits
        },
        // The test exercises wgpu's experimental ray queries on purpose.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    Some(Gpu {
        device: Arc::new(device),
        queue,
    })
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<T> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    wait(gpu);
    let bytes = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn wait(gpu: &Gpu) {
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

/// The tree's material (row 0: its alpha map) and an opaque one (row 1).
struct Materials {
    rows: wgpu::Buffer,
    metadata: wgpu::Buffer,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    stand_in: helio_mats::MaterialStandIn,
}

impl Materials {
    fn new(gpu: &Gpu, alpha: &Alpha) -> Self {
        let none = helio_mats::GpuMaterial::NO_TEXTURE;
        let wood = helio_mats::GpuMaterial {
            base_color: [0.5, 0.5, 0.5, 1.0],
            emissive: [0.0; 4],
            roughness_metallic: [0.8, 0.0, 1.5, 0.0],
            tex_base_color: none,
            tex_normal: none,
            tex_roughness: none,
            tex_emissive: none,
            tex_occlusion: none,
            workflow: 0,
            flags: 0,
            material_class: 0,
            class_params: [0.0; 4],
        };
        let leaf = helio_mats::GpuMaterial {
            tex_base_color: 0,
            flags: helio_mats::FLAG_ALPHA_TEST | helio_mats::FLAG_DOUBLE_SIDED,
            ..wood
        };
        let init = |label, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        // `params.w = -1`: the row's own textures and cutoff 0.5.
        let mut metadata = [0u32; helio_mats::vg_alpha::MATERIAL_TEXTURE_WORDS as usize];
        metadata[metadata.len() - 1] = (-1f32).to_bits();
        Self {
            rows: init("materials", bytemuck::cast_slice(&[leaf, wood])),
            metadata: init("texture metadata", bytemuck::cast_slice(&metadata)),
            view: alpha_texture(gpu, alpha).create_view(&Default::default()),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            stand_in: helio_mats::MaterialStandIn::new(&gpu.device, &gpu.queue),
        }
    }

    fn bindings<'a>(
        &'a self,
        views: &'a [&'a wgpu::TextureView],
    ) -> (&'a wgpu::Buffer, helio_mats::MaterialTextureBindings<'a>) {
        let stand_in = self.stand_in.textures();
        (
            &self.rows,
            helio_mats::MaterialTextureBindings {
                material_textures: &self.metadata,
                texture_views: views,
                sampler: &self.sampler,
                // Every slot holds the one texture, so any entry reads it.
                entries: stand_in.entries,
                graph_textures: stand_in.graph_textures,
                demand: stand_in.demand,
                feedback: stand_in.feedback,
                feedback_origin: [0, 0],
                version: 0,
            },
        )
    }
}

fn alpha_texture(gpu: &Gpu, alpha: &Alpha) -> wgpu::Texture {
    let levels = alpha.size.ilog2() + 1;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("leaf alpha"),
        size: wgpu::Extent3d {
            width: alpha.size,
            height: alpha.size,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let mut level: Vec<f32> = alpha.texels.iter().map(|&a| f32::from(a)).collect();
    let mut side = alpha.size as usize;
    for mip in 0..levels {
        let texels: Vec<u8> = level
            .iter()
            .flat_map(|a| [255, 255, 255, a.round() as u8])
            .collect();
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * side as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: side as u32,
                height: side as u32,
                depth_or_array_layers: 1,
            },
        );
        if side == 1 {
            break;
        }
        let half = side / 2;
        level = (0..half * half)
            .map(|i| {
                let at = 2 * (i / half) * side + 2 * (i % half);
                (level[at] + level[at + 1] + level[at + side] + level[at + side + 1]) / 4.0
            })
            .collect();
        side = half;
    }
    texture
}

// ── The traced scene ────────────────────────────────────────────────────────

/// Meshes of a tree, a ground and the instances, traced as a projection
/// publishes them.
struct Scene {
    tlas: TlasManager,
    _blas: BlasManager,
    rows: wgpu::Buffer,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    /// The mesh pools, which nothing here is in.
    empty: wgpu::Buffer,
    triangles: usize,
    blas_bytes: u64,
}

impl Scene {
    /// `parts` (triangles, whether a ray decides them by their alpha) as one
    /// mesh placed by `transforms`, over a level ground `ground` metres wide.
    fn new(gpu: &Gpu, parts: &[(&Triangles, bool)], transforms: &[Mat4], ground: f32) -> Self {
        let g = ground * 0.5;
        let floor = Triangles {
            corners: [[-g, -g], [g, -g], [g, g], [-g, g]]
                .map(|[x, z]| [x, 0.0, z, 0.0, 0.0])
                .to_vec(),
            indices: vec![0, 2, 1, 0, 3, 2],
        };
        let parts: Vec<(&Triangles, bool)> =
            parts.iter().copied().filter(|p| p.0.count() > 0).collect();
        let meshes = [parts, vec![(&floor, false)]];
        let (mut corners, mut indices) = (Vec::<Corner>::new(), Vec::<u32>::new());
        // A segment's first index, first corner and the triangles it is of.
        let mut placed: Vec<Vec<(u32, u32, &Triangles, bool)>> = Vec::new();
        for mesh in &meshes {
            let mut segments = Vec::new();
            for &(part, masked) in mesh {
                segments.push((indices.len() as u32, corners.len() as u32, part, masked));
                corners.extend_from_slice(&part.corners);
                indices.extend_from_slice(&part.indices);
            }
            placed.push(segments);
        }
        let init = |label, contents: &[u8], more| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE | more,
                })
        };
        let input = wgpu::BufferUsages::BLAS_INPUT;
        let vertices = init("corners", bytemuck::cast_slice(&corners), input);
        let index_buffer = init("indices", bytemuck::cast_slice(&indices), input);

        let mut blas = BlasManager::new(gpu.device.clone());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut triangles = 0;
        for (id, segments) in placed.iter().enumerate() {
            let segments = segments
                .iter()
                .map(|&(first_index, first_vertex, part, masked)| {
                    triangles += part.count();
                    BlasSegment {
                        geometry: BlasGeometry {
                            positions_revision: 0,
                            topology_revision: 0,
                            vertices: &vertices,
                            first_vertex,
                            vertex_count: part.corners.len() as u32,
                            vertex_stride: std::mem::size_of::<Corner>() as u64,
                            indices: Some(&index_buffer),
                            first_index,
                            index_count: part.indices.len() as u32,
                        },
                        opaque: !masked,
                    }
                })
                .collect();
            blas.build(
                id as u64,
                &mut encoder,
                segments,
                helio_core::Movability::Static,
            )
            .unwrap();
        }
        gpu.queue.submit([encoder.finish()]);
        // Compacted, as a level's structures are a few frames after it loads.
        for _ in 0..5 {
            wait(gpu);
            blas.maintain(&gpu.queue);
        }
        wait(gpu);

        let mut rows = Vec::new();
        let mut inputs = Vec::new();
        let everything = transforms
            .iter()
            .map(|&t| (0, t))
            .chain([(1, Mat4::IDENTITY)]);
        for (instance, (mesh, transform)) in everything.enumerate() {
            let r = transform.transpose().to_cols_array();
            inputs.push(TlasInstanceInput {
                geometry_id: mesh as u64,
                custom_data: rows.len() as u32,
                transform: std::array::from_fn(|i| r[i]),
            });
            for &(first_index, base_vertex, _, masked) in &placed[mesh] {
                rows.push(RayInstance {
                    first_index,
                    base_vertex,
                    flags: RAY_INSTANCE_PROXY
                        | if masked {
                            RAY_INSTANCE_MASKED | RAY_INSTANCE_TWO_SIDED
                        } else {
                            0
                        },
                    material: u32::from(!masked),
                    instance: instance as u32,
                    ..Default::default()
                });
            }
        }
        let mut tlas = TlasManager::new(gpu.device.clone(), inputs.len() as u32);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tlas.build(&mut encoder, &inputs, &blas).unwrap();
        gpu.queue.submit([encoder.finish()]);
        Self {
            tlas,
            rows: init(
                "ray instances",
                bytemuck::cast_slice(&rows),
                wgpu::BufferUsages::empty(),
            ),
            empty: init("no mesh pool", &[0; 48], wgpu::BufferUsages::empty()),
            vertices,
            indices: index_buffer,
            triangles,
            blas_bytes: blas.memory().bytes,
            _blas: blas,
        }
    }

    fn rays(&self) -> MeshRayScene<'_> {
        MeshRayScene {
            tlas: self.tlas.tlas().unwrap(),
            instances: &self.rows,
            space_groups: None,
            vertices: &self.empty,
            indices: &self.empty,
            proxies: Some((&self.vertices, &self.indices)),
            skinned: None,
        }
    }
}

/// A stream of rays the meshes answer.
struct Rays {
    name: &'static str,
    class: RayClass,
    buffers: StreamBuffers,
    tracer: MeshRayTracer,
}

impl Rays {
    fn new(gpu: &Gpu, name: &'static str, class: RayClass, rays: &[SceneRay]) -> Self {
        let buffers = StreamBuffers::new(&gpu.device, &Stream::new(name, class, rays.len() as u32));
        gpu.queue
            .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
        buffers.set_count(&gpu.queue, rays.len() as u32);
        let tracer = MeshRayTracer::new(&gpu.device, &gpu.queue, class, TracerId(3)).unwrap();
        tracer.write_frame(1, |buffer, bytes| gpu.queue.write_buffer(buffer, 0, bytes));
        Self {
            name,
            class,
            buffers,
            tracer,
        }
    }

    /// Records one trace against `scene`, between timestamps `stamps`.
    fn trace(
        &mut self,
        gpu: &Gpu,
        scene: &Scene,
        materials: &Materials,
        stamps: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.buffers
            .clear(&mut helio_core::CommandRecorder::from_encoder(&mut encoder));
        if let Some((set, first)) = stamps {
            encoder.write_timestamp(set, first);
        }
        let slots = helio_mats::MaterialBindingConfig::for_device(&gpu.device).max_textures;
        let views = vec![&materials.view; slots];
        self.tracer.record(
            &gpu.device,
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            StreamBindings {
                header: &self.buffers.header,
                rays: &self.buffers.rays,
                hits: &self.buffers.hits,
                surfaces: self.buffers.surfaces.as_ref(),
            },
            Some(scene.rays()),
            Some(materials.bindings(&views)),
        );
        if let Some((set, first)) = stamps {
            encoder.write_timestamp(set, first + 1);
        }
        gpu.queue.submit([encoder.finish()]);
    }

    fn hits(&self, gpu: &Gpu) -> Vec<SceneHit> {
        read(gpu, &self.buffers.hits)
    }
}

/// The share of rows `a` and `b` answer alike: a nearest hit as far away, an
/// occlusion ray that gets through or not.
fn alike(class: RayClass, a: &[SceneHit], b: &[SceneHit]) -> f64 {
    let same = a
        .iter()
        .zip(b)
        .filter(|(a, b)| match class {
            RayClass::Nearest => (a.t - b.t).abs() <= 1e-4 * a.t.max(1.0),
            RayClass::Occlusion => {
                let lit = |h: &SceneHit| h.through()[1] > 0.5;
                lit(a) == lit(b)
            }
        })
        .count();
    same as f64 / a.len() as f64
}

// ── The division ────────────────────────────────────────────────────────────

#[test]
fn a_part_said_to_be_there_or_not_is() {
    let tree = card_tree(400);
    let n = tree.alpha.size;
    let sample = |uv: Vec2| {
        let p = uv * n as f32 - 0.5;
        let (at, f) = (p.floor(), p - p.floor());
        let texel = |dx: f32, dy: f32| {
            let wrap = |v: f32| (v as i64).rem_euclid(i64::from(n)) as usize;
            f32::from(tree.alpha.texels[wrap(at.y + dy) * n as usize + wrap(at.x + dx)]) / 255.0
        };
        let row = |dy| texel(0.0, dy) * (1.0 - f.x) + texel(1.0, dy) * f.x;
        row(0.0) * (1.0 - f.y) + row(1.0) * f.y >= CUTOFF
    };
    let cells = tree.alpha.cells();
    let mut lcg = Lcg(11);
    let mut seen = [0; 3];
    for k in 0..4000 {
        let reach = [0.6, 0.1, 0.02, 0.004][k % 4];
        let at = Vec2::new(3.0 * lcg.next() - 1.0, 3.0 * lcg.next() - 1.0);
        let uv: [Vec2; 3] = std::array::from_fn(|_| {
            at + Vec2::new(lcg.next() - 0.5, lcg.next() - 0.5) * 2.0 * reach
        });
        let said = there(uv, &cells, n);
        seen[said as usize] += 1;
        if said == There::Some {
            continue;
        }
        for _ in 0..200 {
            let (mut a, mut b) = (lcg.next(), lcg.next());
            if a + b > 1.0 {
                (a, b) = (1.0 - a, 1.0 - b);
            }
            let p = uv[0] + (uv[1] - uv[0]) * a + (uv[2] - uv[0]) * b;
            assert_eq!(sample(p), said == There::All, "{uv:?} at {p}");
        }
    }
    assert!(seen.iter().all(|&s| s > 100), "{seen:?}");
}

#[test]
fn a_cut_mesh_has_less_to_decide_and_no_less_leaf() {
    let tree = card_tree(400);
    let area = |t: &Triangles| -> f64 {
        (0..t.count())
            .map(|k| {
                let p = t
                    .triangle(k)
                    .map(|c| Vec3::new(c[0], c[1], c[2]).as_dvec3());
                (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5
            })
            .sum()
    };
    let whole = area(&tree.leaves);
    let n = f64::from(tree.alpha.size);
    let leaf = tree.alpha.texels.iter().filter(|&&a| a >= 128).count() as f64 / (n * n);
    let mut undecided = whole;
    for levels in 1..=4 {
        let cut = cut(&tree.leaves, &tree.alpha, levels);
        let (solid, mixed) = (area(&cut.solid), area(&cut.mixed));
        // One halving may leave every part of a large card undecided.
        assert!(mixed <= undecided * 1.001, "level {levels}: {mixed}");
        assert!(solid <= leaf * whole * 1.001 && solid + mixed >= leaf * whole * 0.999);
        undecided = mixed;
    }
    assert!(undecided < whole * 0.5, "{undecided} of {whole}");
}

/// Rays with no width (the finest mip, no draw) meet the cut mesh where they
/// meet the whole one. Few cards, so that few rays pass more of them than a ray
/// tests (`MAX_CUT_OUTS`), where the whole mesh's answer is a draw.
#[test]
fn a_cut_leaf_stops_the_rays_its_alpha_does() {
    let Some(gpu) = gpu(wgpu::Features::empty()) else {
        return;
    };
    let tree = card_tree(400);
    let materials = Materials::new(&gpu, &tree.alpha);
    let mut lcg = Lcg(7);
    let rays: Vec<SceneRay> = (0..1 << 16)
        .map(|_| {
            let from = Vec3::new(0.0, 5.0, 0.0) + lcg.unit() * 8.0;
            let to = Vec3::new(0.0, 5.0, 0.0) + lcg.unit() * 2.0;
            SceneRay::new(
                from.to_array(),
                20.0,
                (to - from).normalize().to_array(),
                SceneRay::cone(0.0, 0.0, MASK_ALL),
            )
        })
        .collect();
    let whole = Scene::new(
        &gpu,
        &[(&tree.wood, false), (&tree.leaves, true)],
        &[Mat4::IDENTITY],
        40.0,
    );
    let parts = cut(&tree.leaves, &tree.alpha, 3);
    let divided = Scene::new(
        &gpu,
        &[
            (&tree.wood, false),
            (&parts.solid, false),
            (&parts.mixed, true),
        ],
        &[Mat4::IDENTITY],
        40.0,
    );
    for class in [RayClass::Nearest, RayClass::Occlusion] {
        let mut stream = Rays::new(&gpu, "cut_out_same", class, &rays);
        stream.trace(&gpu, &whole, &materials, None);
        let a = stream.hits(&gpu);
        stream.trace(&gpu, &divided, &materials, None);
        let same = alike(class, &a, &stream.hits(&gpu));
        // A ray on the very edge of two parts may fall between them.
        assert!(same > 0.9995, "{class:?}: {same}");
        eprintln!("{class:?}: {:.3}% alike", 100.0 * same);
    }
}

// ── The measurement ─────────────────────────────────────────────────────────

/// GPU milliseconds of a million rays of each kind in a forest: as traced
/// today, with every leaf's card taken as solid (the wrong picture, the least
/// a leaf can cost) and with the leaves cut ([`cut`]) to several levels, at
/// each count of trees in the acceleration structure.
///
/// Run by hand on a quiet GPU: `cut_out_cost --release -- --ignored
/// --nocapture`. `CUT_OUT_TREES`: files ([`tree_file`]) separated by `;`,
/// besides the card tree. `CUT_OUT_INSTANCES`, `CUT_OUT_LEVELS`: the counts
/// and levels, separated by commas.
#[test]
#[ignore = "a measurement; run by hand"]
fn cut_out_cost() {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 800;
    const ROUNDS: usize = 3;
    const RUNS: u32 = 8;
    // A mesh of more triangles than this is not tried (the pools' size).
    const MOST_TRIANGLES: usize = 12 << 20;
    let Some(gpu) =
        gpu(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
    else {
        return;
    };
    let gpu = &gpu;
    let list = |name: &str, otherwise: &str| -> Vec<u32> {
        std::env::var(name)
            .unwrap_or_else(|_| otherwise.into())
            .split(',')
            .map(|n| n.trim().parse().unwrap())
            .collect()
    };
    let counts = list("CUT_OUT_INSTANCES", "4096,16384");
    let levels = list("CUT_OUT_LEVELS", "0,1,2,3,4,5");
    let mut trees = vec![card_tree(5000)];
    if let Ok(files) = std::env::var("CUT_OUT_TREES") {
        trees.extend(files.split(';').map(tree_file));
    }
    let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2 * RUNS,
    });
    let resolved = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(16 * RUNS),
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let period = f64::from(gpu.queue.get_timestamp_period());

    println!("| Tree | Trees | Leaves | Triangles | BLAS MB | Camera ms | Sun ms | Bounce ms | Same camera | Same sun | Same bounce | Sunlit |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for tree in &trees {
        let materials = Materials::new(gpu, &tree.alpha);
        let cuts: Vec<(u32, Cut)> = levels
            .iter()
            .map(|&l| (l, cut(&tree.leaves, &tree.alpha, l)))
            .take_while(|(_, c)| c.solid.count() + c.mixed.count() <= MOST_TRIANGLES)
            .collect();
        // Its size: a tree about eight metres high, a bush about six wide.
        let bounds = tree.leaves.corners.iter().chain(&tree.wood.corners).fold(
            (Vec3::MAX, Vec3::MIN),
            |(low, high), c| {
                let p = Vec3::new(c[0], c[1], c[2]);
                (low.min(p), high.max(p))
            },
        );
        let size = bounds.1 - bounds.0;
        let scale = (8.0 / size.y).min(6.0 / size.x.max(size.z));
        let spacing = (size.x.max(size.z) * scale * 0.9).max(2.0);
        for &count in &counts {
            // The nearest `count` of an endless jittered grid, but none on the
            // camera.
            let mut lcg = Lcg(19);
            let reach = ((count as f32 / std::f32::consts::PI).sqrt() * 1.2) as i32 + 3;
            let mut places: Vec<(f32, Mat4)> = Vec::new();
            for z in -reach..=reach {
                for x in -reach..=reach {
                    let at = Vec3::new(
                        x as f32 + 0.7 * (lcg.next() - 0.5),
                        0.0,
                        z as f32 + 0.7 * (lcg.next() - 0.5),
                    ) * spacing;
                    let turn = Mat4::from_rotation_y(lcg.next() * std::f32::consts::TAU);
                    let s = scale * (0.8 + 0.4 * lcg.next());
                    if at.length() > spacing * 0.7 {
                        places.push((
                            at.length(),
                            Mat4::from_translation(at) * turn * Mat4::from_scale(Vec3::splat(s)),
                        ));
                    }
                }
            }
            places.sort_by(|a, b| a.0.total_cmp(&b.0));
            places.truncate(count as usize);
            let transforms: Vec<Mat4> = places.iter().map(|p| p.1).collect();
            let ground = places.last().unwrap().0 * 3.0;

            let mut cases = vec![
                (
                    "today".to_string(),
                    Scene::new(
                        gpu,
                        &[(&tree.wood, false), (&tree.leaves, true)],
                        &transforms,
                        ground,
                    ),
                ),
                (
                    "solid cards".to_string(),
                    Scene::new(
                        gpu,
                        &[(&tree.wood, false), (&tree.leaves, false)],
                        &transforms,
                        ground,
                    ),
                ),
            ];
            for (level, cut) in &cuts {
                cases.push((
                    format!("cut, level {level}"),
                    Scene::new(
                        gpu,
                        &[(&tree.wood, false), (&cut.solid, false), (&cut.mixed, true)],
                        &transforms,
                        ground,
                    ),
                ));
            }

            // What the camera sees, then the sun and a bounce from there.
            let eye = Vec3::new(0.0, 1.7, 0.0);
            let half = (60f32.to_radians() * 0.5).tan();
            let pixel = 2.0 * half / HEIGHT as f32;
            let camera: Vec<SceneRay> = (0..WIDTH * HEIGHT)
                .map(|i| {
                    let x = ((i % WIDTH) as f32 + 0.5 - 0.5 * WIDTH as f32) * pixel;
                    let y = (0.5 * HEIGHT as f32 - (i / WIDTH) as f32 - 0.5) * pixel;
                    SceneRay::new(
                        eye.to_array(),
                        2000.0,
                        Vec3::new(x, y + 0.15, -1.0).normalize().to_array(),
                        SceneRay::cone(0.0, pixel, MASK_ALL),
                    )
                })
                .collect();
            let mut first = Rays::new(gpu, "cut_out_camera", RayClass::Nearest, &camera);
            first.trace(gpu, &cases[0].1, &materials, None);
            let seen = first.hits(gpu);
            let sun = Vec3::new(0.45, 0.8, 0.3).normalize();
            let leaving = |lcg: &mut Lcg, spread: f32, bounce: bool| -> Vec<SceneRay> {
                camera
                    .iter()
                    .zip(&seen)
                    .map(|(ray, hit)| {
                        let way = Vec3::from_array(ray.dir);
                        // Held off the surface towards the eye.
                        let at = eye + way * (hit.t * 0.9995 - 0.002);
                        let dir = if bounce {
                            let d = lcg.unit();
                            if d.dot(way) > 0.0 {
                                -d
                            } else {
                                d
                            }
                        } else {
                            sun
                        };
                        // A pixel of the sky leaves nothing: a ray of no length.
                        let length = if hit.t > 0.0 { 500.0 } else { 0.0 };
                        SceneRay::new(
                            at.to_array(),
                            length,
                            dir.to_array(),
                            SceneRay::cone(hit.t * pixel, spread, MASK_ALL),
                        )
                    })
                    .collect()
            };
            let suns = leaving(&mut lcg, 0.0047, false);
            let bounces = leaving(&mut lcg, 0.1, true);
            let mut streams = [
                first,
                Rays::new(gpu, "cut_out_sun", RayClass::Occlusion, &suns),
                Rays::new(gpu, "cut_out_bounce", RayClass::Nearest, &bounces),
            ];

            let mut ms = vec![[const { Vec::<f64>::new() }; 3]; cases.len()];
            for _ in 0..ROUNDS {
                for (case, (_, scene)) in cases.iter().enumerate() {
                    for (s, stream) in streams.iter_mut().enumerate() {
                        for run in 0..RUNS {
                            stream.trace(gpu, scene, &materials, Some((&queries, 2 * run)));
                        }
                        let mut encoder = gpu.device.create_command_encoder(&Default::default());
                        encoder.resolve_query_set(&queries, 0..2 * RUNS, &resolved, 0);
                        gpu.queue.submit([encoder.finish()]);
                        // The first two bring the clocks up.
                        ms[case][s].extend(
                            read::<u64>(gpu, &resolved)
                                .chunks(2)
                                .skip(2)
                                .map(|t| t[1].saturating_sub(t[0]) as f64 * period / 1e6),
                        );
                    }
                }
            }
            let mut today: Vec<Vec<SceneHit>> = Vec::new();
            for (case, (name, scene)) in cases.iter().enumerate() {
                let answers: Vec<Vec<SceneHit>> = streams
                    .iter_mut()
                    .map(|stream| {
                        stream.trace(gpu, scene, &materials, None);
                        stream.hits(gpu)
                    })
                    .collect();
                if case == 0 {
                    today.clone_from(&answers);
                }
                let time = |s: usize| {
                    let mut all = ms[case][s].clone();
                    all.sort_by(f64::total_cmp);
                    format!(
                        "{:.2} ({:.2} to {:.2})",
                        all[all.len() / 2],
                        all[all.len() / 10],
                        all[all.len() * 9 / 10]
                    )
                };
                let same = |s: usize| 100.0 * alike(streams[s].class, &today[s], &answers[s]);
                let lit = answers[1]
                    .iter()
                    .zip(&seen)
                    .filter(|(_, hit)| hit.t > 0.0)
                    .map(|(sun, _)| f64::from(sun.through()[1]))
                    .sum::<f64>()
                    / seen.iter().filter(|hit| hit.t > 0.0).count().max(1) as f64;
                println!(
                    "| {} | {count} | {name} | {} | {:.0} | {} | {} | {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% |",
                    tree.name,
                    scene.triangles,
                    scene.blas_bytes as f64 / f64::from(1 << 20),
                    time(0),
                    time(1),
                    time(2),
                    same(0),
                    same(1),
                    same(2),
                    100.0 * lit,
                );
            }
            eprintln!(
                "{}: {count} trees of {:.1} m apart, {} pixels see something; streams {:?}",
                tree.name,
                spacing,
                seen.iter().filter(|hit| hit.t > 0.0).count(),
                streams.iter().map(|s| s.name).collect::<Vec<_>>()
            );
        }
    }
}
