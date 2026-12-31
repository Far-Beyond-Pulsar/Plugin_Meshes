//! The meshes' tracer of ray streams against what a stream's rows must hold:
//! hits and surfaces compared with a CPU ray-triangle reference (distance,
//! tracer, inside, normals, the material's colours, payload), the surfaces
//! binned by material program (a template's surface, a program not compiled
//! yet, programs past the bound), textures read at the ray cone's
//! footprint, the nearer of a row's hit and
//! the meshes', a ray's length and caster mask, cut-outs (exact at a fine
//! footprint, in proportion to coverage at a coarse one), occlusion through
//! sheets, cut-outs and opaque meshes, a proxy (virtual-geometry) instance,
//! rows past the header's count, a frame without a TLAS, and coordinate
//! spaces (overlapping placements in different spaces, a group each and
//! shared groups), and foliage placement's ground queries answered on the
//! ground rows alone (a slope under a crown that is not ground). The last test
//! traces a stream in a mesh scene's graph, its TLAS from the standalone
//! projection; the emitters' tests sample emissive meshes as lights there
//! (`graph::emitters`). Needs hardware ray queries: without them each test
//! returns at once.

use std::sync::Arc;

use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use helio_core::PortReads;
use helio_core::{BlasGeometry, BlasManager, BlasSegment, TlasInstanceInput, TlasManager};
use helio_frame_api::rays::stream::SurfaceDetail;
use helio_frame_api::rays::stream::{
    self, space_of_slot, way_through, RayClass, SceneHit, SceneRay, SceneSurface, Stream,
    StreamBuffers, TracerId, MASK_ALL, MASK_MOVABLE, MASK_STATIC, SPACE_ANY,
};
use helio_mats::{MaterialProgram, MaterialPrograms};
use helio_mesh_api::{
    RayInstance, RayTransform, RAY_INSTANCE_MASKED, RAY_INSTANCE_PROXY, RAY_INSTANCE_TWO_SIDED,
    RAY_SPACE_GROUP,
};
use helio_pass_mesh_rays::surfaces::MeshHitScene;
use helio_pass_mesh_rays::{
    payload, HitPrograms, MeshHitSurfaces, MeshRayScene, MeshRayTracer, StreamBindings,
};
use wgpu::util::DeviceExt;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: wgpu::Queue,
}

/// A device with ray queries (none without them).
fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        if !adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            eprintln!("no ray queries on {:?}: skipped", adapter.get_info().name);
            return None;
        }
        let limits = adapter.limits();
        // The material table as the renderer binds it (bindless when it can).
        let bindless = adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY | bindless,
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
                ..limits
            },
            // These tests exercise wgpu's experimental ray queries on purpose.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }))
        .ok()?;
        Some(Gpu {
            device: Arc::new(device),
            queue,
        })
    })
    .as_ref()
}

// ── Scenes ──────────────────────────────────────────────────────────────────

/// A quad of a scene, an instance of its own: its corners in object space
/// (a parallelogram: `corner`, plus `u`, plus `v`), its vertex normal (none:
/// zero normals), its material's base colour and emission ([`quad_rows`]
/// gives each quad a material row of its own, its test row `material` with
/// these colours), UVs from 0 to `uv` across it, its row's `RAY_INSTANCE_*`
/// flags and program, its transmission (a sheet), its object-to-frame
/// transform, caster class (`MASK_STATIC` or `MASK_MOVABLE`) and coordinate
/// space slot. A proxy's triangles go in the proxy pool.
#[derive(Clone)]
struct Quad {
    corner: Vec3,
    u: Vec3,
    v: Vec3,
    normal: Option<Vec3>,
    base_color: Vec3,
    emissive: Vec3,
    uv: f32,
    flags: u32,
    material: u32,
    program: MaterialProgram,
    transmission: Vec3,
    transform: Mat4,
    mask: u8,
    space: u32,
    /// Its row's `RayInstance::copy_error`.
    copy_error: f32,
    /// Its vertices' colour.
    color: [f32; 4],
}

impl Default for Quad {
    fn default() -> Self {
        Self {
            corner: Vec3::new(-1.0, -1.0, 0.0),
            u: Vec3::X * 2.0,
            v: Vec3::Y * 2.0,
            normal: Some(Vec3::Z),
            base_color: Vec3::splat(0.5),
            emissive: Vec3::ZERO,
            uv: 1.0,
            flags: 0,
            material: 0,
            program: MaterialProgram::TABLE,
            transmission: Vec3::ZERO,
            transform: Mat4::IDENTITY,
            mask: MASK_STATIC,
            space: 0,
            copy_error: 0.0,
            color: [1.0; 4],
        }
    }
}

impl Quad {
    fn corners(&self) -> [Vec3; 4] {
        [
            self.corner,
            self.corner + self.u,
            self.corner + self.u + self.v,
            self.corner + self.v,
        ]
    }

    fn proxy(&self) -> bool {
        self.flags & RAY_INSTANCE_PROXY != 0
    }
}

/// Mesh-local indices of a quad's two triangles.
const QUAD_INDICES: [u32; 6] = [0, 1, 2, 0, 2, 3];

/// The quads as a TLAS (an instance each) with their rows, the way a
/// projection publishes them, and a material table.
struct Scene {
    tlas: TlasManager,
    _blas: BlasManager,
    instances: wgpu::Buffer,
    transforms: wgpu::Buffer,
    space_groups: Option<wgpu::Buffer>,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    proxies: Option<(wgpu::Buffer, wgpu::Buffer)>,
    programs: MaterialPrograms,
}

impl Scene {
    fn rays(&self) -> MeshRayScene<'_> {
        MeshRayScene {
            tlas: self.tlas.tlas().unwrap(),
            instances: &self.instances,
            space_groups: self.space_groups.as_ref(),
            vertices: &self.vertices,
            indices: &self.indices,
            proxies: self.proxies.as_ref().map(|(v, i)| (v, i)),
            skinned: None,
        }
    }

    fn hits(&self) -> MeshHitScene<'_> {
        MeshHitScene {
            instances: &self.instances,
            transforms: &self.transforms,
            vertices: &self.vertices,
            indices: &self.indices,
            proxies: self.proxies.as_ref().map(|(v, i)| (v, i)),
            skinned: None,
        }
    }
}

fn snorm8(n: Vec3) -> u32 {
    let b = |x: f32| ((x.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8 as u32;
    b(n.x) | (b(n.y) << 8) | (b(n.z) << 16)
}

/// Row-major 3x4 of an affine `m`.
fn tlas_transform(m: Mat4) -> [f32; 12] {
    let r = m.transpose().to_cols_array();
    std::array::from_fn(|i| r[i])
}

/// Words of a mesh pool vertex.
const VERTEX_WORDS: usize = std::mem::size_of::<helio_mesh_api::PackedVertex>() / 4;

/// A mesh pool vertex with a positive bitangent sign and these packed normal
/// and tangent words, as the pool holds it.
fn vertex_words(position: Vec3, uv: [f32; 2], normal: u32, tangent: u32) -> [u32; VERTEX_WORDS] {
    painted_words(position, uv, normal, tangent, [1.0; 4])
}

/// [`vertex_words`] in a colour.
fn painted_words(
    position: Vec3,
    uv: [f32; 2],
    normal: u32,
    tangent: u32,
    color: [f32; 4],
) -> [u32; VERTEX_WORDS] {
    let mut vertex = helio_mesh_api::PackedVertex {
        position: position.to_array(),
        tex_coords0: uv,
        normal,
        tangent,
        ..Default::default()
    };
    vertex.set_linear_color(color);
    vertex.set_bitangent_sign(1.0);
    bytemuck::cast(vertex)
}

fn scene(gpu: &Gpu, quads: &[Quad]) -> Scene {
    // The mesh pool in words; the proxy pool: position, UV.
    let mut vertices = Vec::<u32>::new();
    let mut indices = Vec::<u32>::new();
    let mut proxy_vertices = Vec::<f32>::new();
    let mut proxy_indices = Vec::<u32>::new();
    let mut rows = Vec::new();
    let mut programs = MaterialPrograms::default();
    for q in quads {
        let uvs = [[0.0, 0.0], [q.uv, 0.0], [q.uv, q.uv], [0.0, q.uv]];
        let (first_index, base_vertex) = if q.proxy() {
            let at = (
                proxy_indices.len() as u32,
                (proxy_vertices.len() / 5) as u32,
            );
            for (p, [s, t]) in q.corners().into_iter().zip(uvs) {
                proxy_vertices.extend_from_slice(&[p.x, p.y, p.z, s, t]);
            }
            proxy_indices.extend_from_slice(&QUAD_INDICES);
            at
        } else {
            let at = (indices.len() as u32, (vertices.len() / VERTEX_WORDS) as u32);
            for (p, [s, t]) in q.corners().into_iter().zip(uvs) {
                vertices.extend_from_slice(&painted_words(
                    p,
                    [s, t],
                    q.normal.map_or(0, snorm8),
                    snorm8(q.u.normalize()),
                    q.color,
                ));
            }
            indices.extend_from_slice(&QUAD_INDICES);
            at
        };
        rows.push(
            RayInstance {
                first_index,
                base_vertex,
                flags: q.flags,
                // Each quad's own material row (`quad_rows`).
                material: rows.len() as u32,
                transmission: q.transmission.to_array(),
                instance: rows.len() as u32,
                skinned_vertex: 0,
                program: programs.index(q.program),
                emitter: 0,
                copy_error: q.copy_error,
            }
            .in_space(q.space),
        );
    }
    // Never-empty pools (a binding each).
    vertices.resize(vertices.len().max(VERTEX_WORDS), 0);
    indices.resize(indices.len().max(4), 0);
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST;
    let init = |label, contents: &[u8], usage| {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
    };
    let vertex_buffer = init("mesh vertices", bytemuck::cast_slice(&vertices), usage);
    let index_buffer = init("mesh indices", bytemuck::cast_slice(&indices), usage);
    let proxies = (!proxy_indices.is_empty()).then(|| {
        (
            init(
                "proxy vertices",
                bytemuck::cast_slice(&proxy_vertices),
                usage,
            ),
            init("proxy indices", bytemuck::cast_slice(&proxy_indices), usage),
        )
    });
    let instances = init(
        "ray instances",
        bytemuck::cast_slice(&rows),
        wgpu::BufferUsages::STORAGE,
    );
    // As a projection publishes them: each instance's transform, and the
    // spaces' mask groups where any instance is outside the world's space.
    let transforms: Vec<RayTransform> = quads
        .iter()
        .map(|q| RayTransform::from_rows(tlas_transform(q.transform)))
        .collect();
    let transforms = init(
        "ray instance transforms",
        bytemuck::cast_slice(&transforms),
        wgpu::BufferUsages::STORAGE,
    );
    let groups = helio_mesh_api::ray_space_groups(quads.iter().map(|q| q.space));
    let space_groups = quads.iter().any(|q| q.space != 0).then(|| {
        init(
            "ray space groups",
            bytemuck::cast_slice(&groups),
            wgpu::BufferUsages::STORAGE,
        )
    });
    let mut blas = BlasManager::new(gpu.device.clone());
    let mut tlas = TlasManager::new(gpu.device.clone(), quads.len() as u32);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut inputs = Vec::new();
    for (k, (row, q)) in rows.iter().zip(quads).enumerate() {
        // Cut-outs and sheets are candidates, as the projections build them.
        let opaque = row.flags & RAY_INSTANCE_MASKED == 0 && q.transmission == Vec3::ZERO;
        let (vertices, indices, stride) = match &proxies {
            Some((v, i)) if q.proxy() => (v, i, 20),
            _ => (
                &vertex_buffer,
                &index_buffer,
                helio_mesh_api::PackedVertex::STRIDE,
            ),
        };
        blas.build(
            k as u64,
            &mut encoder,
            vec![BlasSegment {
                geometry: BlasGeometry {
                    positions_revision: 0,
                    topology_revision: 0,
                    vertices,
                    first_vertex: row.base_vertex,
                    vertex_count: 4,
                    vertex_stride: stride,
                    indices: Some(indices),
                    first_index: row.first_index,
                    index_count: 6,
                },
                opaque,
            }],
            helio_core::Movability::Static,
        )
        .unwrap();
        inputs.push(TlasInstanceInput {
            geometry_id: k as u64,
            custom_data: k as u32,
            transform: tlas_transform(q.transform),
        });
    }
    let masks: Vec<u8> = quads
        .iter()
        .map(|q| {
            helio_mesh_api::ray_instance_mask(
                groups[q.space as usize] & RAY_SPACE_GROUP,
                q.mask == MASK_MOVABLE,
            )
        })
        .collect();
    tlas.build_masked(&mut encoder, &inputs, &blas, &masks)
        .unwrap();
    gpu.queue.submit([encoder.finish()]);
    Scene {
        tlas,
        _blas: blas,
        instances,
        transforms,
        space_groups,
        vertices: vertex_buffer,
        indices: index_buffer,
        proxies,
        programs,
    }
}

/// The test texture's handle. Every physical slot shows it, but an entry on
/// slot 0 says its texels are not here (`scene_texture_here`).
const TEXTURE: u32 = 1;

/// A test's one texture as the table binds it.
struct TestTexture {
    metadata: wgpu::Buffer,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// Each handle on the physical slot of its number.
    entries: wgpu::Buffer,
}

/// A material table: `rows` (`GpuMaterial`s), the materials' stand-in
/// texture table.
struct Materials {
    rows: wgpu::Buffer,
    textures: Option<TestTexture>,
    stand_in: helio_mats::MaterialStandIn,
}

impl Materials {
    /// The texture table's views: the test's one texture in every slot.
    fn views(&self, gpu: &Gpu) -> Vec<&wgpu::TextureView> {
        let binding = helio_mats::MaterialBindingConfig::for_device(&gpu.device);
        match &self.textures {
            Some(texture) => vec![&texture.view; binding.max_textures],
            None => Vec::new(),
        }
    }

    fn bindings<'a>(
        &'a self,
        views: &'a [&'a wgpu::TextureView],
    ) -> (&'a wgpu::Buffer, helio_mats::MaterialTextureBindings<'a>) {
        let textures = match &self.textures {
            Some(texture) => helio_mats::MaterialTextureBindings {
                material_textures: &texture.metadata,
                texture_views: views,
                sampler: &texture.sampler,
                entries: &texture.entries,
                graph_textures: self.stand_in.textures().graph_textures,
                // The shaders under test do not read it back: the stand-in's.
                demand: self.stand_in.textures().demand,
                feedback: self.stand_in.textures().feedback,
                feedback_origin: [0, 0],
                version: 0,
            },
            None => self.stand_in.textures(),
        };
        (&self.rows, textures)
    }
}

fn material(roughness: f32, metallic: f32) -> helio_mats::GpuMaterial {
    let none = helio_mats::GpuMaterial::NO_TEXTURE;
    helio_mats::GpuMaterial {
        base_color: [1.0; 4],
        emissive: [0.0; 4],
        roughness_metallic: [roughness, metallic, 1.5, 0.0],
        tex_base_color: none,
        tex_normal: none,
        tex_roughness: none,
        tex_emissive: none,
        tex_occlusion: none,
        workflow: 0,
        flags: 0,
        material_class: 0,
        class_params: [0.0; 4],
    }
}

/// A material row a quad: quad `k`'s is its test row (`rows[q.material]`)
/// with the quad's base colour and emission (strength 1).
fn quad_rows(quads: &[Quad], rows: &[helio_mats::GpuMaterial]) -> Vec<helio_mats::GpuMaterial> {
    quads
        .iter()
        .map(|q| {
            let mut row = rows[q.material as usize];
            row.base_color = q.base_color.extend(row.base_color[3]).to_array();
            row.emissive = q.emissive.extend(1.0).to_array();
            row
        })
        .collect()
}

fn materials(gpu: &Gpu, rows: &[helio_mats::GpuMaterial]) -> Materials {
    Materials {
        rows: gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("materials"),
                contents: bytemuck::cast_slice(rows),
                usage: wgpu::BufferUsages::STORAGE,
            }),
        textures: None,
        stand_in: helio_mats::MaterialStandIn::new(&gpu.device, &gpu.queue),
    }
}

/// A mipped RGBA8 texture whose alpha at mip 0 is `alpha(x, y)` over
/// `size` x `size` texels (white colour); its mips box-filtered.
fn alpha_texture(gpu: &Gpu, size: u32, alpha: impl Fn(u32, u32) -> u8) -> wgpu::Texture {
    let levels = size.ilog2() + 1;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cut-out alpha"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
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
    let mut level: Vec<f32> = (0..size * size)
        .map(|i| f32::from(alpha(i % size, i / size)) / 255.0)
        .collect();
    let mut side = size;
    for mip in 0..levels {
        let texels: Vec<u8> = level
            .iter()
            .flat_map(|a| [255, 255, 255, (a * 255.0).round() as u8])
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
                bytes_per_row: Some(4 * side),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        if side == 1 {
            break;
        }
        let half = side / 2;
        level = (0..half * half)
            .map(|i| {
                let (x, y) = (2 * (i % half), 2 * (i / half));
                (level[(y * side + x) as usize]
                    + level[(y * side + x + 1) as usize]
                    + level[((y + 1) * side + x) as usize]
                    + level[((y + 1) * side + x + 1) as usize])
                    / 4.0
            })
            .collect();
        side = half;
    }
    texture
}

/// The test rows of [`cut_out_materials`]: row 0 alpha-tested and
/// double-sided, its base colour texture slot 0; row 1 opaque (roughness
/// 0.25, metallic 1).
fn cut_out_rows() -> [helio_mats::GpuMaterial; 2] {
    let mut cut_out = material(0.75, 0.0);
    cut_out.base_color = [0.0, 0.0, 0.0, 1.0];
    cut_out.tex_base_color = TEXTURE;
    cut_out.flags = helio_mats::FLAG_ALPHA_TEST | helio_mats::FLAG_DOUBLE_SIDED;
    [cut_out, material(0.25, 1.0)]
}

/// A material table of `quads` over [`cut_out_rows`], the base colour
/// texture `texture` ([`TEXTURE`], repeating, linear), with the single-row
/// texture metadata whose `params.w = -1` takes the row's texture ids and
/// cutoff 0.5.
fn cut_out_materials(gpu: &Gpu, quads: &[Quad], texture: &wgpu::Texture) -> Materials {
    textured_materials(gpu, &quad_rows(quads, &cut_out_rows()), texture)
}

/// A material table of `rows` whose texture slots all hold `texture`
/// (repeating, trilinear), with the single-row texture metadata whose
/// `params.w = -1` takes each row's texture ids with identity UVs.
fn textured_materials(
    gpu: &Gpu,
    rows: &[helio_mats::GpuMaterial],
    texture: &wgpu::Texture,
) -> Materials {
    let mut table = materials(gpu, rows);
    let mut metadata = [0u32; helio_mats::vg_alpha::MATERIAL_TEXTURE_WORDS as usize];
    metadata[metadata.len() - 1] = (-1f32).to_bits();
    let metadata = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material texture metadata"),
            contents: bytemuck::cast_slice(&metadata),
            usage: wgpu::BufferUsages::STORAGE,
        });
    // Handle 0 is the texture at slot 1: slot 0 stands for a texture whose texels are not here.
    let entries = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("texture entries"),
            contents: bytemuck::cast_slice(&[1u32, 0]),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    table.textures = Some(TestTexture {
        metadata,
        view: texture.create_view(&Default::default()),
        sampler,
        entries: helio_mats::create_identity_entries(&gpu.device, TEXTURE as usize + 1),
    });
    table
}

// ── Streams ─────────────────────────────────────────────────────────────────

fn ray(origin: Vec3, dir: Vec3, t_max: f32, spread: f32, mask: u8) -> SceneRay {
    SceneRay::new(
        origin.to_array(),
        t_max,
        dir.normalize().to_array(),
        SceneRay::cone(0.0, spread, mask),
    )
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<T> {
    read_from(&gpu.device, &gpu.queue, buffer)
}

fn read_from<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Vec<T> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let words = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&words).to_vec()
}

/// The meshes' id in these tests' hits.
const MESHES: TracerId = TracerId(3);

/// What a stream's rows hold after the meshes traced it.
struct Traced {
    hits: Vec<SceneHit>,
    surfaces: Vec<SceneSurface>,
}

/// One frame of a stream of `class`: `rays` (the header counting `count`
/// of them), its hits starting as `hits` (cleared: none) and its surfaces
/// as `surfaces`, traced by the meshes of `scene` (none: a frame without a
/// TLAS).
#[allow(clippy::too_many_arguments)]
fn trace(
    gpu: &Gpu,
    class: RayClass,
    rays: &[SceneRay],
    count: u32,
    hits: Option<&[SceneHit]>,
    surfaces: Option<&[SceneSurface]>,
    scene: Option<&Scene>,
    materials: Option<&Materials>,
    frame: u64,
) -> Traced {
    trace_drawn(
        gpu, class, rays, count, hits, surfaces, scene, materials, frame, 0.0,
    )
}

/// [`trace`] with drawn cuts `drawn` pixels off their meshes.
#[allow(clippy::too_many_arguments)]
fn trace_drawn(
    gpu: &Gpu,
    class: RayClass,
    rays: &[SceneRay],
    count: u32,
    hits: Option<&[SceneHit]>,
    surfaces: Option<&[SceneSurface]>,
    scene: Option<&Scene>,
    materials: Option<&Materials>,
    frame: u64,
    drawn: f32,
) -> Traced {
    let name = match class {
        RayClass::Nearest => "mesh_rays_test_nearest",
        RayClass::Occlusion => "mesh_rays_test_occlusion",
    };
    let stream = Stream::new(name, class, rays.len() as u32).with_origins();
    let buffers = StreamBuffers::new(&gpu.device, &stream);
    gpu.queue
        .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
    buffers.set_count(&gpu.queue, count);
    if let Some(hits) = hits {
        gpu.queue
            .write_buffer(&buffers.hits, 0, bytemuck::cast_slice(hits));
        // A nearest stream says what its rays leave beside its rows.
        if let Some(origins) = &buffers.origins {
            let words: Vec<u32> = hits.iter().map(|hit| hit.a).collect();
            gpu.queue
                .write_buffer(origins, 0, bytemuck::cast_slice(&words));
        }
    }
    if let (Some(rows), Some(buffer)) = (surfaces, &buffers.surfaces) {
        gpu.queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(rows));
    }
    let mut tracer = MeshRayTracer::new(&gpu.device, &gpu.queue, class, MESHES).unwrap();
    tracer.set_drawn_error(drawn);
    tracer.write_frame(frame, |buffer, bytes| {
        gpu.queue.write_buffer(buffer, 0, bytes)
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
        if hits.is_none() {
            buffers.clear(&mut cmds);
        }
        let views = materials.map(|m| m.views(gpu)).unwrap_or_default();
        let materials = materials.map(|m| m.bindings(&views));
        let bindings = StreamBindings {
            header: &buffers.header,
            rays: &buffers.rays,
            hits: &buffers.hits,
            surfaces: buffers.surfaces.as_ref(),
            origins: buffers.origins.as_ref(),
        };
        tracer.record(
            &gpu.device,
            &mut cmds,
            bindings,
            scene.map(Scene::rays),
            materials,
        );
        // The surfaces of the hits that are the meshes', as `stream::trace`
        // adds the tracer's surface pass after every trace.
        surfaces_of(
            gpu,
            class,
            frame,
            &mut cmds,
            bindings,
            scene.map(Scene::hits),
            materials,
            scene.map(|s| &s.programs),
            SurfaceDetail::Full,
        );
        if let Some(surfaces) = &buffers.surfaces {
            tracer.record_way(&gpu.device, &mut cmds, surfaces);
        }
    }
    gpu.queue.submit([encoder.finish()]);
    Traced {
        hits: read(gpu, &buffers.hits),
        surfaces: buffers
            .surfaces
            .as_ref()
            .map(|s| read(gpu, s))
            .unwrap_or_default(),
    }
}

/// The hit programs of these tests' device (one set, as a graph shares
/// them).
fn hit_programs(gpu: &Gpu) -> Arc<HitPrograms> {
    static PROGRAMS: std::sync::OnceLock<Arc<HitPrograms>> = std::sync::OnceLock::new();
    PROGRAMS
        .get_or_init(|| Arc::new(HitPrograms::new(&gpu.device, &gpu.queue, None)))
        .clone()
}

/// Records the meshes' surface passes of a stream of `class` at `detail`
/// (nothing for an occlusion stream), its rows naming `programs` (every
/// program compiled first: a test has no frames to wait over).
#[allow(clippy::too_many_arguments)]
fn surfaces_of(
    gpu: &Gpu,
    class: RayClass,
    frame: u64,
    cmds: &mut helio_core::CommandRecorder<'_>,
    bindings: StreamBindings<'_>,
    scene: Option<MeshHitScene<'_>>,
    materials: Option<(&wgpu::Buffer, helio_mats::MaterialTextureBindings<'_>)>,
    programs: Option<&MaterialPrograms>,
    detail: SurfaceDetail,
) -> usize {
    if class != RayClass::Nearest {
        return 0;
    }
    let shared = hit_programs(gpu);
    let mut surfaces = MeshHitSurfaces::new(&gpu.device, shared.clone(), detail, MESHES);
    let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
        gpu.queue.write_buffer(buffer, offset, bytes)
    };
    // Ask once (starting the compiles), wait for them, ask again.
    surfaces
        .dispatch()
        .set_programs(&gpu.device, programs, write);
    shared.wait();
    surfaces
        .dispatch()
        .set_programs(&gpu.device, programs, write);
    surfaces.write_frame(frame, |buffer, bytes| {
        gpu.queue.write_buffer(buffer, 0, bytes)
    });
    surfaces.record(&gpu.device, cmds, bindings, scene, materials);
    surfaces.dispatch().bin_count()
}

// ── The CPU reference ───────────────────────────────────────────────────────

/// A ray's nearest opaque hit on the CPU: its quad, triangle, distance and
/// barycentrics (of the second and third corners).
#[derive(Clone, Copy)]
struct Reference {
    quad: usize,
    primitive: u32,
    t: f32,
    bary: Vec2,
}

/// Möller-Trumbore, both faces.
fn intersect(o: Vec3, d: Vec3, [a, b, c]: [Vec3; 3]) -> Option<(f32, Vec2)> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let s = o - a;
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    let t = e2.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0).then_some((t, Vec2::new(u, v)))
}

fn triangle(q: &Quad, primitive: u32) -> [Vec3; 3] {
    let corners = q.corners();
    let i = &QUAD_INDICES[primitive as usize * 3..primitive as usize * 3 + 3];
    [0, 1, 2].map(|k| q.transform.transform_point3(corners[i[k] as usize]))
}

/// The ray's nearest hit, and whether it is unambiguous: no hit (of those
/// up to the nearest) within rounding of a triangle's edge, and none of
/// another triangle within rounding of the nearest's distance, where the GPU
/// may rightly take either.
fn nearest(quads: &[Quad], r: &SceneRay) -> (Option<Reference>, bool) {
    let (o, d) = (Vec3::from(r.origin), Vec3::from(r.dir));
    let mask = r.mask();
    let mut found = Vec::new();
    for (k, q) in quads.iter().enumerate() {
        if q.mask & mask == 0 || !r.sees_space(q.space) {
            continue;
        }
        for primitive in 0..2 {
            if let Some((t, bary)) = intersect(o, d, triangle(q, primitive)) {
                if t <= r.t_max {
                    found.push(Reference {
                        quad: k,
                        primitive,
                        t,
                        bary,
                    });
                }
            }
        }
    }
    let Some(best) = found.iter().min_by(|a, b| a.t.total_cmp(&b.t)) else {
        return (None, true);
    };
    let tolerance = 1e-4 * best.t + 1e-5;
    let clear = found.iter().all(|h| {
        let margin = h.bary.x.min(h.bary.y).min(1.0 - h.bary.x - h.bary.y);
        let same = h.quad == best.quad && h.primitive == best.primitive;
        (h.t > best.t + tolerance || margin > 1e-4) && (same || h.t > best.t + tolerance)
    }) && r.t_max > best.t + tolerance;
    (Some(*best), clear)
}

/// The normals the surface must hold (shading, face, on the side the ray
/// met) and whether the ray met a single-sided surface's back.
fn expected_normals(q: &Quad, primitive: u32, dir: Vec3) -> (Vec3, Vec3, bool) {
    let [a, b, c] = triangle(q, primitive);
    let mut face = (b - a).cross(c - a).normalize();
    let linear = Mat3::from_mat4(q.transform);
    let local = if q.proxy() {
        q.u.cross(q.v).normalize()
    } else {
        q.normal.unwrap_or(Vec3::ZERO)
    };
    let mut shading = linear.inverse().transpose() * local;
    shading = if shading.length_squared() < 1e-8 {
        -dir
    } else {
        shading.normalize()
    };
    if face.dot(shading) < 0.0 {
        face = -face;
    }
    if q.flags & RAY_INSTANCE_TWO_SIDED != 0 && face.dot(dir) > 0.0 {
        face = -face;
        shading = -shading;
    }
    let inside = face.dot(dir) > 0.0;
    if inside {
        face = -face;
        shading = -shading;
    }
    let n = if shading.dot(dir) < 0.0 {
        shading
    } else {
        face
    };
    (n, face, inside)
}

fn angle(a: Vec3, b: Vec3) -> f32 {
    a.cross(b).length().atan2(a.dot(b))
}

/// `hit` and `surface` are the meshes' answer for `r`.
fn check_hit(
    quads: &[Quad],
    rows: &[helio_mats::GpuMaterial],
    k: usize,
    r: &SceneRay,
    hit: &SceneHit,
    surface: &SceneSurface,
) {
    let (want, clear) = nearest(quads, r);
    if !clear {
        return;
    }
    let Some(want) = want else {
        assert_eq!(*hit, SceneHit::default(), "ray {k}: no hit expected");
        return;
    };
    let q = &quads[want.quad];
    let dir = Vec3::from(r.dir);
    assert_eq!(hit.tracer(), MESHES, "ray {k}: {hit:?}");
    assert!(
        (hit.t - want.t).abs() <= 1e-4 * want.t + 1e-5,
        "ray {k}: t {} want {}",
        hit.t,
        want.t
    );
    assert_eq!(payload::row(hit), want.quad as u32, "ray {k}");
    assert_eq!(payload::primitive(hit), want.primitive, "ray {k}");
    let bary = Vec2::from(payload::barycentrics(hit));
    assert!(
        (bary - want.bary).abs().max_element() < 1e-3,
        "ray {k}: barycentrics {bary} want {}",
        want.bary
    );
    let (n, face, inside) = expected_normals(q, want.primitive, dir);
    assert_eq!(hit.inside(), inside, "ray {k}: inside");
    let got_n = Vec3::from(stream::unpack_unit(surface.normal));
    let got_face = Vec3::from(stream::unpack_unit(surface.face));
    assert!(angle(got_n, n) < 1e-3, "ray {k}: normal {got_n} want {n}");
    assert!(
        angle(got_face, face) < 1e-3,
        "ray {k}: face {got_face} want {face}"
    );
    let [r_, g, b, metallic] = surface.base_color();
    let want_rows = rows[q.material as usize];
    assert!(
        (Vec3::new(r_, g, b) - q.base_color).abs().max_element() <= 0.5 / 255.0 + 1e-6,
        "ray {k}: base colour {:?} want {}",
        [r_, g, b],
        q.base_color
    );
    assert!(
        (metallic - want_rows.roughness_metallic[1]).abs() <= 0.5 / 255.0 + 1e-6,
        "ray {k}: metallic {metallic}"
    );
    assert!(
        (surface.roughness() - want_rows.roughness_metallic[0]).abs() <= 0.5 / 255.0 + 1e-6,
        "ray {k}: roughness {}",
        surface.roughness()
    );
    assert_eq!(surface.transmission(), [0.0; 3], "ray {k}");
    let emissive = Vec3::from(stream::unpack_radiance(surface.emissive));
    assert!(
        (emissive - q.emissive).abs().max_element() <= q.emissive.max_element() / 256.0 + 1e-6,
        "ray {k}: emission {emissive} want {}",
        q.emissive
    );
}

/// A deterministic stream of numbers in [0, 1).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn in_box(&mut self, half: f32) -> Vec3 {
        Vec3::new(self.next(), self.next(), self.next()) * (2.0 * half) - half
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

/// Quads placed by rotations, non-uniform scales and translations, some
/// single-sided and met from behind, one two-sided, one without vertex
/// normals; rays from all around: every hit is the CPU's nearest, and its
/// surface the instance's, with normals on the side the ray met.
#[test]
fn nearest_hits_and_surfaces_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let rows = [material(0.5, 0.0), material(0.2, 1.0), material(0.9, 0.3)];
    let quads = vec![
        Quad {
            base_color: Vec3::new(0.8, 0.1, 0.1),
            transform: Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 0.5, 1.0),
                Quat::from_rotation_x(0.7),
                Vec3::new(0.0, 0.0, -1.5),
            ),
            ..Default::default()
        },
        Quad {
            base_color: Vec3::new(0.1, 0.7, 0.2),
            emissive: Vec3::new(3.0, 1.5, 0.25),
            material: 1,
            transform: Mat4::from_scale_rotation_translation(
                Vec3::new(0.7, 1.6, 1.0),
                Quat::from_rotation_y(1.2) * Quat::from_rotation_z(0.4),
                Vec3::new(1.2, 0.3, 0.5),
            ),
            ..Default::default()
        },
        Quad {
            base_color: Vec3::new(0.2, 0.3, 0.9),
            flags: RAY_INSTANCE_TWO_SIDED,
            material: 2,
            transform: Mat4::from_scale_rotation_translation(
                Vec3::new(1.0, 1.0, 3.0),
                Quat::from_rotation_y(-0.9),
                Vec3::new(-1.3, -0.2, 0.4),
            ),
            ..Default::default()
        },
        Quad {
            // No vertex normals: two-sided to its rays.
            normal: None,
            base_color: Vec3::splat(0.9),
            transform: Mat4::from_rotation_translation(
                Quat::from_rotation_x(-1.4),
                Vec3::new(0.2, -1.6, 0.0),
            ),
            ..Default::default()
        },
    ];
    let scene = scene(gpu, &quads);
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let mut lcg = Lcg(7);
    let rays: Vec<SceneRay> = (0..4096)
        .map(|_| {
            let origin = lcg.in_box(5.0);
            let target = lcg.in_box(1.8);
            ray(origin, target - origin, 50.0, 0.0, MASK_ALL)
        })
        .collect();
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        rays.len() as u32,
        None,
        None,
        Some(&scene),
        Some(&table),
        1,
    );
    let (mut hits, mut insides) = (0, 0);
    for (k, r) in rays.iter().enumerate() {
        check_hit(&quads, &rows, k, r, &traced.hits[k], &traced.surfaces[k]);
        hits += usize::from(traced.hits[k].t > 0.0);
        insides += usize::from(traced.hits[k].inside());
    }
    eprintln!("{hits} hits of {}, {insides} from inside", rays.len());
    assert!(
        hits > 1000 && insides > 100,
        "{hits} hits, {insides} inside"
    );
}

/// A stream past the widest dispatch along x (65,535 workgroups: 4,194,240
/// rays) is answered whole: its header wraps into y, and the meshes' trace,
/// hit binning and surface kernels read each row by `ray_stream_row`. Three
/// rows of y, the last partly filled; every ray meets the quad. A device that
/// binds too little for that many rows gets what it can hold: two rows of y.
#[test]
fn a_stream_past_the_widest_dispatch_is_answered_whole() {
    let Some(gpu) = gpu() else { return };
    let row = stream::ROW_GROUPS * stream::GROUP;
    let wanted = 2 * row + 1000;
    assert!(wanted > 65_535 * stream::GROUP);
    // The surfaces are a stream's widest rows.
    let bound = gpu.device.limits().max_storage_buffer_binding_size;
    let held = bound / std::mem::size_of::<SceneSurface>() as u64;
    let count = u64::from(wanted).min(held) as u32;
    assert!(count > row, "the rows wrap into y");
    let quads = [Quad::default()];
    let rows = [material(0.5, 0.0)];
    let scene = scene(gpu, &quads);
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let rays: Vec<SceneRay> = (0..count)
        .map(|n| {
            let at = Vec3::new(
                (n % 1024) as f32 / 1024.0 - 0.5,
                (n / 1024 % 1024) as f32 / 1024.0 - 0.5,
                0.0,
            );
            ray(at + Vec3::Z * 2.0, -Vec3::Z, 10.0, 0.0, MASK_ALL)
        })
        .collect();
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        count,
        None,
        None,
        Some(&scene),
        Some(&table),
        1,
    );
    let unanswered: Vec<usize> = (0..count as usize)
        .filter(|&k| {
            let hit = &traced.hits[k];
            !(hit.t > 1.99
                && hit.t < 2.01
                && hit.tracer() == MESHES
                && traced.surfaces[k].base_color != 0)
        })
        .collect();
    assert!(
        unanswered.is_empty(),
        "{} of {count} rows unanswered, the first {:?}",
        unanswered.len(),
        &unanswered[..unanswered.len().min(8)]
    );
}

/// A quad 2 m down the rays: a row already holding a nearer hit (another
/// tracer's, 1 m) keeps it and its surface; one holding a farther hit (5 m)
/// takes the meshes'.
#[test]
fn the_nearer_of_the_row_s_hit_and_the_meshes_stands() {
    let Some(gpu) = gpu() else { return };
    let quads = [Quad {
        base_color: Vec3::new(0.25, 0.5, 0.75),
        ..Default::default()
    }];
    let scene = scene(gpu, &quads);
    let rows = [material(0.5, 0.0)];
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let rays: Vec<SceneRay> = (0..64)
        .map(|k| {
            let x = (k % 8) as f32 * 0.2 - 0.7;
            let y = (k / 8) as f32 * 0.2 - 0.7;
            ray(Vec3::new(x, y, 2.0), Vec3::NEG_Z, 100.0, 0.0, MASK_ALL)
        })
        .collect();
    let other = |t: f32| SceneHit {
        t,
        a: (7 << 28) | 12345,
        b: 9,
        c: 10,
    };
    let held: Vec<SceneHit> = (0..64)
        .map(|k| other(if k % 2 == 0 { 1.0 } else { 5.0 }))
        .collect();
    let sentinel = SceneSurface {
        normal: 1,
        face: 2,
        base_color: 3,
        params: 4,
        emissive: 5,
        specular: 6,
        subsurface: 7,
        anisotropy: 8,
        way: 9,
    };
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        64,
        Some(&held),
        Some(&vec![sentinel; 64]),
        Some(&scene),
        Some(&table),
        1,
    );
    for k in 0..64 {
        let (hit, surface) = (&traced.hits[k], &traced.surfaces[k]);
        if k % 2 == 0 {
            assert_eq!(*hit, held[k], "ray {k}: the nearer hit replaced");
            assert_eq!(
                *surface, sentinel,
                "ray {k}: the nearer hit's surface replaced"
            );
        } else {
            check_hit(&quads, &rows, k, &rays[k], hit, surface);
            assert!((hit.t - 2.0).abs() < 1e-4, "ray {k}: {hit:?}");
        }
    }
}

/// A static quad and a movable one behind it: a ray stops at neither past
/// its length, sees only the casters its mask holds, and a row with no ray
/// (length 0) or past the header's count is left as it was.
#[test]
fn length_masks_and_count_bound_what_a_ray_meets() {
    let Some(gpu) = gpu() else { return };
    let quads = [
        Quad {
            base_color: Vec3::new(1.0, 0.0, 0.0),
            mask: MASK_STATIC,
            ..Default::default()
        },
        Quad {
            base_color: Vec3::new(0.0, 1.0, 0.0),
            mask: MASK_MOVABLE,
            transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0)),
            ..Default::default()
        },
    ];
    let scene = scene(gpu, &quads);
    let rows = [material(0.5, 0.0)];
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let down = |t_max: f32, mask: u8| ray(Vec3::new(0.1, 0.2, 2.0), Vec3::NEG_Z, t_max, 0.0, mask);
    let rays = [
        down(1.5, MASK_ALL),      // short of both
        down(2.5, MASK_ALL),      // the static one at 2
        down(10.0, MASK_STATIC),  // the static one
        down(10.0, MASK_MOVABLE), // past the static one, the movable at 3
        down(2.5, MASK_MOVABLE),  // short of the movable one
        down(0.0, MASK_ALL),      // no ray
        down(10.0, MASK_ALL),     // past the count
        down(10.0, MASK_ALL),     // past the count
    ];
    let sentinel = SceneHit {
        t: 0.0,
        a: 0,
        b: 0xabcd,
        c: 0x1234,
    };
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        6,
        Some(&[sentinel; 8]),
        None,
        Some(&scene),
        Some(&table),
        1,
    );
    let t = |k: usize| traced.hits[k].t;
    assert_eq!(traced.hits[0], sentinel);
    assert!((t(1) - 2.0).abs() < 1e-4 && payload::row(&traced.hits[1]) == 0);
    assert!((t(2) - 2.0).abs() < 1e-4 && payload::row(&traced.hits[2]) == 0);
    assert!((t(3) - 3.0).abs() < 1e-4 && payload::row(&traced.hits[3]) == 1);
    assert_eq!(traced.hits[4], sentinel);
    assert_eq!(traced.hits[5], sentinel);
    assert_eq!(traced.hits[6], sentinel);
    assert_eq!(traced.hits[7], sentinel);
    for k in [1, 2, 3] {
        check_hit(
            &quads,
            &rows,
            k,
            &rays[k],
            &traced.hits[k],
            &traced.surfaces[k],
        );
    }
}

/// A frame without a TLAS: every row as it was.
#[test]
fn a_frame_without_a_tlas_leaves_the_rows() {
    let Some(gpu) = gpu() else { return };
    let rays = [ray(Vec3::Z, Vec3::NEG_Z, 10.0, 0.0, MASK_ALL); 4];
    let held = [SceneHit {
        t: 0.0,
        a: 0,
        b: 1,
        c: 2,
    }; 4];
    for class in [RayClass::Nearest, RayClass::Occlusion] {
        let traced = trace(gpu, class, &rays, 4, Some(&held), None, None, None, 1);
        assert_eq!(traced.hits, held, "{class:?}");
    }
}

/// A double-sided cut-out whose left half is leaves (alpha 1) and right
/// half holes (alpha 0) over an opaque floor: a fine ray stops on the
/// cut-out over the leaves only (with the cut-out's surface), and reaches
/// the floor through the holes. Coarse rays through a checker of leaves
/// and holes, whose far mips average to alpha 0.5, stop on about half
/// (stochastic past the finest mip), where a fixed cutoff would take every
/// one for leaves.
#[test]
fn cut_outs_stop_rays_only_where_their_alpha_passes() {
    let Some(gpu) = gpu() else { return };
    let cut_out = |uv: f32| Quad {
        flags: RAY_INSTANCE_MASKED | RAY_INSTANCE_TWO_SIDED,
        material: 0,
        uv,
        base_color: Vec3::new(0.0, 0.0, 0.0),
        ..Default::default()
    };
    let floor = Quad {
        corner: Vec3::new(-50.0, -50.0, 0.0),
        u: Vec3::X * 100.0,
        v: Vec3::Y * 100.0,
        material: 1,
        base_color: Vec3::splat(0.6),
        transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0)),
        ..Default::default()
    };
    // Fine rays: the left half of the texture leaves.
    let texture = alpha_texture(gpu, 64, |x, _| if x < 32 { 255 } else { 0 });
    let rows = cut_out_rows();
    let quads = [cut_out(1.0), floor.clone()];
    let table = cut_out_materials(gpu, &quads, &texture);
    let fine = scene(gpu, &quads);
    let rays: Vec<SceneRay> = (0..64)
        .map(|k| {
            // Clear of the halves' border (x 0) and of the quad's edges.
            let x = if k % 2 == 0 { -0.5 } else { 0.5 } + (k / 2) as f32 * 0.01;
            ray(Vec3::new(x, 0.3, 2.0), Vec3::NEG_Z, 100.0, 0.0, MASK_ALL)
        })
        .collect();
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        64,
        None,
        None,
        Some(&fine),
        Some(&table),
        1,
    );
    for (k, hit) in traced.hits.iter().enumerate() {
        let leaves = rays[k].origin[0] < 0.0;
        let (t, row) = if leaves { (2.0, 0) } else { (3.0, 1) };
        assert!(
            (hit.t - t).abs() < 1e-4 && payload::row(hit) == row,
            "ray {k} at x {}: {hit:?}",
            rays[k].origin[0]
        );
        let roughness = traced.surfaces[k].roughness();
        assert!((roughness - rows[row as usize].roughness_metallic[0]).abs() < 0.01);
    }
    // Coarse rays: a checker of 8-texel leaves and holes, tiled every 0.1 m,
    // seen by rays a metre wide at the cut-out.
    let texture = alpha_texture(
        gpu,
        64,
        |x, y| {
            if (x / 8 + y / 8) % 2 == 0 {
                255
            } else {
                0
            }
        },
    );
    let quads = [cut_out(20.0), floor];
    let table = cut_out_materials(gpu, &quads, &texture);
    let coarse = scene(gpu, &quads);
    let mut lcg = Lcg(3);
    let rays: Vec<SceneRay> = (0..4096)
        .map(|_| {
            let p = Vec3::new(lcg.next() * 1.6 - 0.8, lcg.next() * 1.6 - 0.8, 2.0);
            ray(p, Vec3::NEG_Z, 100.0, 0.5, MASK_ALL)
        })
        .collect();
    let stopped = |frame| {
        let traced = trace(
            gpu,
            RayClass::Nearest,
            &rays,
            rays.len() as u32,
            None,
            None,
            Some(&coarse),
            Some(&table),
            frame,
        );
        traced
            .hits
            .iter()
            .filter(|hit| payload::row(hit) == 0 && hit.t > 0.0)
            .count() as f32
            / rays.len() as f32
    };
    let (first, second) = (stopped(1), stopped(2));
    eprintln!("coarse rays stopped by the checker: {first} and {second} on two frames");
    assert!((first - 0.5).abs() < 0.1, "{first}");
    assert!((second - 0.5).abs() < 0.1, "{second}");
}

/// A ray that crossed more cut-outs than it tests is not blocked by that: 18 cards, a quarter of each
/// leaves, crossed through their holes let three quarters past each of the last two. An occlusion ray
/// is dimmed by that much, a nearest ray stops that often and else reaches the floor.
#[test]
fn a_ray_past_many_holes_is_dimmed_by_what_the_rest_cover() {
    let Some(gpu) = gpu() else { return };
    const CARDS: usize = 18;
    let mut quads: Vec<Quad> = (0..CARDS)
        .map(|k| Quad {
            flags: RAY_INSTANCE_MASKED | RAY_INSTANCE_TWO_SIDED,
            transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.05 * k as f32)),
            ..Default::default()
        })
        .collect();
    let texture = alpha_texture(gpu, 64, |x, _| if x < 16 { 255 } else { 0 });
    let through = 0.75_f32.powi(2);
    let rays: Vec<SceneRay> = (0..4096)
        .map(|k| {
            ray(
                Vec3::new(0.2 + (k % 64) as f32 * 0.01, (k / 64) as f32 * 0.01, 3.0),
                Vec3::NEG_Z,
                10.0,
                0.0,
                MASK_ALL,
            )
        })
        .collect();
    let table = cut_out_materials(gpu, &quads, &texture);
    let cards = scene(gpu, &quads);
    let count = rays.len() as u32;
    let dimmed = trace(
        gpu,
        RayClass::Occlusion,
        &rays,
        count,
        None,
        None,
        Some(&cards),
        Some(&table),
        1,
    );
    for (k, hit) in dimmed.hits.iter().enumerate() {
        assert!(hit.t <= 0.0, "ray {k} is blocked: {hit:?}");
        let stopped = (hit.b & 1023) as f32 / 1023.0;
        assert!(
            (stopped - (1.0 - through)).abs() < 0.01,
            "ray {k}: {stopped} stopped"
        );
    }
    quads.push(Quad {
        material: 1,
        transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0)),
        ..Default::default()
    });
    let table = cut_out_materials(gpu, &quads, &texture);
    let floored = scene(gpu, &quads);
    let met = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        count,
        None,
        None,
        Some(&floored),
        Some(&table),
        1,
    );
    let floor = met
        .hits
        .iter()
        .filter(|hit| (hit.t - 4.0).abs() < 1e-3)
        .count() as f32
        / count as f32;
    eprintln!("{floor} of the rays reach the floor, {through} expected");
    assert!((floor - through).abs() < 0.05, "{floor}");
}

/// The sheet's tint in [`occlusion_scene`].
const SHEET_TINT: Vec3 = Vec3::new(0.5, 0.25, 1.0);

/// Occlusion rays through a tinted sheet, a sheet then an opaque quad, a
/// cut-out's holes and its leaves, a row another tracer tinted already, one
/// it blocked, and a ray whose mask sees none of them: the scene, its
/// materials, the rays and their rows before the meshes trace them.
fn occlusion_scene(gpu: &Gpu) -> (Scene, Materials, Vec<SceneRay>, Vec<SceneHit>) {
    let tint = SHEET_TINT;
    let at = |x: f32, z: f32, half: f32| {
        Mat4::from_translation(Vec3::new(x, 0.0, z)) * Mat4::from_scale(Vec3::new(half, 1.0, 1.0))
    };
    let texture = alpha_texture(gpu, 64, |x, _| if x < 32 { 255 } else { 0 });
    let quads = [
        // The sheet over x in [-3, -1].
        Quad {
            transmission: tint,
            transform: at(-2.0, 0.0, 1.0),
            ..Default::default()
        },
        // An opaque quad under it, over x in [-1.75, -1.25].
        Quad {
            material: 1,
            transform: at(-1.5, -1.0, 0.25),
            ..Default::default()
        },
        // The cut-out over x in [1, 3]: leaves on [1, 2], holes on [2, 3].
        Quad {
            flags: RAY_INSTANCE_MASKED | RAY_INSTANCE_TWO_SIDED,
            transform: at(2.0, 0.0, 1.0),
            ..Default::default()
        },
    ];
    let table = cut_out_materials(gpu, &quads, &texture);
    let scene = scene(gpu, &quads);
    let down = |x: f32, mask: u8| ray(Vec3::new(x, 0.1, 2.0), Vec3::NEG_Z, 10.0, 0.0, mask);
    let rays = [
        down(-2.5, MASK_ALL),
        down(-1.5, MASK_ALL),
        down(2.5, MASK_ALL),
        down(1.5, MASK_ALL),
        down(-2.5, MASK_ALL),
        down(-2.5, MASK_ALL),
        down(-2.5, MASK_MOVABLE),
    ];
    let clear = SceneHit::default();
    // Another tracer let half of each channel through.
    let half = SceneHit {
        t: 0.0,
        a: 0,
        b: 512 | (512 << 10) | (512 << 20),
        c: 0,
    };
    let blocked = SceneHit {
        t: 1.0,
        a: 0,
        b: 1023 | (1023 << 10) | (1023 << 20),
        c: 0,
    };
    let held = vec![clear, clear, clear, clear, half, blocked, clear];
    (scene, table, rays.to_vec(), held)
}

/// [`occlusion_scene`]'s rays traced from rows `held`.
fn trace_occlusion(
    gpu: &Gpu,
    scene: &Scene,
    table: &Materials,
    rays: &[SceneRay],
    held: &[SceneHit],
) -> Traced {
    trace(
        gpu,
        RayClass::Occlusion,
        rays,
        rays.len() as u32,
        Some(held),
        None,
        Some(scene),
        Some(table),
        1,
    )
}

/// [`occlusion_scene`]'s rays: each row lets through what the row let
/// through times what the meshes do.
#[test]
fn occlusion_rows_multiply_what_the_meshes_let_through() {
    let Some(gpu) = gpu() else { return };
    let tint = SHEET_TINT;
    let (scene, table, rays, held) = occlusion_scene(gpu);
    let clear = SceneHit::default();
    let blocked = held[5];
    let traced = trace_occlusion(gpu, &scene, &table, &rays, &held);
    let through = |k: usize| Vec3::from(traced.hits[k].through());
    let near = |k: usize, want: Vec3| {
        assert!(
            (through(k) - want).abs().max_element() < 2.0 / 1023.0,
            "ray {k}: {} want {want}",
            through(k)
        );
    };
    near(0, tint);
    assert!(
        traced.hits[0].t <= 0.0,
        "the sheet blocked: {:?}",
        traced.hits[0]
    );
    assert!(traced.hits[1].t > 0.0, "{:?}", traced.hits[1]);
    near(1, Vec3::ZERO);
    assert_eq!(traced.hits[2], clear, "through the holes");
    assert!(
        traced.hits[3].t > 0.0,
        "the leaves let light by: {:?}",
        traced.hits[3]
    );
    near(4, tint * (1.0 - 512.0 / 1023.0));
    assert_eq!(traced.hits[5], blocked);
    assert_eq!(
        traced.hits[6], clear,
        "a movable-only ray met static casters"
    );
}

/// Nearest-hit rays pass sheets and their rows say what those let through
/// of the light coming back: the sheets before the ray's hit alone, whichever
/// tracer found it (another's tint kept), along the whole ray where it hit
/// nothing (the sky through a window).
#[test]
fn nearest_rows_say_what_the_glass_on_their_way_lets_through() {
    let Some(gpu) = gpu() else { return };
    let at = |x: f32, z: f32| Mat4::from_translation(Vec3::new(x, 0.0, z));
    let quads = [
        // A pane at x 0, two at x 3; opaque quads one metre behind their left
        // halves.
        Quad {
            transmission: SHEET_TINT,
            transform: at(0.0, 0.0),
            ..Default::default()
        },
        Quad {
            transmission: SHEET_TINT,
            transform: at(3.0, 0.0),
            ..Default::default()
        },
        Quad {
            transmission: SHEET_TINT,
            transform: at(3.0, -0.5),
            ..Default::default()
        },
        Quad {
            transform: at(-1.0, -1.0),
            ..Default::default()
        },
        Quad {
            transform: at(2.0, -1.0),
            ..Default::default()
        },
    ];
    let table = materials(gpu, &[material(0.5, 0.0)]);
    let scene = scene(gpu, &quads);
    let from = |x: f32, z: f32, mask: u8| ray(Vec3::new(x, 0.1, z), Vec3::NEG_Z, 10.0, 0.0, mask);
    let clear = SceneHit::default();
    let other = |t: f32| SceneHit {
        t,
        a: 1 << 28,
        b: 7,
        c: 9,
    };
    let half = 512 | (512 << 10) | (512 << 20);
    let one = Vec3::ONE;
    let left = 1.0 - 512.0 / 1023.0;
    // The ray, its row before the meshes trace it, what its way lets
    // through, and where it ends (0: nowhere).
    let cases = [
        (from(-0.5, 2.0, MASK_ALL), clear, SHEET_TINT, 3.0),
        (from(0.5, 2.0, MASK_ALL), clear, SHEET_TINT, 0.0),
        (
            from(2.5, 2.0, MASK_ALL),
            clear,
            SHEET_TINT * SHEET_TINT,
            3.0,
        ),
        (
            from(3.5, 2.0, MASK_ALL),
            clear,
            SHEET_TINT * SHEET_TINT,
            0.0,
        ),
        // It starts behind the pane.
        (from(-0.5, -0.25, MASK_ALL), clear, one, 0.75),
        // Another tracer's hit before the pane, and between it and the quad
        // (that kind's own glass let half through).
        (from(-0.5, 2.0, MASK_ALL), other(1.5), one * left, 1.5),
        (
            from(-0.5, 2.0, MASK_ALL),
            other(2.5),
            SHEET_TINT * left,
            2.5,
        ),
        // It sees no static caster.
        (from(-0.5, 2.0, MASK_MOVABLE), clear, one, 0.0),
    ];
    let rays = cases.map(|case| case.0);
    let held = cases.map(|case| case.1);
    let kept = SceneSurface {
        base_color: 0x0102_0304,
        way: half,
        ..Default::default()
    };
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        rays.len() as u32,
        Some(&held),
        Some(&[kept; 8]),
        Some(&scene),
        Some(&table),
        1,
    );
    for (k, (_, held, want, end)) in cases.into_iter().enumerate() {
        let (hit, surface) = (&traced.hits[k], &traced.surfaces[k]);
        assert!((hit.t - end).abs() < 1e-3, "ray {k} ends at {}", hit.t);
        let way = Vec3::from(way_through(hit, surface));
        assert!(
            (way - want).abs().max_element() < 2.0 / 1023.0,
            "ray {k}: {way} want {want}"
        );
        if held.t > 0.0 {
            assert_eq!(*hit, held, "ray {k}: the other tracer's hit");
            assert_eq!(surface.base_color, kept.base_color, "ray {k}");
        }
    }
}

/// [`occlusion_scene`]'s rows asking about a light for a ray leaving a
/// surface (`SceneHit::ask`, the ray-stream contract): the meshes' answer
/// (`t`, `b`) is the unseeded rows', row for row, and the question (`a`,
/// `c`) is the consumer's as seeded, whether the meshes stopped the ray,
/// tinted it, let it by or found it blocked already.
#[test]
fn occlusion_rows_keep_the_light_and_origin_they_ask_about() {
    let Some(gpu) = gpu() else { return };
    let (scene, table, rays, held) = occlusion_scene(gpu);
    let traced = trace_occlusion(gpu, &scene, &table, &rays, &held);
    let seeded: Vec<SceneHit> = held
        .iter()
        .enumerate()
        .map(|(k, row)| {
            let k = k as u32;
            let origin = ((k % 15 + 1) << 28) | (SceneHit::PAYLOAD - k);
            SceneHit {
                t: row.t,
                b: row.b,
                ..SceneHit::ask(0xf000_0000 | (0x0abc_def0 + k), origin)
            }
        })
        .collect();
    let asked = trace_occlusion(gpu, &scene, &table, &rays, &seeded);
    for (k, (row, seed)) in asked.hits.iter().zip(&seeded).enumerate() {
        assert_eq!(
            (row.a, row.c),
            (seed.a, seed.c),
            "ray {k}: the light and origin it asked about"
        );
        assert_eq!(
            (row.t, row.b),
            (traced.hits[k].t, traced.hits[k].b),
            "ray {k}: the answer"
        );
    }
}

/// A virtual-geometry instance traced through its proxy (the proxy pool's
/// triangles, no vertex normals): its hits' normals are its face's, on the
/// side the ray met, and its back is an inside.
#[test]
fn a_proxy_instance_is_traced_by_its_face() {
    let Some(gpu) = gpu() else { return };
    let quads = [
        Quad {
            flags: RAY_INSTANCE_PROXY,
            base_color: Vec3::new(0.3, 0.6, 0.1),
            emissive: Vec3::new(0.0, 2.0, 0.0),
            transform: Mat4::from_scale_rotation_translation(
                Vec3::new(1.5, 0.5, 1.0),
                Quat::from_rotation_x(0.5),
                Vec3::new(0.0, 0.5, 0.0),
            ),
            ..Default::default()
        },
        // A plain mesh beside it: the two pools in one scene.
        Quad {
            transform: Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)),
            ..Default::default()
        },
    ];
    let scene = scene(gpu, &quads);
    let rows = [material(0.4, 0.0)];
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let mut lcg = Lcg(11);
    let rays: Vec<SceneRay> = (0..512)
        .map(|k| {
            let side = if k % 2 == 0 { 3.0 } else { -3.0 };
            let target = lcg.in_box(0.6) + Vec3::new(if k % 4 < 2 { 0.0 } else { 4.0 }, 0.5, 0.0);
            let origin = Vec3::new(target.x, target.y + 0.5, side);
            ray(origin, target - origin, 50.0, 0.0, MASK_ALL)
        })
        .collect();
    let traced = trace(
        gpu,
        RayClass::Nearest,
        &rays,
        rays.len() as u32,
        None,
        None,
        Some(&scene),
        Some(&table),
        1,
    );
    let mut proxy_hits = [0, 0];
    for (k, r) in rays.iter().enumerate() {
        check_hit(&quads, &rows, k, r, &traced.hits[k], &traced.surfaces[k]);
        if traced.hits[k].t > 0.0 && payload::row(&traced.hits[k]) == 0 {
            proxy_hits[usize::from(traced.hits[k].inside())] += 1;
        }
    }
    assert!(proxy_hits[0] > 30 && proxy_hits[1] > 30, "{proxy_hits:?}");
}

/// A mesh traced through a simplified copy (`RayInstance::copy_error`): a ray
/// from the drawn surface, which lies up to the error under the copy, does not
/// meet the copy there, whatever the instance's scale; it meets what stands
/// further on, and the copy itself from further away than its error. A ray that
/// goes down onto the copy meets it however near it starts: the foot of a wall
/// is that near the floor, and its light does not come from under it. A sheet
/// is left from either side, so its copy is passed going down too.
#[test]
fn a_ray_does_not_meet_the_copy_of_the_surface_it_leaves() {
    let Some(gpu) = gpu() else { return };
    let copy = |x: f32, scale: f32, error: f32| Quad {
        copy_error: error / scale,
        transform: Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::IDENTITY,
            Vec3::new(x, 0.0, 0.0),
        ),
        ..Default::default()
    };
    let quads = [
        copy(0.0, 1.0, 0.02),
        copy(100.0, 20.0, 0.02),
        // Exact: a surface under it is in its shadow.
        copy(200.0, 1.0, 0.0),
        // Something in the way, 1 m over the second.
        Quad {
            transform: Mat4::from_scale_rotation_translation(
                Vec3::splat(20.0),
                Quat::IDENTITY,
                Vec3::new(100.0, 0.0, 1.0),
            ),
            ..Default::default()
        },
        // A leaf: a cut-out, there all over.
        Quad {
            flags: RAY_INSTANCE_MASKED | RAY_INSTANCE_TWO_SIDED,
            ..copy(300.0, 1.0, 0.02)
        },
    ];
    let scene = scene(gpu, &quads);
    let rows = [material(0.4, 0.0)];
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let up = Vec3::new(0.7, 0.1, 0.5).normalize();
    let from = |x: f32, z: f32, dir: Vec3| ray(Vec3::new(x, 0.1, z), dir, 50.0, 0.0, MASK_ALL);
    let down = Vec3::new(up.x, up.y, -up.z);
    // Each ray and how far it gets (none: past everything).
    let way = |height: f32| Some(height / up.z);
    let cases = [
        (from(0.0, -0.01, up), None),
        (from(0.0, 0.01, down), way(0.01)),
        (from(100.0, 0.01, down), way(0.01)),
        (from(0.0, -0.05, up), way(0.05)),
        (from(100.0, -0.01, up), way(1.01)),
        (from(200.0, -0.01, up), way(0.01)),
        (from(300.0, -0.01, up), None),
        (from(300.0, 0.01, down), None),
        (from(300.0, 0.05, down), way(0.05)),
    ];
    let rays: Vec<SceneRay> = cases.iter().map(|(ray, _)| *ray).collect();
    for class in [RayClass::Nearest, RayClass::Occlusion] {
        let traced = trace(
            gpu,
            class,
            &rays,
            rays.len() as u32,
            None,
            None,
            Some(&scene),
            Some(&table),
            1,
        );
        for (k, (_, stop)) in cases.iter().enumerate() {
            let t = traced.hits[k].t;
            match stop {
                None => assert!(t <= 0.0, "ray {k} met its own surface's copy at {t}"),
                Some(at) => assert!((t - at).abs() < 1e-3, "ray {k} stopped at {t}, not {at}"),
            }
        }
    }
}

/// A ray that leaves its surface through the surface's own copy still meets what stands past it,
/// whichever of the two a traversal comes to first: a shadow ray ends at the first it meets.
#[test]
fn a_ray_past_its_own_copy_meets_what_stands_behind_it() {
    let Some(gpu) = gpu() else { return };
    let up = Vec3::new(0.7, 0.1, 0.5).normalize();
    let mut quads = Vec::new();
    let mut cases = Vec::new();
    for k in 0..64u32 {
        let x = 100.0 * k as f32;
        let height = 0.1 + 0.15 * (k % 16) as f32;
        let at = |z: f32, copy_error: f32| Quad {
            copy_error,
            transform: Mat4::from_scale_rotation_translation(
                Vec3::splat(20.0),
                Quat::IDENTITY,
                Vec3::new(x, 0.0, z),
            ),
            ..Default::default()
        };
        let mut pair = [at(0.0, 0.001), at(height, 0.0)];
        // The rows' order and a third of them alone, so that no one order of the tree does.
        if k % 2 == 1 {
            pair.reverse();
        }
        quads.extend(pair);
        if k % 3 == 0 {
            quads.push(at(-3.0, 0.0));
        }
        cases.push((
            ray(Vec3::new(x, 0.1, -0.01), up, 50.0, 0.0, MASK_ALL),
            (height + 0.01) / up.z,
        ));
    }
    let scene = scene(gpu, &quads);
    let table = materials(gpu, &quad_rows(&quads, &[material(0.4, 0.0)]));
    let rays: Vec<SceneRay> = cases.iter().map(|(ray, _)| *ray).collect();
    for class in [RayClass::Nearest, RayClass::Occlusion] {
        let traced = trace(
            gpu,
            class,
            &rays,
            rays.len() as u32,
            None,
            None,
            Some(&scene),
            Some(&table),
            1,
        );
        let wrong: Vec<_> = cases
            .iter()
            .enumerate()
            .filter(|(k, (_, at))| (traced.hits[*k].t - at).abs() >= 1e-3)
            .map(|(k, (_, at))| (k, traced.hits[k].t, *at))
            .collect();
        assert!(wrong.is_empty(), "{class:?}: ray, stopped, wall: {wrong:?}");
    }
}

/// The drawn surface of a virtual-geometry mesh is a cut of its own, off the mesh by up to
/// `RAY_DRAWN_ERROR` pixels, so an exact copy too stands over the pixels it is drawn under: a pixel's
/// ray passes it there within that many of its footprints, whatever the scale. A ray from a hit
/// (which lies on the copy), a mesh drawn exactly, and a ray without a footprint do not.
#[test]
fn a_pixel_s_ray_does_not_meet_the_mesh_its_cut_was_drawn_from() {
    let Some(gpu) = gpu() else { return };
    let at = |x: f32, scale: f32, flags: u32| Quad {
        flags,
        transform: Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::IDENTITY,
            Vec3::new(x, 0.0, 0.0),
        ),
        ..Default::default()
    };
    let cut = helio_mesh_api::RAY_INSTANCE_CUT;
    let quads = [at(0.0, 1.0, cut), at(100.0, 20.0, cut), at(200.0, 1.0, 0)];
    let scene = scene(gpu, &quads);
    let table = materials(gpu, &quad_rows(&quads, &[material(0.4, 0.0)]));
    let up = Vec3::new(0.7, 0.1, 0.5).normalize();
    // 8 cm wide footprints (a pixel at 100 m), 1.33 of them allowed: 10.6 cm.
    let from = |x: f32, depth: f32, width: f32| {
        let mut ray = ray(Vec3::new(x, 0.1, -depth), up, 50.0, 0.0, MASK_ALL);
        ray.cone = SceneRay::cone(width, 0.0, MASK_ALL);
        ray
    };
    let (pixel, hit) = (SceneHit::ORIGIN_SURFACE, 0u32);
    let cases = [
        (from(0.0, 0.08, 0.08), pixel, None),
        (from(100.0, 0.08, 0.08), pixel, None),
        (from(0.0, 0.2, 0.08), pixel, Some(0.2)),
        (from(0.0, 0.08, 0.0), pixel, Some(0.08)),
        (from(200.0, 0.08, 0.08), pixel, Some(0.08)),
        (from(0.0, 0.08, 0.08), hit, Some(0.08)),
    ];
    let rays: Vec<SceneRay> = cases.iter().map(|(ray, ..)| *ray).collect();
    let asked: Vec<SceneHit> = cases
        .iter()
        .map(|(_, origin, _)| SceneHit {
            t: 0.0,
            a: *origin,
            b: 0,
            c: 0,
        })
        .collect();
    for class in [RayClass::Nearest, RayClass::Occlusion] {
        let traced = trace_drawn(
            gpu,
            class,
            &rays,
            rays.len() as u32,
            Some(&asked),
            None,
            Some(&scene),
            Some(&table),
            1,
            1.33,
        );
        for (k, (_, _, stop)) in cases.iter().enumerate() {
            let t = traced.hits[k].t;
            match stop {
                None => assert!(
                    t <= 0.0,
                    "ray {k} met the mesh its surface was drawn from at {t}"
                ),
                Some(depth) => assert!(
                    (t - depth / up.z).abs() < 1e-3,
                    "ray {k} stopped at {t}, not {}",
                    depth / up.z
                ),
            }
        }
    }
}

/// A skinned instance is traced from the skin cache (`RAY_INSTANCE_SKINNED`):
/// its hit is where its pose put it and its surface's normal the skinned
/// one, not the rest mesh's; a new pose refits its deforming BLAS
/// (`Movability::Dynamic`) and the next stream sees it; an unchanged pose
/// records nothing; the policy's refit count makes the next change a
/// rebuild.
#[test]
fn a_skinned_instance_is_traced_where_its_pose_puts_it() {
    let Some(gpu) = gpu() else { return };
    // The rest mesh: a 2 m quad at z = 0 facing +z (UVs and normal from the
    // mesh pool), its corners in the skin cache at poses below.
    let rest = [
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(-1.0, 1.0, 0.0),
    ];
    let mut vertices = Vec::<u32>::new();
    for (p, [s, t]) in rest
        .iter()
        .zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0f32]])
    {
        vertices.extend_from_slice(&vertex_words(*p, [s, t], snorm8(Vec3::Z), 0));
    }
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST;
    let init = |label, contents: &[u8], usage| {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
    };
    let vertex_pool = init("mesh vertices", bytemuck::cast_slice(&vertices), usage);
    let index_pool = init("mesh indices", bytemuck::cast_slice(&QUAD_INDICES), usage);
    // A pose: the rest quad lifted to `height` and tilted about y by `tilt`.
    let pose = |height: f32, tilt: f32| -> Vec<helio_mesh_api::SkinnedVertex> {
        let m = Mat4::from_translation(Vec3::Z * height) * Mat4::from_rotation_y(tilt);
        let n = m.transform_vector3(Vec3::Z).normalize();
        rest.iter()
            .map(|&p| helio_mesh_api::SkinnedVertex {
                position: m.transform_point3(p).to_array(),
                normal: stream::pack_unit(n.to_array()),
                previous: p.to_array(),
                tangent: 0,
            })
            .collect()
    };
    let skinned = init(
        "skin cache",
        bytemuck::cast_slice(&pose(1.0, 0.0)),
        usage | wgpu::BufferUsages::COPY_SRC,
    );
    let rows = [RayInstance {
        first_index: 0,
        base_vertex: 0,
        flags: helio_mesh_api::RAY_INSTANCE_SKINNED,
        material: 0,
        transmission: [0.0; 3],
        instance: 0,
        skinned_vertex: 0,
        program: 0,
        emitter: 0,
        copy_error: 0.0,
    }];
    let instances = init(
        "ray instances",
        bytemuck::cast_slice(&rows),
        wgpu::BufferUsages::STORAGE,
    );
    let transforms = init(
        "ray instance transforms",
        bytemuck::bytes_of(&RayTransform::from_rows(tlas_transform(Mat4::IDENTITY))),
        wgpu::BufferUsages::STORAGE,
    );
    let mut blas = BlasManager::new(gpu.device.clone());
    blas.set_policy(helio_core::BlasPolicy {
        refits_per_rebuild: 2,
        ..Default::default()
    });
    let mut tlas = TlasManager::new(gpu.device.clone(), 1);
    let instance = [TlasInstanceInput {
        geometry_id: 0,
        custom_data: 0,
        transform: tlas_transform(Mat4::IDENTITY),
    }];
    // Build (or refit) the BLAS at `revision` from the skin cache, then the
    // TLAS; what the BLAS manager recorded.
    let build = |blas: &mut BlasManager, tlas: &mut TlasManager, revision: u64| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let work = blas
            .build(
                0,
                &mut encoder,
                vec![BlasSegment {
                    geometry: BlasGeometry {
                        positions_revision: revision,
                        topology_revision: 0,
                        vertices: &skinned,
                        first_vertex: 0,
                        vertex_count: 4,
                        vertex_stride: std::mem::size_of::<helio_mesh_api::SkinnedVertex>() as u64,
                        indices: Some(&index_pool),
                        first_index: 0,
                        index_count: 6,
                    },
                    opaque: true,
                }],
                helio_core::Movability::Dynamic,
            )
            .unwrap();
        tlas.build_masked(&mut encoder, &instance, blas, &[MASK_MOVABLE])
            .unwrap();
        gpu.queue.submit([encoder.finish()]);
        (work, blas.counters())
    };
    let table = materials(gpu, &[material(0.5, 0.0)]);
    let rays: Vec<SceneRay> = (0..64)
        .map(|k| {
            let x = (k % 8) as f32 / 8.0 - 0.45;
            let y = (k / 8) as f32 / 8.0 - 0.45;
            ray(Vec3::new(x, y, 10.0), -Vec3::Z, 50.0, 0.0, MASK_ALL)
        })
        .collect();
    let shoot = |tlas: &TlasManager| {
        let scene = MeshRayScene {
            tlas: tlas.tlas().unwrap(),
            instances: &instances,
            space_groups: None,
            vertices: &vertex_pool,
            indices: &index_pool,
            proxies: None,
            skinned: Some(&skinned),
        };
        let hits = MeshHitScene {
            instances: &instances,
            transforms: &transforms,
            vertices: &vertex_pool,
            indices: &index_pool,
            proxies: None,
            skinned: Some(&skinned),
        };
        trace_scene(gpu, &rays, scene, hits, &table)
    };
    // Expect every ray to hit the plane through height `h` at the centre
    // tilted by `tilt` (x within half a metre: the tilt moves it by tan).
    let check = |traced: &Traced, height: f32, tilt: f32, what: &str| {
        let n = Vec3::new(tilt.sin(), 0.0, tilt.cos());
        for (k, r) in rays.iter().enumerate() {
            let hit = &traced.hits[k];
            let o = Vec3::from(r.origin);
            // The plane n.(p - h z) = 0 along -z from o.
            let t = (n.dot(o) - height * n.z) / n.z;
            assert_eq!(hit.tracer(), MESHES, "{what}, ray {k}: {hit:?}");
            assert!(
                (hit.t - t).abs() < 1e-3,
                "{what}, ray {k}: t {} want {t}",
                hit.t
            );
            let got = Vec3::from(stream::unpack_unit(traced.surfaces[k].normal));
            assert!(
                angle(got, n) < 1e-3,
                "{what}, ray {k}: normal {got} want {n}"
            );
        }
    };

    let (work, first) = build(&mut blas, &mut tlas, 1);
    assert_eq!(work, helio_core::BlasWork::Built);
    check(&shoot(&tlas), 1.0, 0.0, "first pose");

    // A new pose in the cache: a refit, and the rays see it.
    gpu.queue
        .write_buffer(&skinned, 0, bytemuck::cast_slice(&pose(2.0, 0.4)));
    let (work, refit) = build(&mut blas, &mut tlas, 2);
    assert_eq!(work, helio_core::BlasWork::Refit);
    assert_eq!(refit.refits, first.refits + 1);
    assert_eq!(refit.builds, first.builds);
    check(&shoot(&tlas), 2.0, 0.4, "second pose");

    // The same pose: nothing recorded.
    let (work, unchanged) = build(&mut blas, &mut tlas, 2);
    assert_eq!(work, helio_core::BlasWork::Unchanged);
    assert_eq!(unchanged, refit);

    // The policy's count (2 refits a rebuild): the next refit, then a
    // rebuild.
    let (work, _) = build(&mut blas, &mut tlas, 3);
    assert_eq!(work, helio_core::BlasWork::Refit);
    gpu.queue
        .write_buffer(&skinned, 0, bytemuck::cast_slice(&pose(3.0, -0.3)));
    let (work, rebuilt) = build(&mut blas, &mut tlas, 4);
    assert_eq!(work, helio_core::BlasWork::Built);
    assert_eq!(rebuilt.policy_rebuilds, 1);
    check(&shoot(&tlas), 3.0, -0.3, "after the rebuild");
}

/// [`trace`] of a nearest-hit stream against `scene` itself (a TLAS the test
/// built).
fn trace_scene(
    gpu: &Gpu,
    rays: &[SceneRay],
    scene: MeshRayScene<'_>,
    hits: MeshHitScene<'_>,
    materials: &Materials,
) -> Traced {
    trace_scene_as(gpu, RayClass::Nearest, rays, scene, hits, materials)
}

/// [`trace_scene`] of a stream of `class`.
fn trace_scene_as(
    gpu: &Gpu,
    class: RayClass,
    rays: &[SceneRay],
    scene: MeshRayScene<'_>,
    hits: MeshHitScene<'_>,
    materials: &Materials,
) -> Traced {
    let stream = Stream::new("mesh_rays_test_scene", class, rays.len() as u32);
    let buffers = StreamBuffers::new(&gpu.device, &stream);
    gpu.queue
        .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
    buffers.set_count(&gpu.queue, rays.len() as u32);
    let mut tracer = MeshRayTracer::new(&gpu.device, &gpu.queue, class, MESHES).unwrap();
    tracer.write_frame(1, |buffer, bytes| gpu.queue.write_buffer(buffer, 0, bytes));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
        buffers.clear(&mut cmds);
        let views = materials.views(gpu);
        let bindings = StreamBindings {
            header: &buffers.header,
            rays: &buffers.rays,
            hits: &buffers.hits,
            surfaces: buffers.surfaces.as_ref(),
            origins: buffers.origins.as_ref(),
        };
        tracer.record(
            &gpu.device,
            &mut cmds,
            bindings,
            Some(scene),
            Some(materials.bindings(&views)),
        );
        surfaces_of(
            gpu,
            class,
            1,
            &mut cmds,
            bindings,
            Some(hits),
            Some(materials.bindings(&views)),
            None,
            SurfaceDetail::Full,
        );
    }
    gpu.queue.submit([encoder.finish()]);
    Traced {
        hits: read(gpu, &buffers.hits),
        surfaces: buffers
            .surfaces
            .as_ref()
            .map(|s| read(gpu, s))
            .unwrap_or_default(),
    }
}

// ── Materials at hits ───────────────────────────────────────────────────────

/// A mipped RGBA8 texture of `size` x `size` whose every texel of mip `k`
/// is `colour(k)`.
fn mip_texture(gpu: &Gpu, size: u32, colour: impl Fn(u32) -> [u8; 4]) -> wgpu::Texture {
    let levels = size.ilog2() + 1;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mip colours"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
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
    for mip in 0..levels {
        let side = (size >> mip).max(1);
        let texels: Vec<u8> = (0..side * side).flat_map(|_| colour(mip)).collect();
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
                bytes_per_row: Some(4 * side),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
    }
    texture
}

/// One frame of a nearest-hit stream at `detail`, its surfaces by the
/// rows' programs.
fn trace_detail(
    gpu: &Gpu,
    rays: &[SceneRay],
    scene: &Scene,
    materials: &Materials,
    detail: SurfaceDetail,
) -> (Traced, usize) {
    let stream = Stream::new(
        "mesh_rays_test_detail",
        RayClass::Nearest,
        rays.len() as u32,
    );
    let buffers = StreamBuffers::new(&gpu.device, &stream);
    gpu.queue
        .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
    buffers.set_count(&gpu.queue, rays.len() as u32);
    let mut tracer =
        MeshRayTracer::new(&gpu.device, &gpu.queue, RayClass::Nearest, MESHES).unwrap();
    tracer.write_frame(1, |buffer, bytes| gpu.queue.write_buffer(buffer, 0, bytes));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let bins;
    {
        let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
        buffers.clear(&mut cmds);
        let views = materials.views(gpu);
        let bindings = StreamBindings {
            header: &buffers.header,
            rays: &buffers.rays,
            hits: &buffers.hits,
            surfaces: buffers.surfaces.as_ref(),
            origins: buffers.origins.as_ref(),
        };
        tracer.record(
            &gpu.device,
            &mut cmds,
            bindings,
            Some(scene.rays()),
            Some(materials.bindings(&views)),
        );
        bins = surfaces_of(
            gpu,
            RayClass::Nearest,
            1,
            &mut cmds,
            bindings,
            Some(scene.hits()),
            Some(materials.bindings(&views)),
            Some(&scene.programs),
            detail,
        );
    }
    gpu.queue.submit([encoder.finish()]);
    (
        Traced {
            hits: read(gpu, &buffers.hits),
            surfaces: read(gpu, buffers.surfaces.as_ref().unwrap()),
        },
        bins,
    )
}

/// Rays down -z onto the quads laid side by side along x (2 m apart), `n`
/// a quad, clear of their edges.
fn rays_onto(quads: usize, n: usize, spread: f32) -> Vec<SceneRay> {
    (0..quads * n)
        .map(|k| {
            let (quad, i) = (k / n, k % n);
            let x = quad as f32 * 3.0 + (i % 8) as f32 * 0.2 - 0.7;
            let y = (i / 8) as f32 * 0.2 - 0.7;
            ray(Vec3::new(x, y, 2.0), Vec3::NEG_Z, 10.0, spread, MASK_ALL)
        })
        .collect()
}

/// Quads side by side along x (3 m apart), each with `program`.
fn side_by_side(programs: &[MaterialProgram]) -> Vec<Quad> {
    programs
        .iter()
        .enumerate()
        .map(|(k, program)| Quad {
            base_color: Vec3::new(0.2 + 0.1 * k as f32, 0.6, 0.4),
            program: *program,
            transform: Mat4::from_translation(Vec3::new(3.0 * k as f32, 0.0, 0.0)),
            ..Default::default()
        })
        .collect()
}

/// Hits binned by program: the table-driven quad, a clear-coat quad and a
/// two-sided foliage quad each shade by their own program (three bins), the
/// first two as the table describes them and the leaf with its share of its
/// colour let through (`material_transmitted`: the raster's and the hit's
/// one description); a program whose graph is not registered yet, and one
/// of a template no registry holds, shade by the table-driven program,
/// never left without a surface.
#[test]
fn hits_are_shaded_by_their_material_program() {
    let Some(gpu) = gpu() else { return };
    let programs = [
        MaterialProgram::TABLE,
        MaterialProgram {
            template: helio_mats::MATERIAL_CLASS_CLEAR_COAT,
            graph_hash: 0,
        },
        MaterialProgram {
            template: helio_mats::MATERIAL_CLASS_FOLIAGE,
            graph_hash: 0,
        },
        // A graph whose source is not registered: waits, the table shades.
        MaterialProgram {
            template: 0,
            graph_hash: 0x5eed_0000_dead_beef,
        },
        // A custom class no registry holds: the table's.
        MaterialProgram {
            template: helio_mats::FIRST_CUSTOM_MATERIAL_CLASS + 900,
            graph_hash: 0,
        },
    ];
    let quads = side_by_side(&programs);
    let mut foliage = material(0.6, 0.0);
    foliage.material_class = helio_mats::MATERIAL_CLASS_FOLIAGE;
    foliage.class_params = [0.4, 0.0, 0.0, 0.0];
    let mut clear_coat = material(0.3, 0.0);
    clear_coat.material_class = helio_mats::MATERIAL_CLASS_CLEAR_COAT;
    let mut quads = quads;
    quads[1].material = 1;
    quads[2].material = 2;
    let rows = [material(0.5, 0.0), clear_coat, foliage];
    let scene = scene(gpu, &quads);
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let rays = rays_onto(quads.len(), 16, 0.0);
    for detail in [SurfaceDetail::Full, SurfaceDetail::Diffuse] {
        let (traced, bins) = trace_detail(gpu, &rays, &scene, &table, detail);
        assert_eq!(bins, 3, "{detail:?}: the table, clear coat and foliage");
        for (k, r) in rays.iter().enumerate() {
            let quad = k / 16;
            let (hit, surface) = (&traced.hits[k], &traced.surfaces[k]);
            assert_eq!(
                payload::row(hit),
                quad as u32,
                "{detail:?} ray {k}: {hit:?}"
            );
            let [red, green, blue, _] = surface.base_color();
            let albedo = Vec3::new(red, green, blue);
            assert!(
                (albedo - quads[quad].base_color).abs().max_element() <= 1.0 / 255.0,
                "{detail:?} ray {k}: {albedo} want {}",
                quads[quad].base_color
            );
            let through = Vec3::from(surface.transmission());
            if quad == 2 {
                let want = quads[2].base_color * 0.4;
                assert!(
                    (through - want).abs().max_element() < 0.01,
                    "{detail:?} ray {k}: the leaf lets {through} through, want {want}"
                );
            } else {
                assert_eq!(through, Vec3::ZERO, "{detail:?} ray {k}");
                if detail == SurfaceDetail::Full {
                    check_hit(&quads, &rows, k, r, hit, surface);
                }
            }
        }
    }
}

/// A hit's base colour is multiplied by its mesh's vertex colours where its
/// material says so, and by nothing where it does not.
#[test]
fn a_hit_is_tinted_by_the_vertex_colours_its_material_asks_for() {
    let Some(gpu) = gpu() else { return };
    let mut quads = side_by_side(&[MaterialProgram::TABLE; 2]);
    let color = [0.5, 0.2, 0.8, 1.0];
    for quad in &mut quads {
        quad.color = color;
    }
    quads[1].material = 1;
    let mut tinted = material(0.5, 0.0);
    tinted.flags |= helio_mats::FLAG_VERTEX_COLOR;
    let rows = [material(0.5, 0.0), tinted];
    let scene = scene(gpu, &quads);
    let table = materials(gpu, &quad_rows(&quads, &rows));
    let rays = rays_onto(quads.len(), 16, 0.0);
    for detail in [SurfaceDetail::Full, SurfaceDetail::Diffuse] {
        let (traced, _) = trace_detail(gpu, &rays, &scene, &table, detail);
        for (k, surface) in traced.surfaces.iter().take(rays.len()).enumerate() {
            let quad = k / 16;
            let tint = [Vec3::ONE, Vec3::from_slice(&color[..3])][quad];
            let want = quads[quad].base_color * tint;
            let [red, green, blue, _] = surface.base_color();
            let got = Vec3::new(red, green, blue);
            assert!(
                (got - want).abs().max_element() <= 2.0 / 255.0,
                "{detail:?} ray {k}: {got} want {want}"
            );
        }
    }
}

/// Textures at the ray cone's footprint: a texture whose mips are each a
/// colour of their own, on a 2 m quad across UV 0..1 (64 texels: 3.1 cm
/// each), met head on 2 m away by rays whose footprint there spans 1, 4
/// and 16 texels: each reads mip 0, 2 and 4, at either detail; a ray
/// meeting the quad at a slant reads a coarser mip than one head on.
#[test]
fn textures_are_read_at_the_ray_cone_s_footprint() {
    let Some(gpu) = gpu() else { return };
    let colours = [
        [255, 0, 0, 255],
        [255, 255, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 255, 255],
        [0, 0, 255, 255],
        [255, 0, 255, 255],
        [255, 255, 255, 255],
    ];
    let texture = mip_texture(gpu, 64, |mip| colours[mip as usize]);
    let mut row = material(0.5, 0.0);
    row.tex_base_color = TEXTURE;
    let quads = [Quad {
        base_color: Vec3::ONE,
        ..Default::default()
    }];
    let scene = scene(gpu, &quads);
    let table = textured_materials(gpu, &quad_rows(&quads, &[row]), &texture);
    let texel = 2.0 / 64.0;
    for (texels, mip) in [(1.0f32, 0usize), (4.0, 2), (16.0, 4)] {
        // The footprint at 2 m is `texels` texels across.
        let rays = rays_onto(1, 16, texels * texel / 2.0);
        for detail in [SurfaceDetail::Full, SurfaceDetail::Diffuse] {
            let (traced, _) = trace_detail(gpu, &rays, &scene, &table, detail);
            let c = colours[mip].map(|c| f32::from(c) / 255.0);
            let want = Vec3::new(c[0], c[1], c[2]);
            for k in 0..rays.len() {
                let [r, g, b, _] = traced.surfaces[k].base_color();
                let got = Vec3::new(r, g, b);
                assert!(
                    (got - want).abs().max_element() < 0.1,
                    "{detail:?}, {texels} texels: ray {k} read {got}, want mip {mip} {want}"
                );
            }
        }
    }
    // At a slant (75 degrees off the normal) the same cone covers four
    // times the length along the slope: a coarser read than head on.
    let slant = 75f32.to_radians();
    let dir = Vec3::new(slant.sin(), 0.0, -slant.cos());
    let rays: Vec<SceneRay> = (0..16)
        .map(|i| {
            let target = Vec3::new(
                -0.5 + (i % 4) as f32 * 0.1,
                -0.5 + (i / 4) as f32 * 0.1,
                0.0,
            );
            ray(target - dir * 2.0, dir, 10.0, texel / 2.0, MASK_ALL)
        })
        .collect();
    let (traced, _) = trace_detail(gpu, &rays, &scene, &table, SurfaceDetail::Full);
    for k in 0..rays.len() {
        let [_, g, _, _] = traced.surfaces[k].base_color();
        // Mip 0 is pure red (no green); the slanted read is about mip 2
        // (the slope's axis about four texels long).
        assert!(traced.hits[k].t > 0.0, "slanted ray {k} missed");
        assert!(g > 0.5, "slanted ray {k}: green {g}: read at mip 0");
    }
}

/// `Full` evaluates the normal map; `Diffuse` keeps the vertex normal. Both
/// read the packed roughness and metalness: a glTF material with that map
/// leaves its factors at 1, and a bounce lit by those alone would take
/// painted stone for bare metal.
#[test]
fn diffuse_streams_skip_what_a_diffuse_consumer_does_not_read() {
    let Some(gpu) = gpu() else { return };
    // One texture for base colour, normal map and ORM: rgb (0.75, 0.5, 0.75),
    // a normal tilted toward +u; as ORM, roughness x0.5 and metalness x0.75.
    let texture = mip_texture(gpu, 4, |_| [191, 128, 191, 255]);
    let mut row = material(0.8, 1.0);
    row.tex_base_color = TEXTURE;
    row.tex_normal = TEXTURE;
    row.tex_roughness = TEXTURE;
    row.flags = helio_mats::FLAG_HAS_NORMAL_MAP;
    let quads = [Quad {
        base_color: Vec3::ONE,
        ..Default::default()
    }];
    // The quad's tangent (+u: +x) and sign come from its vertices.
    let scene = scene(gpu, &quads);
    let table = textured_materials(gpu, &quad_rows(&quads, &[row]), &texture);
    let rays = rays_onto(1, 16, 0.0);
    let (full, _) = trace_detail(gpu, &rays, &scene, &table, SurfaceDetail::Full);
    let (diffuse, _) = trace_detail(gpu, &rays, &scene, &table, SurfaceDetail::Diffuse);
    for k in 0..rays.len() {
        let n_full = Vec3::from(stream::unpack_unit(full.surfaces[k].normal));
        let n_diffuse = Vec3::from(stream::unpack_unit(diffuse.surfaces[k].normal));
        assert!(
            angle(n_diffuse, Vec3::Z) < 1e-3,
            "ray {k}: diffuse normal {n_diffuse}"
        );
        assert!(
            angle(n_full, Vec3::Z) > 0.3,
            "ray {k}: the full surface's normal map unread: {n_full}"
        );
        // (The full surface's roughness is widened by the normal map's.)
        assert!(
            (diffuse.surfaces[k].roughness() - 0.4).abs() < 0.01,
            "ray {k}: diffuse roughness {}",
            diffuse.surfaces[k].roughness()
        );
        assert!(
            (0.39..0.75).contains(&full.surfaces[k].roughness()),
            "ray {k}: the full surface's ORM unread: {}",
            full.surfaces[k].roughness()
        );
        for (detail, traced) in [("full", &full), ("diffuse", &diffuse)] {
            let metallic = traced.surfaces[k].base_color()[3];
            assert!(
                (metallic - 0.75).abs() < 0.01,
                "ray {k}: {detail} metalness {metallic}"
            );
        }
    }
}

/// An instance with a negative scale has the bumps of one without: a normal
/// map that leans up the quad leans up the mirrored quad too.
#[test]
fn a_mirrored_instance_has_the_same_bumps() {
    let Some(gpu) = gpu() else { return };
    let texture = mip_texture(gpu, 4, |_| [128, 210, 225, 255]);
    let mut row = material(0.8, 0.0);
    row.tex_normal = TEXTURE;
    row.flags = helio_mats::FLAG_HAS_NORMAL_MAP;
    let normals = [1.0, -1.0].map(|side| {
        let quads = [Quad {
            transform: Mat4::from_scale(Vec3::new(side, 1.0, 1.0)),
            ..Default::default()
        }];
        let scene = scene(gpu, &quads);
        let table = textured_materials(gpu, &quad_rows(&quads, &[row]), &texture);
        let rays = rays_onto(1, 16, 0.0);
        let (traced, _) = trace_detail(gpu, &rays, &scene, &table, SurfaceDetail::Full);
        Vec3::from(stream::unpack_unit(traced.surfaces[5].normal))
    });
    let [plain, mirrored] = normals;
    assert!(plain.y > 0.4, "it leans up: {plain}");
    assert!(angle(plain, mirrored) < 0.02, "{mirrored}, not {plain}");
}

/// A metalness map whose texels are not here (streamed out, or on their way)
/// is no metal: its row's factor is 1, and white times that would send no
/// diffuse light back from any such surface.
#[test]
fn a_metalness_map_on_its_way_is_not_bare_metal() {
    let Some(gpu) = gpu() else { return };
    let texture = mip_texture(gpu, 4, |_| [191, 128, 191, 255]);
    let mut row = material(1.0, 1.0);
    // Handle 0's entry is on slot 0: not here.
    row.tex_roughness = 0;
    // What a graph's own read of the missing map gives: white.
    let graph = MaterialProgram {
        template: 0,
        graph_hash: 0x6a5e_0001_0000_0001,
    };
    helio_mats::register_graph_source(
        graph.graph_hash,
        "/*RADIANT_GRAPH_DECLARATIONS*/\n\n/*RADIANT_GRAPH_BODY*/\nroughness = 1.0;\nmetallic = 1.0;\nspecular_f0 = albedo.rgb;\n".into(),
    );
    let rays = rays_onto(1, 8, 0.0);
    for program in [MaterialProgram::TABLE, graph] {
        let quads = [Quad {
            base_color: Vec3::ONE,
            program,
            ..Default::default()
        }];
        let scene = scene(gpu, &quads);
        let table = textured_materials(gpu, &quad_rows(&quads, &[row]), &texture);
        for detail in [SurfaceDetail::Full, SurfaceDetail::Diffuse] {
            let (traced, _) = trace_detail(gpu, &rays, &scene, &table, detail);
            for (k, surface) in traced.surfaces.iter().enumerate().take(rays.len()) {
                let metallic = surface.base_color()[3];
                let roughness = surface.roughness();
                let what = format!("{program:?}, {detail:?}, ray {k}");
                assert!(metallic < 0.01, "{what}: metalness {metallic}");
                assert!(roughness > 0.99, "{what}: roughness {roughness}");
            }
        }
    }
}

/// A surface that glows without lighting the scene (`FLAG_GLOW_ONLY`) emits
/// nothing to a diffuse consumer's hit (no bounce light) and still shows its
/// glow at full detail (a reflection).
#[test]
fn a_glow_only_surface_is_dark_to_diffuse_hits_and_glows_at_full_detail() {
    let Some(gpu) = gpu() else { return };
    let quads = [Quad {
        base_color: Vec3::ONE,
        emissive: Vec3::new(2.0, 1.0, 0.5),
        ..Default::default()
    }];
    let scene = scene(gpu, &quads);
    let rays = rays_onto(1, 8, 0.0);
    for (flags, lights) in [
        (helio_mats::FLAG_EMITS, true),
        (helio_mats::FLAG_GLOW_ONLY, false),
    ] {
        let mut row = material(0.8, 0.0);
        row.flags = flags;
        let table = materials(gpu, &quad_rows(&quads, &[row]));
        for detail in [SurfaceDetail::Full, SurfaceDetail::Diffuse] {
            let (traced, _) = trace_detail(gpu, &rays, &scene, &table, detail);
            let want = if lights || detail == SurfaceDetail::Full {
                quads[0].emissive
            } else {
                Vec3::ZERO
            };
            for (k, surface) in traced.surfaces.iter().enumerate().take(rays.len()) {
                let emitted = Vec3::from(stream::unpack_radiance(surface.emissive));
                assert!(
                    (emitted - want).abs().max_element() <= 0.02,
                    "{detail:?}, flags {flags}, ray {k}: emission {emitted} want {want}"
                );
            }
        }
    }
}

// ── Cost ────────────────────────────────────────────────────────────────────

/// The surface passes' GPU cost on GI's stream shape (174,080 rays, all
/// hitting meshes: 81 textured, normal-mapped quads), by programs present
/// (1: the table-driven program alone, no binning; 2, 8, 64 and 72, past the
/// bound) and detail, as GPU milliseconds a run of the passes
/// (the throughput of the surface passes alone, recorded five times a frame
/// over 64 pipelined frames so the GPU never idles and runs at a loaded
/// frame's clocks; three windows, the median). Run by hand on a quiet GPU:
/// `mesh_rays_gpu hit_surface_cost --ignored --nocapture`.
#[test]
#[ignore = "a measurement; run by hand"]
fn hit_surface_cost() {
    let mut descriptor = helio_core::wgpu_instance_descriptor().with_env();
    // Measurement: wgpu's indirect-call validation (a dispatch and two
    // barriers before every indirect dispatch) off.
    if std::env::var_os("BENCH_NO_INDIRECT_VALIDATION").is_some() {
        descriptor
            .flags
            .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    }
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let wanted = wgpu::Features::EXPERIMENTAL_RAY_QUERY
        | wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if !adapter.features().contains(wanted) {
        eprintln!("skipped: no ray queries or timestamps");
        return;
    }
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wanted | (adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES),
        required_limits: wgpu::Limits {
            max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
            ..limits
        },
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .unwrap();
    let gpu = Gpu {
        device: Arc::new(device),
        queue,
    };
    let gpu = &gpu;
    // 81 quads in a 9x9 grid at z = 0, each 2 m, 2.5 m apart.
    let texture = mip_texture(gpu, 256, |mip| {
        [255 - (mip * 30) as u8, 128, (mip * 30) as u8, 255]
    });
    let mut row = material(0.6, 0.0);
    row.tex_base_color = TEXTURE;
    row.tex_normal = TEXTURE;
    row.tex_roughness = TEXTURE;
    row.flags = helio_mats::FLAG_HAS_NORMAL_MAP;
    // Graph programs: each sets its own colour (registered sources).
    let graph = |k: u32| MaterialProgram {
        template: 0,
        graph_hash: 0x6a5e_0000_0000_0000 | u64::from(k),
    };
    for k in 1..80 {
        helio_mats::register_graph_source(
            graph(k).graph_hash,
            format!(
                "/*RADIANT_GRAPH_DECLARATIONS*/\n\n/*RADIANT_GRAPH_BODY*/\nalbedo = vec4<f32>({:.3}, 0.5, 0.5, 1.0) * albedo;\n",
                k as f32 / 80.0
            ),
        );
    }
    let lcg = std::cell::RefCell::new(Lcg(5));
    let rays: Vec<SceneRay> = (0..174_080)
        .map(|_| {
            let mut lcg = lcg.borrow_mut();
            let (qx, qy) = ((lcg.next() * 9.0) as u32, (lcg.next() * 9.0) as u32);
            let x = qx as f32 * 2.5 + lcg.next() * 1.8 - 0.9;
            let y = qy as f32 * 2.5 + lcg.next() * 1.8 - 0.9;
            ray(
                Vec3::new(x, y, 3.0),
                Vec3::new(lcg.next() * 0.2 - 0.1, lcg.next() * 0.2 - 0.1, -1.0),
                10.0,
                0.004,
                MASK_ALL,
            )
        })
        .collect();
    let stream = Stream::new("mesh_rays_cost", RayClass::Nearest, rays.len() as u32);
    let buffers = StreamBuffers::new(&gpu.device, &stream);
    gpu.queue
        .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(&rays));
    buffers.set_count(&gpu.queue, rays.len() as u32);
    let bindings = StreamBindings {
        header: &buffers.header,
        rays: &buffers.rays,
        hits: &buffers.hits,
        surfaces: buffers.surfaces.as_ref(),
        origins: buffers.origins.as_ref(),
    };
    let programs_shared = Arc::new(HitPrograms::new(&gpu.device, &gpu.queue, None));
    println!(
        "| Programs present | Bins | Count | Prefix | Scatter | Binning | Shading, Diffuse | Shading, Full |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    // (what, programs present, program of quad k, programs present that
    // no quad uses).
    type ProgramOf = Box<dyn Fn(u32) -> MaterialProgram>;
    let cases: Vec<(&str, u32, ProgramOf, Vec<MaterialProgram>)> = vec![
        (
            "table alone",
            1,
            Box::new(|_| MaterialProgram::TABLE),
            vec![],
        ),
        (
            "table, an unused program present",
            2,
            Box::new(|_| MaterialProgram::TABLE),
            vec![graph(1)],
        ),
        (
            "64 present, 2 with hits",
            64,
            Box::new(move |k| {
                if k % 2 == 0 {
                    MaterialProgram::TABLE
                } else {
                    graph(1)
                }
            }),
            (2..64).map(graph).collect(),
        ),
        (
            "2 programs",
            2,
            Box::new(move |k| {
                if k % 2 == 0 {
                    MaterialProgram::TABLE
                } else {
                    graph(1)
                }
            }),
            vec![],
        ),
        (
            "8 programs",
            8,
            Box::new(move |k| {
                if k % 8 == 0 {
                    MaterialProgram::TABLE
                } else {
                    graph(k % 8)
                }
            }),
            vec![],
        ),
        (
            "64 programs",
            64,
            Box::new(move |k| {
                if k % 64 == 0 {
                    MaterialProgram::TABLE
                } else {
                    graph(k % 64)
                }
            }),
            vec![],
        ),
    ];
    let only = std::env::var("BENCH_ONLY").unwrap_or_default();
    for (what, present, program_of, unused) in cases {
        if !only.is_empty() && !only.split(',').any(|o| what.starts_with(o)) {
            continue;
        }
        let quads: Vec<Quad> = (0..81u32)
            .map(|k| Quad {
                base_color: Vec3::splat(0.8),
                program: program_of(k),
                transform: Mat4::from_translation(Vec3::new(
                    (k % 9) as f32 * 2.5,
                    (k / 9) as f32 * 2.5,
                    0.0,
                )),
                ..Default::default()
            })
            .collect();
        let mut scene = scene(gpu, &quads);
        for program in unused {
            scene.programs.index(program);
        }
        let table = textured_materials(gpu, &quad_rows(&quads, &[row]), &texture);
        // Trace once: the hits every surface frame reads.
        let mut tracer =
            MeshRayTracer::new(&gpu.device, &gpu.queue, RayClass::Nearest, MESHES).unwrap();
        tracer.write_frame(1, |b, bytes| gpu.queue.write_buffer(b, 0, bytes));
        let views = table.views(gpu);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            buffers.clear(&mut cmds);
            tracer.record(
                &gpu.device,
                &mut cmds,
                bindings,
                Some(scene.rays()),
                Some(table.bindings(&views)),
            );
        }
        gpu.queue.submit([encoder.finish()]);
        let mut row_out: Vec<[f64; 4]> = Vec::new();
        let mut bins = 0;
        for detail in [SurfaceDetail::Diffuse, SurfaceDetail::Full] {
            let mut surfaces =
                MeshHitSurfaces::new(&gpu.device, programs_shared.clone(), detail, MESHES);
            let write =
                |b: &wgpu::Buffer, o: u64, bytes: &[u8]| gpu.queue.write_buffer(b, o, bytes);
            surfaces
                .dispatch()
                .set_programs(&gpu.device, Some(&scene.programs), write);
            programs_shared.wait();
            surfaces
                .dispatch()
                .set_programs(&gpu.device, Some(&scene.programs), write);
            surfaces.write_frame(1, |b, bytes| gpu.queue.write_buffer(b, 0, bytes));
            // One frame whose bin counts come back, as a running stream's
            // do: programs present without hits then take no bin.
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            surfaces.record(
                &gpu.device,
                &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
                bindings,
                Some(scene.hits()),
                Some(table.bindings(&views)),
            );
            gpu.queue.submit([encoder.finish()]);
            for _ in 0..2 {
                surfaces
                    .dispatch()
                    .set_programs(&gpu.device, Some(&scene.programs), write);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
            }
            surfaces
                .dispatch()
                .set_programs(&gpu.device, Some(&scene.programs), write);
            surfaces.write_frame(1, |b, bytes| gpu.queue.write_buffer(b, 0, bytes));
            bins = surfaces.dispatch().bin_count();
            // 24 pipelined frames of 16 runs each (the GPU kept busy), the
            // last two runs of each frame timed stage by stage. A pass's
            // beginning timestamp may be written before the work ahead of
            // it drains, so a stage is the time between the ends of passes:
            // the count from the previous run's shading end, each later
            // stage from the stage before; the median over the frames.
            const FRAMES: u32 = 24;
            const RUNS: u32 = 16;
            let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: FRAMES * 16,
            });
            for frame in 0..FRAMES + 8 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                for run in 0..RUNS {
                    let timed = frame >= 8 && run >= RUNS - 2;
                    surfaces.dispatch().set_stage_timestamps(
                        timed.then(|| (queries.clone(), (frame - 8) * 16 + 8 * (run + 2 - RUNS))),
                    );
                    let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
                    surfaces.record(
                        &gpu.device,
                        &mut cmds,
                        bindings,
                        Some(scene.hits()),
                        Some(table.bindings(&views)),
                    );
                }
                gpu.queue.submit([encoder.finish()]);
            }
            surfaces.dispatch().set_stage_timestamps(None);
            let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(FRAMES) * 128,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.resolve_query_set(&queries, 0..FRAMES * 16, &resolve, 0);
            gpu.queue.submit([encoder.finish()]);
            let stamps = read::<u64>(gpu, &resolve);
            let period = f64::from(gpu.queue.get_timestamp_period());
            // Per stage (count, prefix, scatter, shading), from pass ends:
            // f[0..8] the run before, f[8..16] the timed run; an end is at
            // 2 * stage + 1.
            let binned = surfaces.dispatch().bin_count() > 1;
            let stage = |k: usize| {
                let mut ms: Vec<f64> = stamps
                    .chunks(16)
                    .map(|f| {
                        let end = |run: usize, stage: usize| f[8 * run + 2 * stage + 1];
                        let (from, to) = match (binned, k) {
                            (false, 3) => (end(0, 3), end(1, 3)),
                            (false, _) => (0, 0),
                            (true, 0) => (end(0, 3), end(1, 0)),
                            (true, k) => (end(1, k - 1), end(1, k)),
                        };
                        to.saturating_sub(from) as f64 * period / 1e6
                    })
                    .collect();
                ms.sort_by(f64::total_cmp);
                ms[ms.len() / 2]
            };
            let run = {
                let mut ms: Vec<f64> = stamps
                    .chunks(16)
                    .map(|f| f[15].saturating_sub(f[7]) as f64 * period / 1e6)
                    .collect();
                ms.sort_by(f64::total_cmp);
                ms[ms.len() / 2]
            };
            eprintln!("{what} {detail:?}: a whole run {run:.3} ms");
            if binned && std::env::var_os("BENCH_BIN_STAMPS").is_some() {
                // Each bin in a pass of its own, its end stamped: a bin's
                // time is its end less the bin before's (the median over
                // frames of 16 runs, the last run stamped).
                let n = surfaces.dispatch().bin_count() as u32;
                let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: None,
                    ty: wgpu::QueryType::Timestamp,
                    count: FRAMES * n,
                });
                for frame in 0..FRAMES + 8 {
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    for run in 0..RUNS {
                        surfaces.dispatch().set_bin_timestamps(
                            (frame >= 8 && run == RUNS - 1)
                                .then(|| (queries.clone(), (frame - 8) * n)),
                        );
                        surfaces.record(
                            &gpu.device,
                            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
                            bindings,
                            Some(scene.hits()),
                            Some(table.bindings(&views)),
                        );
                    }
                    gpu.queue.submit([encoder.finish()]);
                }
                surfaces.dispatch().set_bin_timestamps(None);
                let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: u64::from(FRAMES * n) * 8,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.resolve_query_set(&queries, 0..FRAMES * n, &resolve, 0);
                gpu.queue.submit([encoder.finish()]);
                let stamps = read::<u64>(gpu, &resolve);
                let per_bin: Vec<f64> = (1..n as usize)
                    .map(|k| {
                        let mut us: Vec<f64> = stamps
                            .chunks(n as usize)
                            .map(|f| f[k].saturating_sub(f[k - 1]) as f64 * period / 1e3)
                            .collect();
                        us.sort_by(f64::total_cmp);
                        us[us.len() / 2]
                    })
                    .collect();
                let mut sorted = per_bin.clone();
                sorted.sort_by(f64::total_cmp);
                eprintln!(
                    "{what} {detail:?}: bins 1..{n} in passes of their own, us each: min {:.1} median {:.1} max {:.1} sum {:.1}; first 8 {:?}",
                    sorted[0],
                    sorted[sorted.len() / 2],
                    sorted[sorted.len() - 1],
                    per_bin.iter().sum::<f64>(),
                    per_bin
                        .iter()
                        .take(8)
                        .map(|u| (u * 10.0).round() / 10.0)
                        .collect::<Vec<_>>()
                );
            }
            let stages = [stage(0), stage(1), stage(2), stage(3)];
            row_out.push(stages);
        }
        let [d, f] = [row_out[0], row_out[1]];
        println!(
            "| {what} ({present}) | {bins} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            d[0],
            d[1],
            d[2],
            d[0] + d[1] + d[2],
            d[3],
            f[3]
        );
    }
}

// ── Coordinate spaces ───────────────────────────────────────────────────────

/// Two quads at the same place in two coordinate spaces (`near_space` a
/// little nearer the rays than `far_space`'s), and the spaces in `others`
/// holding a quad far off the rays (they take mask groups).
fn overlapping(near_space: u32, far_space: u32, others: &[u32]) -> Vec<Quad> {
    let mut quads = vec![
        Quad {
            base_color: Vec3::new(0.0, 0.9, 0.0),
            transform: Mat4::from_translation(Vec3::Z * 0.01),
            space: near_space,
            ..Default::default()
        },
        Quad {
            base_color: Vec3::new(0.9, 0.0, 0.0),
            space: far_space,
            ..Default::default()
        },
    ];
    quads.extend(others.iter().map(|&space| Quad {
        transform: Mat4::from_translation(Vec3::new(100.0, 0.0, 0.0)),
        space,
        ..Default::default()
    }));
    quads
}

/// A ray down -z through the quads' middle in space `space`.
fn down_in(space: u32) -> SceneRay {
    ray(Vec3::new(0.1, 0.2, 5.0), -Vec3::Z, 50.0, 0.0, MASK_ALL).in_space(space)
}

/// Overlapping placements in two spaces: a ray of every space meets the
/// nearer, a ray of one space meets that space's quad alone, a ray of a
/// space with nothing traced meets nothing; with a group each and with
/// every group shared (more spaces than the mask has groups); for nearest
/// hits (with their surfaces) and for occlusion.
#[test]
fn a_ray_meets_only_its_own_space() {
    let Some(gpu) = gpu() else { return };
    for (what, quads) in [
        ("a group each", overlapping(4, 0, &[])),
        // Spaces 1 and 5 share group 1: the near quad (5) is a candidate of
        // the far space's rays, passed by its row's space.
        ("shared groups", overlapping(5, 1, &[2, 3, 4, 6])),
        ("the world nearer", overlapping(0, 9, &[2])),
    ] {
        let scene = scene(gpu, &quads);
        let table = materials(gpu, &quad_rows(&quads, &[material(0.5, 0.0)]));
        let (near, far) = (quads[0].space, quads[1].space);
        let rays = [
            down_in(SPACE_ANY),
            down_in(space_of_slot(near)),
            down_in(space_of_slot(far)),
            down_in(space_of_slot(77)),
        ];
        let traced = trace(
            gpu,
            RayClass::Nearest,
            &rays,
            rays.len() as u32,
            None,
            None,
            Some(&scene),
            Some(&table),
            1,
        );
        let colour = |k: usize| {
            let [r, g, b, _] = traced.surfaces[k].base_color();
            Vec3::new(r, g, b)
        };
        assert_eq!(payload::row(&traced.hits[0]), 0, "{what}: any space");
        assert!(
            (traced.hits[0].t - 4.99).abs() < 1e-3,
            "{what}: {:?}",
            traced.hits[0]
        );
        assert_eq!(payload::row(&traced.hits[1]), 0, "{what}: the near space");
        assert!(colour(1).y > 0.8, "{what}: {}", colour(1));
        assert_eq!(payload::row(&traced.hits[2]), 1, "{what}: the far space");
        assert!(
            (traced.hits[2].t - 5.0).abs() < 1e-3,
            "{what}: {:?}",
            traced.hits[2]
        );
        assert!(colour(2).x > 0.8, "{what}: {}", colour(2));
        assert_eq!(
            traced.hits[3],
            SceneHit::default(),
            "{what}: an empty space"
        );
        for (k, r) in rays.iter().enumerate() {
            check_hit(
                &quads,
                &[material(0.5, 0.0)],
                k,
                r,
                &traced.hits[k],
                &traced.surfaces[k],
            );
        }
        let occluded = trace(
            gpu,
            RayClass::Occlusion,
            &rays,
            rays.len() as u32,
            None,
            None,
            Some(&scene),
            Some(&table),
            1,
        );
        let through: Vec<[f32; 3]> = occluded.hits.iter().map(SceneHit::through).collect();
        assert_eq!(
            through[..3],
            [[0.0; 3]; 3],
            "{what}: blocked in a space that has a quad"
        );
        assert_eq!(through[3], [1.0; 3], "{what}: nothing in an empty space");
    }
}

// ── Foliage ground ──────────────────────────────────────────────────────────

/// Placement's queries (`GpuGroundQuery`) answered by the meshes of `scene`
/// (`helio_pass_mesh_rays::ground`), the hits read back.
fn answer_ground(
    gpu: &Gpu,
    scene: &Scene,
    queries: &[helio_foliage_api::GpuGroundQuery],
) -> Vec<helio_foliage_api::GpuGroundHit> {
    let init = |label, contents: &[u8], usage| {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
    };
    let count = queries.len() as u32;
    let args = helio_foliage_api::GpuGroundArgs {
        groups: [count.div_ceil(helio_foliage_api::GROUND_WORKGROUP), 1, 1],
        count,
    };
    let queries = init(
        "ground queries",
        bytemuck::cast_slice(queries),
        wgpu::BufferUsages::STORAGE,
    );
    // Every hit starts as something no answer writes: a row left so is a
    // query the dispatch missed.
    let unwritten = vec![
        helio_foliage_api::GpuGroundHit {
            distance: 7,
            normal: 7,
            ground: 7,
            colour: 7,
        };
        count as usize
    ];
    let hits = init(
        "ground hits",
        bytemuck::cast_slice(&unwritten),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let args = init(
        "ground args",
        bytemuck::bytes_of(&args),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
    );
    let mut pass = helio_pass_mesh_rays::MeshGroundPass::new(&gpu.device).unwrap();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
        pass.record(
            &gpu.device,
            &mut cmds,
            helio_pass_mesh_rays::GroundBindings {
                queries: &queries,
                hits: &hits,
                args: &args,
            },
            scene.rays(),
        );
    }
    gpu.queue.submit([encoder.finish()]);
    read(gpu, &hits)
}

/// A flat quad facing +Y, `half` metres each way about the origin, at
/// height `y`, placed by `transform`, with `flags`.
fn level_quad(half: f32, y: f32, transform: Mat4, flags: u32) -> Quad {
    Quad {
        corner: Vec3::new(-half, y, half),
        u: Vec3::X * 2.0 * half,
        v: Vec3::NEG_Z * 2.0 * half,
        normal: Some(Vec3::Y),
        transform,
        flags,
        ..Default::default()
    }
}

/// A query down +Y's opposite from `start`.
fn down_from(start: Vec3, length: f32) -> helio_foliage_api::GpuGroundQuery {
    helio_foliage_api::GpuGroundQuery {
        start: start.to_array(),
        length,
        up: [0.0, 1.0, 0.0],
        _pad: 0,
    }
}

#[test]
fn ground_queries_land_on_ground_meshes_only() {
    let Some(gpu) = gpu() else { return };
    use helio_mesh_api::RAY_INSTANCE_GROUND;
    // A slope (20 degrees about X, so it rises toward -Z), and a crown over
    // it at 5 m that is not ground.
    let tilt = Mat4::from_rotation_x(20f32.to_radians());
    let quads = [
        level_quad(10.0, 0.0, tilt, RAY_INSTANCE_GROUND),
        level_quad(3.0, 5.0, Mat4::IDENTITY, 0),
    ];
    let scene = scene(gpu, &quads);
    let slope_n = tilt.transform_vector3(Vec3::Y).normalize();
    // The slope's height at (x, z): the plane through the origin.
    let height = |x: f32, z: f32| -(slope_n.x * x + slope_n.z * z) / slope_n.y;
    let mut rng = Lcg(5);
    let mut queries: Vec<_> = (0..256)
        .map(|_| {
            let p = rng.in_box(8.0);
            down_from(Vec3::new(p.x, 12.0, p.z), 30.0)
        })
        .collect();
    // Off the slope's edge, and a segment too short to reach it.
    queries.push(down_from(Vec3::new(40.0, 12.0, 0.0), 30.0));
    queries.push(down_from(Vec3::new(0.0, 12.0, 0.0), 4.0));
    let hits = answer_ground(gpu, &scene, &queries);
    let n = queries.len();
    for (i, (q, hit)) in queries[..n - 2].iter().zip(&hits).enumerate() {
        assert_eq!(hit.ground, 0, "query {i}: on the ground");
        let distance = f32::from_bits(hit.distance);
        let expected = q.start[1] - height(q.start[0], q.start[2]);
        assert!(
            (distance - expected).abs() < 1e-3,
            "query {i}: {distance} m down, the slope is {expected} m down (the crown at 5 m is not ground)"
        );
        let normal = helio_foliage_api::unpack_octahedral(hit.normal);
        assert!(
            normal.dot(slope_n) > 0.999,
            "query {i}: normal {normal}, the slope's {slope_n}"
        );
    }
    for hit in &hits[n - 2..] {
        assert_eq!(*hit, helio_foliage_api::GpuGroundHit::MISS);
    }
}

#[test]
fn without_ground_rows_every_query_misses() {
    let Some(gpu) = gpu() else { return };
    let scene = scene(gpu, &[level_quad(10.0, 0.0, Mat4::IDENTITY, 0)]);
    let queries: Vec<_> = (0..70)
        .map(|i| down_from(Vec3::new(i as f32 * 0.2 - 7.0, 3.0, 1.0), 10.0))
        .collect();
    let hits = answer_ground(gpu, &scene, &queries);
    assert!(hits
        .iter()
        .all(|h| *h == helio_foliage_api::GpuGroundHit::MISS));
}

// ── In a graph ──────────────────────────────────────────────────────────────

mod graph {
    use super::*;
    use helio_core::graph::ports::{Contract, Io, Port, PortDecl, Ports, Texture, Value};
    use helio_core::{PassContext, PassIo, PrepareContext, RenderPass, Result as HelioResult};
    use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
    use helio_frame_api::{FrameNode, Slot};
    use helio_mats::host_rows::MaterialComponent;
    use helio_mesh_host::ray_tracing::SceneDbRayTracing;
    use helio_mesh_host::{MeshComponent, StaticObjectComponent};

    /// The probe's rays: from the room's middle along the six axes.
    const EYE: Vec3 = Vec3::new(0.0, 1.0, 0.0);
    const DIRECTIONS: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    /// Where each meets the room's inner faces.
    const DISTANCES: [f32; 6] = [5.0, 5.0, 3.0, 1.0, 5.0, 5.0];
    /// What the probe's rows hold before the tracers (no hit, words of
    /// its own).
    const HELD: SceneHit = SceneHit {
        t: 0.0,
        a: 0,
        b: 0x5eed,
        c: 0xf00d,
    };

    /// A consumer of a nearest-hit stream: its rays every frame, its rows
    /// set to [`HELD`], then every tracer's passes.
    struct Probe;

    /// What the probe offers the test: its rows and who traces them.
    #[derive(Clone)]
    struct Probed {
        tracers: Arc<[&'static str]>,
        buffers: Arc<StreamBuffers>,
    }

    const RAY_PROBE: Contract<Value<Probed>> = Contract::value("test.ray_probe", "test.ray_probe");

    fn probe_stream() -> Stream {
        Stream::new("mesh_rays_probe", RayClass::Nearest, 6)
    }

    struct ProbeIo {
        stream: stream::StreamPorts,
        probed: Port<Value<Probed>>,
    }

    impl Ports for ProbeIo {
        fn declare(io: &mut Io) -> Self {
            Self {
                stream: probe_stream().declare_owner(io),
                probed: io.offer("probe", RAY_PROBE),
            }
        }
    }

    struct ProbePass {
        decls: Vec<PortDecl>,
        io: ProbeIo,
        probed: Probed,
    }

    impl Feature for Probe {
        fn id(&self) -> &'static str {
            "test.ray_probe"
        }

        fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
            registrar.node(
                pass_node(
                    "ray_probe",
                    "Ray Probe",
                    "Passes: Test",
                    "A ray stream's consumer.",
                    |build| {
                        let stream = probe_stream();
                        let (decls, io) = ProbeIo::declared(Vec::new());
                        build.graph.add_pass(Box::new(ProbePass {
                            probed: Probed {
                                buffers: Arc::new(StreamBuffers::new(build.env.device, &stream)),
                                tracers: stream::tracer_names(build.env).into(),
                            },
                            decls,
                            io,
                        }));
                        stream::trace(build, &stream)?;
                        Ok(())
                    },
                )
                .with_ports::<ProbeIo>()
                .once_per_frame()
                .in_slot(Slot::Geometry, 50),
            );
        }
    }

    impl RenderPass for ProbePass {
        fn name(&self) -> &'static str {
            "RayProbe"
        }

        fn ports(&self) -> &[PortDecl] {
            &self.decls
        }

        fn offer(&self, io: &mut PassIo<'_>) {
            io.publish(self.io.probed, self.probed.clone());
        }

        fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
            let rays: Vec<SceneRay> = DIRECTIONS
                .iter()
                .map(|d| ray(EYE, *d, 100.0, 0.0, MASK_ALL))
                .collect();
            let buffers = &self.probed.buffers;
            ctx.write_buffer(&buffers.rays, 0, bytemuck::cast_slice(&rays));
            ctx.write_buffer(
                &buffers.header,
                0,
                bytemuck::bytes_of(&stream::StreamHeader::of(6)),
            );
            ctx.write_buffer(&buffers.hits, 0, bytemuck::cast_slice(&[HELD; 6]));
            Ok(())
        }

        fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
            Ok(())
        }

        fn publish(&self, io: &mut PassIo<'_>) {
            self.probed.buffers.publish(&self.io.stream, io);
        }
    }

    fn scene_db(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> pulsar_scenedb::SceneDb {
        let mut scene_db = pulsar_scenedb::SceneDb::new();
        let ctx = pulsar_scenedb::gpu::EngineGpuContext::new(device.clone(), queue.clone());
        let store = pulsar_scenedb::gpu::SceneGpuStore::new(
            &ctx,
            pulsar_scenedb::gpu::SceneGpuConfig {
                classes: Vec::new(),
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        );
        MeshComponent::register_gpu_columns_growable(&store, 64, device);
        MaterialComponent::register_gpu_columns_growable(&store, 64, device);
        StaticObjectComponent::register_gpu_columns_growable(&store, 64, device);
        // A texture store: the materials' table the drawers and the hit
        // programs sample.
        let textures = Arc::new(std::sync::RwLock::new(
            pulsar_scenedb::gpu::TextureStore::with_reserved_slots(
                16,
                helio_core::TEXTURE_TABLE_RESERVED_SLOTS,
            ),
        ));
        scene_db.world.attach_gpu_mirror(
            pulsar_scenedb::gpu::GpuMirrorHandle::new(Arc::new(store), queue.clone())
                .with_texture_store(textures)
                .unwrap(),
        );
        scene_db
    }

    /// An axis-aligned box of half extent `half` at `centre` in `colour`,
    /// roughness 0.8.
    fn spawn_box(world: &mut pulsar_scenedb::World, centre: Vec3, half: Vec3, colour: [f32; 3]) {
        spawn_box_with(
            world,
            centre,
            half,
            MaterialComponent::from(helio_mats::MaterialRow::new(
                [colour[0], colour[1], colour[2], 1.0],
                0.8,
                0.0,
                [0.0; 3],
                0.0,
            )),
        );
    }

    /// An axis-aligned box of half extent `half` at `centre` drawn with
    /// `row`: each face UV 0..1, its tangent along +u.
    fn spawn_box_with(
        world: &mut pulsar_scenedb::World,
        centre: Vec3,
        half: Vec3,
        row: MaterialComponent,
    ) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for axis in 0..3 {
            for sign in [-1.0f32, 1.0] {
                let n =
                    Vec3::from_array(std::array::from_fn(|k| if k == axis { sign } else { 0.0 }));
                let (u, v) = (
                    Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 1) % 3))),
                    Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 2) % 3))),
                );
                let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
                let base = vertices.len() as u32;
                for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let p = (n + u * a + v * b) * half;
                    vertices.push(helio_mesh_api::PackedVertex::from_components(
                        p.to_array(),
                        n.to_array(),
                        [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                        u.to_array(),
                        1.0,
                    ));
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        let mesh = world.spawn();
        world.insert(mesh, MeshComponent { vertices, indices });
        let material = world.spawn();
        world.insert(material, row);
        let store = world.gpu_mirror().cloned().unwrap();
        let vertex_range = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
        let index_range = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
        let object = StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material.index(),
            material.generation().wrapping_add(1),
            Mat4::from_translation(centre),
            [centre.x, centre.y, centre.z, half.length()],
            index_range.count,
            index_range.offset,
            vertex_range.offset as i32,
            row.material_class,
            0,
            0,
        ));
        let entity = world.spawn();
        world.insert(entity, object);
    }

    /// A closed room: floor (top at 0), ceiling (bottom at 4), walls at
    /// +-5 (red at -x).
    fn room(world: &mut pulsar_scenedb::World) {
        let white = [0.7; 3];
        spawn_box(
            world,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(5.5, 0.25, 5.5),
            white,
        );
        spawn_box(
            world,
            Vec3::new(0.0, 4.25, 0.0),
            Vec3::new(5.5, 0.25, 5.5),
            white,
        );
        spawn_box(
            world,
            Vec3::new(-5.25, 2.0, 0.0),
            Vec3::new(0.25, 2.5, 5.5),
            [0.7, 0.1, 0.1],
        );
        spawn_box(
            world,
            Vec3::new(5.25, 2.0, 0.0),
            Vec3::new(0.25, 2.5, 5.5),
            white,
        );
        spawn_box(
            world,
            Vec3::new(0.0, 2.0, -5.25),
            Vec3::new(5.5, 2.5, 0.25),
            white,
        );
        spawn_box(
            world,
            Vec3::new(0.0, 2.0, 5.25),
            Vec3::new(5.5, 2.5, 0.25),
            white,
        );
    }

    /// The probe's stream in the deferred graph of a mesh scene: the meshes
    /// answer it (registered by their feature set), leave its rows as they
    /// were on frames without a TLAS, and on frames with one write each
    /// ray's room face with its surface (the material table's roughness).
    #[test]
    fn a_stream_in_a_mesh_scene_s_graph_is_answered_by_the_meshes() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
        else {
            return;
        };
        // Software Vulkan too, which runs these passes.
        let features = helio::required_wgpu_features(adapter.features());
        if !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            eprintln!("no ray queries: skipped");
            return;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        }))
        .unwrap();
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut scene = scene_db(&device, &queue);
        room(&mut scene.world);
        let config = helio::RendererConfig::new(64, 64, wgpu::TextureFormat::Rgba8Unorm);
        let mut renderer =
            helio::RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
                .with_graph(helio_mesh_host::presets::with(
                    helio_presets::Preset::Deferred,
                    &helio_feature_api::FeatureSet::new().with(Probe),
                ))
                .with_external_device()
                .build(
                    device.clone(),
                    queue.clone(),
                    config.width,
                    config.height,
                    config.surface_format,
                );
        let probe = renderer.offered(RAY_PROBE).expect("no probe in the graph");
        let meshes = probe
            .tracers
            .iter()
            .position(|name| *name == "meshes")
            .unwrap_or_else(|| panic!("the meshes do not trace: {:?}", probe.tracers));
        let id = TracerId(meshes as u32 + 1);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        let camera = helio::Camera::perspective_look_at(
            Vec3::new(-2.0, 1.7, 3.0),
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::Y,
            1.0,
            1.0,
            0.1,
            100.0,
        );
        let rows = |renderer: &helio::Renderer| {
            let probe = renderer.offered(RAY_PROBE).unwrap();
            (
                read_from::<SceneHit>(&device, &queue, &probe.buffers.hits),
                read_from::<SceneSurface>(
                    &device,
                    &queue,
                    probe.buffers.surfaces.as_ref().unwrap(),
                ),
            )
        };
        // No TLAS published: the rows as the probe left them.
        for _ in 0..2 {
            scene.world.flush_gpu_mirror(&queue);
            renderer.render(&camera, &view).unwrap();
        }
        assert_eq!(rows(&renderer).0, [HELD; 6], "rows changed without a TLAS");
        let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
        for _ in 0..3 {
            scene.world.flush_gpu_mirror(&queue);
            rays.prepare(&scene.world).unwrap();
            rays.publish(&mut renderer);
            renderer.render(&camera, &view).unwrap();
        }
        assert!(
            renderer
                .graph_members()
                .iter()
                .any(|name| name.starts_with("MeshRays ")),
            "no mesh tracer in the graph"
        );
        let (hits, surfaces) = rows(&renderer);
        for (k, (hit, surface)) in hits.iter().zip(&surfaces).enumerate() {
            assert_eq!(hit.tracer(), id, "ray {k}: {hit:?}");
            assert!(
                (hit.t - DISTANCES[k]).abs() < 1e-3,
                "ray {k}: t {} want {}",
                hit.t,
                DISTANCES[k]
            );
            assert!(!hit.inside(), "ray {k}");
            let n = Vec3::from(stream::unpack_unit(surface.normal));
            assert!(angle(n, -DIRECTIONS[k]) < 1e-3, "ray {k}: normal {n}");
            assert!(
                (surface.roughness() - 0.8).abs() < 0.01,
                "ray {k}: {surface:?}"
            );
            let colour = surface.base_color();
            let want = if k == 1 { [0.7, 0.1, 0.1] } else { [0.7; 3] };
            for c in 0..3 {
                assert!((colour[c] - want[c]).abs() < 0.01, "ray {k}: {colour:?}");
            }
        }
        let error = pollster::block_on(errors.pop());
        assert!(error.is_none(), "{error:?}");
    }

    /// A glowing material that does not light the scene takes no emitter slot;
    /// one that does takes one.
    #[test]
    fn a_material_opted_out_of_lighting_takes_no_emitter_slot() {
        let Some(gpu) = gpu() else { return };
        let glow = helio_mats::asset::SurfaceValues {
            emissive: [1.0, 0.8, 0.6],
            emissive_intensity: 4.0,
            ..Default::default()
        };
        let emitters = |lights: bool| {
            let mut scene = scene_db(&gpu.device, &Arc::new(gpu.queue.clone()));
            let world = &mut scene.world;
            let surface = helio_mats::asset::SurfaceValues {
                emissive_lights_scene: lights,
                ..glow
            };
            let row = helio_mats::MaterialRow::from(
                surface.row([helio_mats::GpuMaterial::NO_TEXTURE; 5]),
            );
            spawn_box_with(
                world,
                Vec3::new(0.0, 0.0, -5.0),
                Vec3::splat(1.0),
                MaterialComponent::from(row),
            );
            world.flush_gpu_mirror(&gpu.queue);
            let mut projection =
                SceneDbRayTracing::partial(gpu.device.clone(), Arc::new(gpu.queue.clone()));
            projection.prepare(world).unwrap();
            projection.emitters().map_or(0, |emitters| emitters.live)
        };
        assert_eq!(emitters(true), 1, "a glowing box lights the scene");
        assert_eq!(emitters(false), 0, "opted out: no emitter slot");
    }

    /// The standalone projection (`SceneDbRayTracing`) culls by distance and
    /// angle from the eye its host gives, and the meshes' tracer then sees
    /// only what it holds: a 1 m box 1 km away (0.11 degrees) is left out,
    /// a 40 m wall at the same distance (2.3 degrees) and a box near the eye
    /// are traced; without an eye every object is.
    #[test]
    fn the_standalone_projection_traces_what_its_culling_keeps() {
        let Some(gpu) = gpu() else { return };
        let mut scene = scene_db(&gpu.device, &Arc::new(gpu.queue.clone()));
        let world = &mut scene.world;
        spawn_box(world, Vec3::new(0.0, 0.0, -5.0), Vec3::splat(1.0), [0.5; 3]);
        spawn_box(
            world,
            Vec3::new(1000.0, 0.0, 0.0),
            Vec3::splat(0.5),
            [0.5; 3],
        );
        spawn_box(
            world,
            Vec3::new(0.0, 0.0, 1000.0),
            Vec3::new(20.0, 20.0, 0.5),
            [0.5; 3],
        );
        world.flush_gpu_mirror(&gpu.queue);
        let mut projection =
            SceneDbRayTracing::partial(gpu.device.clone(), Arc::new(gpu.queue.clone()));
        let rays = [
            ray(Vec3::ZERO, -Vec3::Z, 2000.0, 0.0, MASK_ALL),
            ray(Vec3::ZERO, Vec3::X, 2000.0, 0.0, MASK_ALL),
            ray(Vec3::ZERO, Vec3::Z, 2000.0, 0.0, MASK_ALL),
        ];
        let table = materials(gpu, &[material(0.5, 0.0); 4]);
        let store = world.gpu_mirror().unwrap().store();
        let pool = |key: helio_core::BufferKey| store.resolve_buffer_handle(key).unwrap().buffer;
        let (vertices, indices) = (
            pool(helio_mesh_api::MESH_VERTICES.key()),
            pool(helio_mesh_api::MESH_INDICES.key()),
        );
        let shoot = |projection: &mut SceneDbRayTracing| {
            projection.prepare(world).unwrap();
            let scene_rays = projection.scene_rays().unwrap();
            let instances = scene_rays.buffer(helio_mesh_api::RAY_INSTANCES).unwrap();
            let scene = MeshRayScene {
                tlas: &scene_rays.tlas,
                instances,
                space_groups: scene_rays.buffer(helio_mesh_api::RAY_SPACE_GROUPS),
                vertices: &vertices,
                indices: &indices,
                proxies: None,
                skinned: None,
            };
            let hits = MeshHitScene {
                instances,
                transforms: scene_rays
                    .buffer(helio_mesh_api::RAY_INSTANCE_TRANSFORMS)
                    .unwrap(),
                vertices: &vertices,
                indices: &indices,
                proxies: None,
                skinned: None,
            };
            let traced = trace_scene(gpu, &rays, scene, hits, &table);
            traced.hits.iter().map(|h| h.t).collect::<Vec<f32>>()
        };
        projection.set_view(
            Some(glam::DVec3::ZERO),
            helio_pass_mesh_rays::RayTracingSettings::default(),
        );
        let culled = shoot(&mut projection);
        assert_eq!(projection.culled_count(), 1, "the far small box");
        assert!((culled[0] - 4.0).abs() < 1e-3, "the near box: {culled:?}");
        assert_eq!(culled[1], 0.0, "the far small box is culled: {culled:?}");
        assert!(
            (culled[2] - 999.5).abs() < 1e-2,
            "the far wall stays: {culled:?}"
        );
        projection.set_view(None, helio_pass_mesh_rays::RayTracingSettings::default());
        let all = shoot(&mut projection);
        assert_eq!(projection.culled_count(), 0);
        assert!(
            (all[1] - 999.5).abs() < 1e-2,
            "every object without an eye: {all:?}"
        );
    }

    // ── The projection, seen through its occlusion answers ────────────────

    /// A sheet across the x axis at x = `x` (one triangle 200 m across),
    /// casting shadows, drawn with `material` (an entity holding a
    /// `MaterialComponent`): its mesh's and its object's entities.
    fn spawn_sheet(
        world: &mut pulsar_scenedb::World,
        x: f32,
        material: pulsar_scenedb::Entity,
    ) -> (pulsar_scenedb::Entity, pulsar_scenedb::Entity) {
        let mesh = world.spawn();
        let vertices = [[x, -100.0, -100.0], [x, 100.0, -100.0], [x, 0.0, 100.0]]
            .map(|position| helio_mesh_api::PackedVertex {
                position,
                ..Default::default()
            })
            .to_vec();
        world.insert(
            mesh,
            MeshComponent {
                vertices,
                indices: vec![0, 1, 2],
            },
        );
        let object = world.spawn();
        sheet_object(world, object, mesh, material);
        (mesh, object)
    }

    /// `object` as the shadow-casting instance of `mesh` drawn with
    /// `material`, where the mesh stands.
    fn sheet_object(
        world: &mut pulsar_scenedb::World,
        object: pulsar_scenedb::Entity,
        mesh: pulsar_scenedb::Entity,
        material: pulsar_scenedb::Entity,
    ) {
        let store = world.gpu_mirror().cloned().unwrap();
        let vertices = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
        let indices = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
        world.insert(
            object,
            StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
                mesh.index(),
                mesh.generation().wrapping_add(1),
                material.index(),
                material.generation().wrapping_add(1),
                Mat4::IDENTITY,
                [0.0, 0.0, 0.0, 200.0],
                indices.count,
                indices.offset,
                vertices.offset as i32,
                0,
                0,
                helio_mesh_api::INSTANCE_FLAG_CASTS_SHADOW,
            )),
        );
    }

    /// A rough white material's entity.
    fn white(world: &mut pulsar_scenedb::World) -> pulsar_scenedb::Entity {
        let material = world.spawn();
        world.insert(
            material,
            MaterialComponent::from(helio_mats::MaterialRow::new(
                [1.0; 4], 0.5, 0.0, [0.0; 3], 0.0,
            )),
        );
        material
    }

    /// Moves every vertex of `mesh` along x by `dx`. An edited mesh stands
    /// elsewhere in the pools, so `object`, which draws it, is pointed there.
    fn edit_mesh(
        gpu: &Gpu,
        world: &mut pulsar_scenedb::World,
        mesh: pulsar_scenedb::Entity,
        object: pulsar_scenedb::Entity,
        dx: f32,
    ) {
        for vertex in &mut world.get_mut::<MeshComponent>(mesh).unwrap().vertices {
            vertex.position[0] += dx;
        }
        world.flush_gpu_mirror(&gpu.queue);
        let store = world.gpu_mirror().cloned().unwrap();
        let vertices = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
        let indices = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
        let mut row = world.get_mut::<StaticObjectComponent>(object).unwrap();
        row.first_index = indices.offset;
        row.vertex_offset = vertices.offset as i32;
    }

    /// What `projection` (prepared for `world` first) lets through along
    /// the x axis from the origin over 10 m (an occlusion ray the meshes
    /// trace against the projection's TLAS and rows), or the preparation's
    /// failure.
    fn through_projection(
        gpu: &Gpu,
        projection: &mut SceneDbRayTracing,
        world: &mut pulsar_scenedb::World,
    ) -> Result<Vec3, String> {
        world.flush_gpu_mirror(&gpu.queue);
        projection.prepare(world).map_err(|e| e.to_string())?;
        let scene_rays = projection
            .scene_rays()
            .expect("a prepared projection has a ray scene");
        let store = world.gpu_mirror().unwrap().store();
        let pool = |key: helio_core::BufferKey| store.resolve_buffer_handle(key).unwrap().buffer;
        let (vertices, indices) = (
            pool(helio_mesh_api::MESH_VERTICES.key()),
            pool(helio_mesh_api::MESH_INDICES.key()),
        );
        let instances = scene_rays.buffer(helio_mesh_api::RAY_INSTANCES).unwrap();
        let scene = MeshRayScene {
            tlas: &scene_rays.tlas,
            instances,
            space_groups: scene_rays.buffer(helio_mesh_api::RAY_SPACE_GROUPS),
            vertices: &vertices,
            indices: &indices,
            proxies: None,
            skinned: None,
        };
        let hits = MeshHitScene {
            instances,
            transforms: scene_rays
                .buffer(helio_mesh_api::RAY_INSTANCE_TRANSFORMS)
                .unwrap(),
            vertices: &vertices,
            indices: &indices,
            proxies: None,
            skinned: None,
        };
        let table = materials(gpu, &[material(0.5, 0.0); 8]);
        let rays = [ray(Vec3::ZERO, Vec3::X, 10.0, 0.0, MASK_ALL)];
        let traced = trace_scene_as(gpu, RayClass::Occlusion, &rays, scene, hits, &table);
        Ok(Vec3::from(traced.hits[0].through()))
    }

    /// Whether `v` lets `want` through in every channel, to the row's
    /// 10-bit packing.
    fn lets(v: Vec3, want: f32) -> bool {
        (v - Vec3::splat(want)).abs().max_element() <= 1.0 / 1023.0
    }

    /// The full projection (`SceneDbRayTracing::new`, shadow casters only)
    /// follows the scene, as the meshes' tracer answers through it: a sheet
    /// added blocks the ray; made glass with a transmission, it lets that
    /// through; an opaque second instance of the same mesh blocks again and,
    /// removed, leaves the glass; a transmission that is no colour, or a
    /// cut-out in a full projection, fails the preparation and leaves no ray
    /// scene to publish (a frame then has no TLAS, never the last good
    /// one's); the mesh edited in place (its BLAS rebuilt: a mesh is
    /// `Dynamic` unless it says otherwise), the object moved (its instance
    /// rewritten) and the object removed each show at once.
    #[test]
    fn the_projection_follows_edits_moves_transmission_and_removal() {
        use helio_mesh_host::ray_tracing::RayTransmission;
        let Some(gpu) = gpu() else { return };
        let queue = Arc::new(gpu.queue.clone());
        let mut scene = scene_db(&gpu.device, &queue);
        let world = &mut scene.world;
        let mut projection = SceneDbRayTracing::new(gpu.device.clone(), queue.clone());
        let mut through = |p: &mut SceneDbRayTracing, w: &mut pulsar_scenedb::World| {
            through_projection(gpu, p, w)
        };
        assert!(
            lets(through(&mut projection, world).unwrap(), 1.0),
            "nothing to stop it"
        );
        let material = white(world);
        let (mesh, object) = spawn_sheet(world, 5.0, material);
        assert!(
            lets(through(&mut projection, world).unwrap(), 0.0),
            "the sheet added"
        );
        world.get_mut::<MaterialComponent>(material).unwrap().flags |= helio_mats::FLAG_ALPHA_BLEND;
        world.insert(material, RayTransmission([1.0; 3]));
        assert!(
            lets(through(&mut projection, world).unwrap(), 1.0),
            "clear glass"
        );
        // One mesh drawn with two materials: the opaque instance blocks.
        let opaque = white(world);
        let second = world.spawn();
        sheet_object(world, second, mesh, opaque);
        assert!(
            lets(through(&mut projection, world).unwrap(), 0.0),
            "the opaque instance"
        );
        world.despawn(second);
        assert!(
            lets(through(&mut projection, world).unwrap(), 1.0),
            "its removal keeps the glass"
        );
        world.insert(material, RayTransmission([0.25; 3]));
        assert!(
            lets(through(&mut projection, world).unwrap(), 0.25),
            "tinted glass"
        );
        world.insert(material, RayTransmission([f32::NAN; 3]));
        assert!(
            through(&mut projection, world).is_err(),
            "no colour fails the build"
        );
        assert!(projection.scene_rays().is_none(), "and leaves no ray scene");
        world.remove::<RayTransmission>(material);
        world.get_mut::<MaterialComponent>(material).unwrap().flags &=
            !helio_mats::FLAG_ALPHA_BLEND;
        assert!(
            lets(through(&mut projection, world).unwrap(), 0.0),
            "opaque again"
        );
        edit_mesh(gpu, world, mesh, object, 20.0);
        assert!(
            lets(through(&mut projection, world).unwrap(), 1.0),
            "the mesh edited past the ray"
        );
        {
            let mut row = world.get_mut::<StaticObjectComponent>(object).unwrap();
            *row = row
                .with_transform(
                    Mat4::from_translation(Vec3::new(-20.0, 0.0, 0.0)),
                    [0.0, 0.0, 0.0, 200.0],
                )
                .into();
        }
        assert!(
            lets(through(&mut projection, world).unwrap(), 0.0),
            "the object moved back"
        );
        world.get_mut::<MaterialComponent>(material).unwrap().flags |= helio_mats::FLAG_ALPHA_TEST;
        assert!(
            through(&mut projection, world).is_err(),
            "a cut-out fails a full projection"
        );
        assert!(projection.scene_rays().is_none());
        world.get_mut::<MaterialComponent>(material).unwrap().flags &= !helio_mats::FLAG_ALPHA_TEST;
        world.despawn(object);
        assert!(
            lets(through(&mut projection, world).unwrap(), 1.0),
            "the object removed"
        );
    }

    /// A mesh whose `Movability` says it does not deform keeps its BLAS when
    /// its vertices are written in place (the promise is not checked: no hash of its
    /// vertices is taken), and marked `Dynamic` it is rebuilt from them.
    #[test]
    fn a_mesh_that_does_not_deform_keeps_its_blas_until_marked_dynamic() {
        use helio_core::Movability;
        let Some(gpu) = gpu() else { return };
        let queue = Arc::new(gpu.queue.clone());
        let mut scene = scene_db(&gpu.device, &queue);
        let world = &mut scene.world;
        let mut projection = SceneDbRayTracing::new(gpu.device.clone(), queue.clone());
        let material = white(world);
        let (mesh, object) = spawn_sheet(world, 5.0, material);
        world.insert(mesh, Movability::Static);
        let through = |p: &mut SceneDbRayTracing, w: &mut pulsar_scenedb::World| {
            through_projection(gpu, p, w).unwrap()
        };
        assert!(
            lets(through(&mut projection, world), 0.0),
            "the static sheet"
        );
        let builds = projection.blas_counters().builds;
        // An edit through the World moves the mesh's range: built again.
        edit_mesh(gpu, world, mesh, object, 20.0);
        assert!(
            lets(through(&mut projection, world), 1.0),
            "a static mesh whose range moved is rebuilt"
        );
        let moved = projection.blas_counters().builds;
        assert_eq!(moved, builds + 1);
        // Written where it stands, back in the ray's way: not read again, even
        // by a rescan (which the insert makes).
        let mut vertices = world.get::<MeshComponent>(mesh).unwrap().vertices.clone();
        for vertex in &mut vertices {
            vertex.position[0] -= 20.0;
        }
        let store = world.gpu_mirror().cloned().unwrap();
        let range = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
        store
            .store()
            .var_len_pool::<helio_mesh_api::PackedVertex>(helio_mesh_api::MESH_VERTICES.key())
            .unwrap()
            .write_at_offset(&gpu.queue, range.offset, &vertices);
        world.insert(mesh, Movability::Static);
        assert!(
            lets(through(&mut projection, world), 1.0),
            "a static mesh traces the BLAS it built"
        );
        assert_eq!(projection.blas_counters().builds, moved, "no rebuild");
        world.insert(mesh, Movability::Dynamic);
        assert!(
            lets(through(&mut projection, world), 0.0),
            "a dynamic mesh is rebuilt from its vertices"
        );
        assert!(projection.blas_counters().builds > moved);
    }

    // ── One surface, two encodings ─────────────────────────────────────────

    /// The view the comparison renders.
    const VIEW: u32 = 64;
    /// The pixels it compares: every fourth, each with its four neighbours
    /// (a sample counts only where all five meet the same section, clear of
    /// silhouettes).
    fn probe_pixels() -> Vec<[u32; 2]> {
        let mut pixels = Vec::new();
        for y in (4..VIEW - 4).step_by(4) {
            for x in (4..VIEW - 4).step_by(4) {
                for [dx, dy] in [[0i32, 0], [1, 0], [-1, 0], [0, 1], [0, -1]] {
                    pixels.push([(x as i32 + dx) as u32, (y as i32 + dy) as u32]);
                }
            }
        }
        pixels
    }

    /// Camera rays through [`probe_pixels`] (a `Full` stream, each as wide
    /// as its pixel), traced; then the G-buffer's surface at the same
    /// pixels, decoded with the frame's `gbuffer_surface_at` and packed as a
    /// hit's (`scene_surface_pack`), so both are read with one unpacker.
    struct SurfaceProbe;

    const CAMERA_RAYS: Contract<Value<Probed>> =
        Contract::value("test.camera_rays", "test.camera_rays");
    /// The G-buffer's surfaces at the pixels.
    const AT_PIXELS: Contract<Value<wgpu::Buffer>> =
        Contract::value("test.gbuffer_at_pixels", "test.gbuffer_at_pixels");

    fn camera_stream() -> Stream {
        Stream::new(
            "mesh_rays_camera",
            RayClass::Nearest,
            probe_pixels().len() as u32,
        )
        .with_detail(SurfaceDetail::Full)
    }

    struct CameraRaysIo {
        stream: stream::StreamPorts,
        probed: Port<Value<Probed>>,
    }

    impl Ports for CameraRaysIo {
        fn declare(io: &mut Io) -> Self {
            Self {
                stream: camera_stream().declare_owner(io),
                probed: io.offer("camera", CAMERA_RAYS),
            }
        }
    }

    /// What the deferred lighting reads the surface from: the G-buffer's
    /// albedo, normal, ORM, emissive, lobes and specular targets.
    struct AtPixelsIo {
        material: helio_frame_api::gbuffer::GBufferReads,
        emissive: Port<Texture>,
        surfaces: Port<Value<wgpu::Buffer>>,
    }

    impl Ports for AtPixelsIo {
        fn declare(io: &mut Io) -> Self {
            use helio_frame_api::gbuffer::{GBufferReads, EMISSIVE};
            Self {
                material: GBufferReads::declare(io),
                emissive: io.read(EMISSIVE.name, EMISSIVE),
                surfaces: io.offer("at_pixels", AT_PIXELS),
            }
        }
    }

    struct CameraRaysPass {
        decls: Vec<PortDecl>,
        io: CameraRaysIo,
        probed: Probed,
    }

    struct GBufferAtPixelsPass {
        decls: Vec<PortDecl>,
        io: AtPixelsIo,
        pipeline: wgpu::ComputePipeline,
        layout: wgpu::BindGroupLayout,
        pixels: wgpu::Buffer,
        surfaces: wgpu::Buffer,
    }

    const GBUFFER_AT_PIXELS: &str = "//!use frame_ray_stream
//!use frame_surface
//!use frame_ray_surface
@group(0) @binding(0) var albedo: texture_2d<f32>;
@group(0) @binding(1) var normal: texture_2d<u32>;
@group(0) @binding(2) var orm: texture_2d<f32>;
@group(0) @binding(3) var emissive: texture_2d<u32>;
@group(0) @binding(4) var lobes: texture_2d<u32>;
@group(0) @binding(5) var specular: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> pixels: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> surfaces: array<SceneSurface>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&pixels) { return; }
    let dims = textureDimensions(albedo);
    let p = vec2<i32>(pixels[id.x] * dims / vec2<u32>(64u));
    let s = gbuffer_surface_at(GBufferSurfaceTexels(
        textureLoad(albedo, p, 0), textureLoad(normal, p, 0).x, textureLoad(orm, p, 0),
        textureLoad(emissive, p, 0).x, textureLoad(lobes, p, 0).xy, textureLoad(specular, p, 0).x));
    surfaces[id.x] = scene_surface_pack(s, s.normal);
}
";

    impl Feature for SurfaceProbe {
        fn id(&self) -> &'static str {
            "test.surface_probe"
        }

        fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
            registrar.node(
                pass_node(
                    "surface_probe",
                    "Surface Probe",
                    "Passes: Test",
                    "Camera rays and the G-buffer at the same pixels.",
                    |build| {
                        let count = probe_pixels().len() as u32;
                        let stream = camera_stream();
                        let (decls, io) = CameraRaysIo::declared(Vec::new());
                        build.graph.add_pass(Box::new(CameraRaysPass {
                            probed: Probed {
                                buffers: Arc::new(StreamBuffers::new(build.env.device, &stream)),
                                tracers: stream::tracer_names(build.env).into(),
                            },
                            decls,
                            io,
                        }));
                        stream::trace(build, &stream)?;
                        let device = build.env.device;
                        let texture = |binding| wgpu::BindGroupLayoutEntry {
                            binding,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                // Albedo and ORM are colours, the rest words.
                                sample_type: if matches!(binding, 0 | 2) {
                                    wgpu::TextureSampleType::Float { filterable: false }
                                } else {
                                    wgpu::TextureSampleType::Uint
                                },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        };
                        let buffer = |binding, read_only| wgpu::BindGroupLayoutEntry {
                            binding,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        };
                        let mut entries: Vec<_> = (0..6).map(texture).collect();
                        entries.push(buffer(6, true));
                        entries.push(buffer(7, false));
                        let layout =
                            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                                label: Some("gbuffer at pixels"),
                                entries: &entries,
                            });
                        let pipeline_layout =
                            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                                label: None,
                                bind_group_layouts: &[Some(&layout)],
                                immediate_size: 0,
                            });
                        let module = helio_core::shader::module_with(
                            device,
                            "gbuffer at pixels",
                            GBUFFER_AT_PIXELS,
                            &[
                                helio_frame_api::rays::stream::SNIPPET,
                                helio_frame_api::gbuffer::SURFACE_SNIPPET,
                                helio_frame_api::rays::stream::SURFACE_SNIPPET,
                            ],
                        );
                        let pipeline = helio_core::shader::create_compute_pipeline(
                            device,
                            wgpu::ComputePipelineDescriptor {
                                label: Some("gbuffer at pixels"),
                                layout: Some(&pipeline_layout),
                                module: &module,
                                entry_point: Some("main"),
                                compilation_options: Default::default(),
                                cache: None,
                            },
                        );
                        let pixels: Vec<u32> = probe_pixels().into_iter().flatten().collect();
                        let pixels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("probe pixels"),
                            contents: bytemuck::cast_slice(&pixels),
                            usage: wgpu::BufferUsages::STORAGE,
                        });
                        let surfaces = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("gbuffer surfaces at pixels"),
                            size: u64::from(count) * SceneSurface::BYTES,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                            mapped_at_creation: false,
                        });
                        let (decls, io) = AtPixelsIo::declared(Vec::new());
                        build.graph.add_pass(Box::new(GBufferAtPixelsPass {
                            decls,
                            io,
                            pipeline,
                            layout,
                            pixels,
                            surfaces,
                        }));
                        Ok(())
                    },
                )
                .with_ports::<CameraRaysIo>()
                .with_ports::<AtPixelsIo>()
                .once_per_frame()
                .in_slot(Slot::Geometry, 50),
            );
        }
    }

    impl RenderPass for CameraRaysPass {
        fn name(&self) -> &'static str {
            "CameraRays"
        }

        fn ports(&self) -> &[PortDecl] {
            &self.decls
        }

        fn offer(&self, io: &mut PassIo<'_>) {
            io.publish(self.io.probed, self.probed.clone());
        }

        fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
            let camera = ctx.camera_data;
            let inverse = Mat4::from_cols_array(&camera.inv_view_proj);
            let eye = Vec3::from_slice(&camera.position_near[..3]);
            let through = |x: f32, y: f32| {
                let ndc = glam::Vec4::new(
                    2.0 * x / VIEW as f32 - 1.0,
                    1.0 - 2.0 * y / VIEW as f32,
                    0.5,
                    1.0,
                );
                let p = inverse * ndc;
                (p.truncate() / p.w - eye).normalize()
            };
            let rays: Vec<SceneRay> = probe_pixels()
                .iter()
                .map(|&[x, y]| {
                    // Where the raster sampled this pixel: its centre moved
                    // by the frame's jitter (the basis is unjittered).
                    let jitter = helio_core::temporal::ray_jitter_from_ndc(
                        [camera.jitter_frame[0], camera.jitter_frame[1]],
                        [VIEW, VIEW],
                    );
                    let (x, y) = (x as f32 + 0.5 + jitter[0], y as f32 + 0.5 + jitter[1]);
                    let dir = through(x, y);
                    // A pixel's angle: the cone the raster's derivatives span.
                    let spread = angle(dir, through(x + 1.0, y));
                    ray(eye, dir, 1000.0, spread, MASK_ALL)
                })
                .collect();
            let buffers = &self.probed.buffers;
            ctx.write_buffer(&buffers.rays, 0, bytemuck::cast_slice(&rays));
            ctx.write_buffer(
                &buffers.header,
                0,
                bytemuck::bytes_of(&stream::StreamHeader::of(rays.len() as u32)),
            );
            ctx.write_buffer(
                &buffers.hits,
                0,
                bytemuck::cast_slice(&vec![SceneHit::default(); rays.len()]),
            );
            Ok(())
        }

        fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
            Ok(())
        }

        fn publish(&self, io: &mut PassIo<'_>) {
            self.probed.buffers.publish(&self.io.stream, io);
        }
    }

    impl RenderPass for GBufferAtPixelsPass {
        fn name(&self) -> &'static str {
            "GBufferAtPixels"
        }

        fn ports(&self) -> &[PortDecl] {
            &self.decls
        }

        fn offer(&self, io: &mut PassIo<'_>) {
            io.publish(self.io.surfaces, self.surfaces.clone());
        }

        fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
            let material = self.io.material;
            let views = [
                material.albedo,
                material.normal,
                material.orm,
                self.io.emissive,
                material.lobes,
                material.specular,
            ]
            .map(|port| ctx.view(port));
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = views
                .iter()
                .enumerate()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: self.pixels.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 7,
                resource: self.surfaces.as_entire_binding(),
            });
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &entries,
            });
            let mut cmds = ctx.graphics_cmds();
            let mut pass = cmds.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, Some(&group), &[]);
            pass.dispatch_workgroups((probe_pixels().len() as u32).div_ceil(64), 1, 1);
            Ok(())
        }
    }

    /// An RGBA8 texture of `size` with mips box-filtered from `texel(x, y)`.
    fn register_texture(
        world: &pulsar_scenedb::World,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: u32,
        texel: impl Fn(u32, u32) -> [u8; 4],
    ) -> u32 {
        let levels = size.ilog2() + 1;
        let mut level: Vec<[f32; 4]> = (0..size * size)
            .map(|i| texel(i % size, i / size).map(|c| f32::from(c)))
            .collect();
        let mut mips = Vec::new();
        let mut side = size;
        loop {
            mips.push(
                level
                    .iter()
                    .flat_map(|t| t.map(|c| c.round() as u8))
                    .collect::<Vec<u8>>(),
            );
            if side == 1 {
                break;
            }
            let half = side / 2;
            level = (0..half * half)
                .map(|i| {
                    let (x, y) = (2 * (i % half), 2 * (i / half));
                    let at = |x: u32, y: u32| level[(y * side + x) as usize];
                    std::array::from_fn(|c| {
                        (at(x, y)[c] + at(x + 1, y)[c] + at(x, y + 1)[c] + at(x + 1, y + 1)[c])
                            / 4.0
                    })
                })
                .collect();
            side = half;
        }
        let descriptor = wgpu::TextureDescriptor {
            label: Some("probe texture"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let levels: Vec<&[u8]> = mips.iter().map(Vec::as_slice).collect();
        world
            .gpu_mirror()
            .unwrap()
            .texture_store()
            .unwrap()
            .write()
            .unwrap()
            .register_mips(device, queue, &descriptor, &levels)
            .unwrap()
    }

    /// The test of "one surface, two encodings": a view rendered through the
    /// deferred graph and camera rays through the same pixels traced by the
    /// meshes as a `Full` stream; the G-buffer's surface (decoded with the
    /// frame's `gbuffer_surface_at`) and the hit's agree within the
    /// encodings' quantisation in base colour, normal, roughness, metalness
    /// and emission: a textured floor (a smooth gradient read at the
    /// pixel's footprint), a normal-mapped metallic wall and an emissive
    /// box.
    #[test]
    fn a_hit_s_surface_is_the_g_buffer_s_at_the_same_pixel() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
        else {
            return;
        };
        let features = helio::required_wgpu_features(helio::usable_adapter_features(&adapter));
        if !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            eprintln!("no ray queries: skipped");
            return;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        }))
        .unwrap();
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut scene = scene_db(&device, &queue);
        let world = &mut scene.world;
        let gradient = register_texture(world, &device, &queue, 64, |x, y| {
            [(x * 4) as u8, (y * 4) as u8, 160, 255]
        });
        // A normal map tilted toward +u (alpha 1: no spread).
        let bumps = register_texture(world, &device, &queue, 4, |_, _| [200, 128, 230, 255]);
        let none = helio_mats::GpuMaterial::NO_TEXTURE;
        let mut floor = helio_mats::MaterialRow::new([1.0; 4], 0.6, 0.0, [0.0; 3], 0.0);
        floor.tex_base_color = gradient;
        let mut wall = helio_mats::MaterialRow::new([0.2, 0.4, 0.8, 1.0], 0.3, 1.0, [0.0; 3], 0.0);
        wall.tex_normal = bumps;
        wall.flags |= helio_mats::FLAG_HAS_NORMAL_MAP;
        // The emissive box's material class has a template of its own
        // (clear coat, no coat): its hits shade by that program, binned
        // apart from the table-driven ones.
        let mut glow = helio_mats::MaterialRow::new([0.9; 4], 0.5, 0.0, [1.0, 0.5, 0.25], 3.0);
        glow.material_class = helio_mats::MATERIAL_CLASS_CLEAR_COAT;
        assert_eq!(glow.tex_base_color, none);
        spawn_box_with(
            world,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(4.0, 0.25, 4.0),
            floor.into(),
        );
        spawn_box_with(
            world,
            Vec3::new(0.0, 1.5, -2.5),
            Vec3::new(2.0, 1.5, 0.25),
            wall.into(),
        );
        spawn_box_with(
            world,
            Vec3::new(1.2, 0.5, -0.5),
            Vec3::new(0.4, 0.5, 0.4),
            glow.into(),
        );
        // The G-buffer at the view's own size: a pixel is a texel.
        let config = helio::RendererConfig::new(VIEW, VIEW, wgpu::TextureFormat::Rgba8Unorm)
            .with_render_scale(1.0);
        let mut renderer =
            helio::RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
                .with_graph(helio_mesh_host::presets::with(
                    helio_presets::Preset::Deferred,
                    &helio_feature_api::FeatureSet::new().with(SurfaceProbe),
                ))
                .with_external_device()
                .build(
                    device.clone(),
                    queue.clone(),
                    config.width,
                    config.height,
                    config.surface_format,
                );
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: VIEW,
                height: VIEW,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        let camera = helio::Camera::perspective_look_at(
            Vec3::new(0.3, 2.2, 4.0),
            Vec3::new(0.2, 0.6, -1.0),
            Vec3::Y,
            1.0,
            1.0,
            0.1,
            100.0,
        );
        let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
        // The hit programs compile off the frame, each asked for the frame
        // its hits are first seen: render (waiting for the compiles between
        // frames, as a host's loading screen does) until two frames in a row
        // had none compiling and asked for none new, so every program a hit
        // asked for is bound
        // (not a count of frames: the graph's other passes joining when the
        // scene shows content move when the hits are first seen).
        let start = std::time::Instant::now();
        let mut settled = 0;
        let mut seen = None;
        while settled < 2 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(120),
                "the hit programs never settled"
            );
            scene.world.flush_gpu_mirror(&queue);
            rays.prepare(&scene.world).unwrap();
            rays.publish(&mut renderer);
            renderer.render(&camera, &view).unwrap();
            while helio_core::compile::in_flight() > 0 {
                std::thread::yield_now();
            }
            let stats = renderer.frame_stats().latest();
            let pending = stats.get(helio_mesh_api::stats::HIT_PROGRAMS_PENDING);
            let now = stats.get(helio_mesh_api::stats::HIT_PROGRAMS_SEEN);
            let same = now.is_some() && now == seen;
            seen = now;
            settled = if pending == Some(0) && same {
                settled + 1
            } else {
                0
            };
        }
        let bins = renderer.frame_stats().latest().get("meshes.hit_bins");
        assert_eq!(
            bins,
            Some(2),
            "the hits are not binned by their programs (the table's and the clear coat's)"
        );
        let probe = renderer.offered(CAMERA_RAYS).unwrap();
        let hits = read_from::<SceneHit>(&device, &queue, &probe.buffers.hits);
        let traced =
            read_from::<SceneSurface>(&device, &queue, probe.buffers.surfaces.as_ref().unwrap());
        let at_pixels = renderer.offered(AT_PIXELS).unwrap();
        let raster = read_from::<SceneSurface>(&device, &queue, &at_pixels);
        let drawn = raster.iter().filter(|s| s.base_color != 0).count();
        let traced_count = hits.iter().filter(|h| h.t > 0.0).count();
        eprintln!(
            "{drawn} G-buffer samples drawn, {traced_count} rays hit, of {}",
            hits.len()
        );
        let mut compared = [0usize; 3];
        for (sample, five) in hits.chunks(5).enumerate() {
            let row = payload::row(&five[0]);
            if five.iter().any(|h| h.t <= 0.0 || payload::row(h) != row) {
                continue;
            }
            let k = sample * 5;
            let (hit, gb) = (&traced[k], &raster[k]);
            let what = format!("sample {sample} (row {row})");
            let (a, b) = (hit.base_color(), gb.base_color());
            for c in 0..4 {
                // RGBA8 both; a texel's mip may differ by a level.
                assert!(
                    (a[c] - b[c]).abs() <= 3.0 / 255.0,
                    "{what}: base colour/metallic {a:?} vs {b:?}"
                );
            }
            assert!(
                (hit.roughness() - gb.roughness()).abs() <= 2.0 / 255.0,
                "{what}: roughness {} vs {}",
                hit.roughness(),
                gb.roughness()
            );
            let (n_hit, n_gb) = (
                Vec3::from(stream::unpack_unit(hit.normal)),
                Vec3::from(stream::unpack_unit(gb.normal)),
            );
            assert!(
                angle(n_hit, n_gb) < 0.01,
                "{what}: normal {n_hit} vs {n_gb}"
            );
            let (e_hit, e_gb) = (
                Vec3::from(stream::unpack_radiance(hit.emissive)),
                Vec3::from(stream::unpack_radiance(gb.emissive)),
            );
            assert!(
                (e_hit - e_gb).abs().max_element() <= 0.02 * e_gb.max_element() + 1e-3,
                "{what}: emission {e_hit} vs {e_gb}"
            );
            let kind = if e_gb.max_element() > 0.5 {
                2
            } else if b[3] > 0.5 {
                1
            } else {
                0
            };
            compared[kind] += 1;
        }
        eprintln!(
            "compared: floor {}, metallic wall {}, emissive box {}",
            compared[0], compared[1], compared[2]
        );
        assert!(
            compared.iter().all(|&n| n >= 3),
            "too few clear samples of a surface: {compared:?}"
        );
        let error = pollster::block_on(errors.pop());
        assert!(error.is_none(), "{error:?}");
    }

    // ── Emitters as lights ─────────────────────────────────────────────────

    /// The emissive meshes' light sampler (`helio_pass_mesh_rays::emitters`)
    /// in a mesh scene's graph, its emitters from the standalone projection:
    ///
    /// - **Exact emission**: a textured emitter (a bright half and a dark
    ///   half) lights two points below it as a quadrature of its texels
    ///   (the hit programs' emission at a dense grid of its points, met by
    ///   rays) says, the sampler's mean within five standard errors; the
    ///   shortcut that shades each sample by its triangle's mean emission
    ///   (`MeanEmission`) misses it by far more at both.
    /// - **Stable records**: an emitter the projection culls from the rays
    ///   (2 km away) still lights a point beside it, the same light id after
    ///   the rows are laid out again (an object added) and once it is traced
    ///   again; its light matches the quadrature of its uniform emission.
    /// - **Densities**: a ray along an emitter's sample meets the emitter,
    ///   and the sampler's density answer for that hit is the sample's own.
    mod emitters {
        use super::*;
        use helio_frame_api::rays::light_samples::{
            self, LightBatch, LightBatchBuffers, LightBatchPorts, LightPdfBatch,
            LightPdfBatchBuffers, LightPdfBatchPorts, LightPdfQuery, LightQuery, LightSample,
            QUERY_AT,
        };
        use helio_frame_api::sampling::hash;
        use std::sync::Mutex;

        /// What the probe writes each frame.
        #[derive(Default)]
        struct Rows {
            queries: Vec<LightQuery>,
            rays: Vec<SceneRay>,
            asked: Vec<LightPdfQuery>,
        }

        const CAPACITY: u32 = 16384;

        /// A light batch, a nearest stream and a density batch about it.
        struct EmitterProbe(Arc<Mutex<Rows>>);

        /// The probe's rows, offered to the test.
        #[derive(Clone)]
        struct Probed {
            lights: Arc<LightBatchBuffers>,
            rays: Arc<StreamBuffers>,
            pdfs: Arc<LightPdfBatchBuffers>,
        }

        const EMITTER_PROBE: Contract<Value<Probed>> =
            Contract::value("test.emitter_probe", "test.emitter_probe");

        fn batches() -> (LightBatch, Stream, LightPdfBatch) {
            let stream = Stream::new("emitter_probe", RayClass::Nearest, CAPACITY);
            (
                LightBatch::new("emitter_probe", CAPACITY),
                stream,
                LightPdfBatch::new("emitter_probe", CAPACITY, stream),
            )
        }

        struct EmitterIo {
            lights: LightBatchPorts,
            rays: stream::StreamPorts,
            pdfs: LightPdfBatchPorts,
            probed: Port<Value<Probed>>,
        }

        impl Ports for EmitterIo {
            fn declare(io: &mut Io) -> Self {
                let (batch, stream, pdf_batch) = batches();
                Self {
                    lights: batch.declare_owner(io),
                    rays: stream.declare_owner(io),
                    pdfs: pdf_batch.declare_owner(io),
                    probed: io.offer("probe", EMITTER_PROBE),
                }
            }
        }

        struct EmitterProbePass {
            decls: Vec<PortDecl>,
            io: EmitterIo,
            probed: Probed,
            rows: Arc<Mutex<Rows>>,
        }

        impl Feature for EmitterProbe {
            fn id(&self) -> &'static str {
                "test.emitter_probe"
            }

            fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
                let rows = self.0.clone();
                registrar.node(
                    pass_node(
                        "emitter_probe",
                        "Emitter Probe",
                        "Passes: Test",
                        "A light batch, a stream and density questions.",
                        move |build| {
                            let (batch, stream, pdf_batch) = batches();
                            let (decls, io) = EmitterIo::declared(Vec::new());
                            let device = build.env.device;
                            build.graph.add_pass(Box::new(EmitterProbePass {
                                probed: Probed {
                                    lights: Arc::new(LightBatchBuffers::new(device, &batch)),
                                    rays: Arc::new(StreamBuffers::new(device, &stream)),
                                    pdfs: Arc::new(LightPdfBatchBuffers::new(device, &pdf_batch)),
                                },
                                rows: rows.clone(),
                                decls,
                                io,
                            }));
                            light_samples::sample(build, &batch)?;
                            stream::trace(build, &stream)?;
                            light_samples::pdf(build, &pdf_batch)?;
                            Ok(())
                        },
                    )
                    .with_ports::<EmitterIo>()
                    .once_per_frame()
                    .in_slot(Slot::Geometry, 50),
                );
            }
        }

        impl RenderPass for EmitterProbePass {
            fn name(&self) -> &'static str {
                "EmitterProbe"
            }

            fn ports(&self) -> &[PortDecl] {
                &self.decls
            }

            fn offer(&self, io: &mut PassIo<'_>) {
                io.publish(self.io.probed, self.probed.clone());
            }

            fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
                let rows = self.rows.lock().unwrap();
                let header = |n: usize| stream::StreamHeader::of(n as u32);
                ctx.write_buffer(
                    &self.probed.lights.header,
                    0,
                    bytemuck::bytes_of(&header(rows.queries.len())),
                );
                if !rows.queries.is_empty() {
                    ctx.write_buffer(
                        &self.probed.lights.queries,
                        0,
                        bytemuck::cast_slice(&rows.queries),
                    );
                }
                ctx.write_buffer(
                    &self.probed.rays.header,
                    0,
                    bytemuck::bytes_of(&header(rows.rays.len())),
                );
                if !rows.rays.is_empty() {
                    ctx.write_buffer(&self.probed.rays.rays, 0, bytemuck::cast_slice(&rows.rays));
                }
                ctx.write_buffer(
                    &self.probed.pdfs.header,
                    0,
                    bytemuck::bytes_of(&header(rows.asked.len())),
                );
                if !rows.asked.is_empty() {
                    ctx.write_buffer(
                        &self.probed.pdfs.queries,
                        0,
                        bytemuck::cast_slice(&rows.asked),
                    );
                }
                Ok(())
            }

            fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
                let mut cmds = ctx.graphics_cmds();
                self.probed.rays.clear(&mut cmds);
                self.probed.pdfs.clear(&mut cmds);
                Ok(())
            }

            fn publish(&self, io: &mut PassIo<'_>) {
                self.probed.lights.publish(&self.io.lights, io);
                self.probed.rays.publish(&self.io.rays, io);
                self.probed.pdfs.publish(&self.io.pdfs, io);
            }
        }

        /// A device with ray queries (none: the test returns).
        fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
            let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                }))
                .ok()?;
            // Software Vulkan too: it runs these passes (`usable_adapter_features` is
            // about the whole renderer's).
            let features = helio::required_wgpu_features(adapter.features());
            if !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
                eprintln!("no ray queries: skipped");
                return None;
            }
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    required_features: features,
                    required_limits: helio::required_wgpu_limits(adapter.limits()),
                    experimental_features: helio::required_experimental_features(features),
                    ..Default::default()
                }))
                .ok()?;
            Some((Arc::new(device), Arc::new(queue)))
        }

        /// A one-sided square of side `side` centred at `centre`, facing
        /// `normal` (UV 0..1 along `u_axis` and the other side), drawn with
        /// `row`: its object entity.
        fn spawn_square(
            world: &mut pulsar_scenedb::World,
            centre: Vec3,
            normal: Vec3,
            u_axis: Vec3,
            side: f32,
            row: MaterialComponent,
        ) -> pulsar_scenedb::Entity {
            let v_axis = normal.cross(u_axis);
            let half = side * 0.5;
            let mut vertices = Vec::new();
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = (u_axis * a + v_axis * b) * half;
                vertices.push(helio_mesh_api::PackedVertex::from_components(
                    p.to_array(),
                    normal.to_array(),
                    [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                    u_axis.to_array(),
                    1.0,
                ));
            }
            // Wound so its face's normal is `normal`.
            let indices = vec![0, 1, 2, 0, 2, 3];
            let mesh = world.spawn();
            world.insert(mesh, MeshComponent { vertices, indices });
            let material = world.spawn();
            world.insert(material, row);
            let store = world.gpu_mirror().cloned().unwrap();
            let vertex_range =
                MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
            let index_range =
                MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
            let object = StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
                mesh.index(),
                mesh.generation().wrapping_add(1),
                material.index(),
                material.generation().wrapping_add(1),
                Mat4::from_translation(centre),
                [centre.x, centre.y, centre.z, half * 1.5],
                index_range.count,
                index_range.offset,
                vertex_range.offset as i32,
                row.material_class,
                0,
                0,
            ));
            let entity = world.spawn();
            world.insert(entity, object);
            entity
        }

        fn glowing(strength: f32, texture: Option<u32>) -> MaterialComponent {
            let mut row = MaterialComponent::from(helio_mats::MaterialRow::new(
                [0.0, 0.0, 0.0, 1.0],
                1.0,
                0.0,
                [1.0, 1.0, 1.0],
                strength,
            ));
            if let Some(slot) = texture {
                row.tex_emissive = slot;
            }
            row
        }

        /// A renderer over `scene` with the probe (`mean`: shading samples by
        /// their triangle's mean emission).
        fn renderer(
            device: &Arc<wgpu::Device>,
            queue: &Arc<wgpu::Queue>,
            scene: &pulsar_scenedb::SceneDb,
            rows: &Arc<Mutex<Rows>>,
            mean: bool,
        ) -> helio::Renderer {
            let mut config = helio::RendererConfig::new(32, 32, wgpu::TextureFormat::Rgba8Unorm);
            if mean {
                config = config.with_feature(helio_pass_mesh_rays::emitters::MeanEmission);
            }
            helio::RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
                .with_graph(helio_mesh_host::presets::with(
                    helio_presets::Preset::Deferred,
                    &helio_feature_api::FeatureSet::new().with(EmitterProbe(rows.clone())),
                ))
                .with_external_device()
                .build(
                    device.clone(),
                    queue.clone(),
                    config.width,
                    config.height,
                    config.surface_format,
                )
        }

        /// A frame of `renderer` with the projection's rows published.
        struct Frames {
            view: wgpu::TextureView,
            camera: helio::Camera,
        }

        impl Frames {
            fn new(device: &wgpu::Device) -> Self {
                let target = device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: 32,
                        height: 32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                Self {
                    view: target.create_view(&Default::default()),
                    camera: helio::Camera::perspective_look_at(
                        Vec3::new(0.0, 0.5, 3.0),
                        Vec3::ZERO,
                        Vec3::Y,
                        1.0,
                        1.0,
                        0.1,
                        100.0,
                    ),
                }
            }

            fn run(
                &self,
                n: usize,
                queue: &wgpu::Queue,
                scene: &mut pulsar_scenedb::SceneDb,
                rays: &mut SceneDbRayTracing,
                renderer: &mut helio::Renderer,
            ) {
                for _ in 0..n {
                    scene.world.flush_gpu_mirror(queue);
                    rays.prepare(&scene.world).unwrap();
                    rays.publish(renderer);
                    renderer.render(&self.camera, &self.view).unwrap();
                }
            }
        }

        fn query(at: Vec3, normal: Vec3, i: u32) -> LightQuery {
            LightQuery {
                position: at.to_array(),
                width: 0.0,
                normal: stream::pack_unit(normal.to_array()),
                random: hash(i ^ 0x51ed_270b),
                pick: hash(i ^ 0x2c1b_3c6d),
                space: 0,
            }
        }

        fn luminance(c: [f32; 3]) -> f64 {
            0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
        }

        /// `(mean, standard error)` of the samples' luminance times the
        /// point's cosine.
        fn estimate(samples: &[LightSample], normal: Vec3) -> (f64, f64) {
            let n = samples.len() as f64;
            let values: Vec<f64> = samples
                .iter()
                .map(|s| {
                    let dir = Vec3::from(stream::unpack_unit(s.dir));
                    luminance(s.radiance) * f64::from(normal.dot(dir).max(0.0))
                })
                .collect();
            let mean = values.iter().sum::<f64>() / n;
            let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
            (mean, (var / n).sqrt())
        }

        /// The quadrature of an emitter at points: `grid` x `grid` rays from
        /// just in front of the square (`centre`, facing `normal`, side
        /// `side`) onto it, the hit programs' emission at each, summed with
        /// each point's geometry.
        #[allow(clippy::too_many_arguments)]
        fn quadrature(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            scene: &mut pulsar_scenedb::SceneDb,
            rays: &mut SceneDbRayTracing,
            renderer: &mut helio::Renderer,
            frames: &Frames,
            rows: &Arc<Mutex<Rows>>,
            centre: Vec3,
            normal: Vec3,
            u_axis: Vec3,
            side: f32,
            grid: u32,
            points: &[(Vec3, Vec3)],
        ) -> Vec<f64> {
            let v_axis = normal.cross(u_axis);
            let mut at = Vec::new();
            for j in 0..grid {
                for i in 0..grid {
                    let a = ((i as f32 + 0.5) / grid as f32 - 0.5) * side;
                    let b = ((j as f32 + 0.5) / grid as f32 - 0.5) * side;
                    at.push(centre + u_axis * a + v_axis * b);
                }
            }
            {
                let mut rows = rows.lock().unwrap();
                rows.queries.clear();
                rows.asked.clear();
                rows.rays = at
                    .iter()
                    .map(|p| {
                        SceneRay::new(
                            (*p + normal * 0.05).to_array(),
                            0.1,
                            (-normal).to_array(),
                            SceneRay::cone(0.0, 0.0, MASK_ALL),
                        )
                    })
                    .collect();
            }
            frames.run(1, queue, scene, rays, renderer);
            let probe = renderer.offered(EMITTER_PROBE).unwrap();
            let hits: Vec<SceneHit> = read_from(device, queue, &probe.rays.hits);
            let surfaces: Vec<SceneSurface> =
                read_from(device, queue, probe.rays.surfaces.as_ref().unwrap());
            let area = f64::from(side * side) / f64::from(grid * grid);
            points
                .iter()
                .map(|(p, n)| {
                    let mut e = 0.0;
                    for (k, y) in at.iter().enumerate() {
                        assert!(
                            hits[k].t > 0.0,
                            "the quadrature's ray {k} missed the emitter"
                        );
                        let le = luminance(stream::unpack_radiance(surfaces[k].emissive));
                        let gap = *y - *p;
                        let d2 = f64::from(gap.length_squared());
                        let l = gap.normalize();
                        let cos_i = f64::from(n.dot(l).max(0.0));
                        let cos_l = f64::from(normal.dot(-l).max(0.0));
                        e += le * cos_i * cos_l / d2 * area;
                    }
                    e
                })
                .collect()
        }

        /// The samples at `points`, `n` a point.
        #[allow(clippy::too_many_arguments)]
        fn sample_at(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            scene: &mut pulsar_scenedb::SceneDb,
            rays: &mut SceneDbRayTracing,
            renderer: &mut helio::Renderer,
            frames: &Frames,
            rows: &Arc<Mutex<Rows>>,
            points: &[(Vec3, Vec3)],
            n: u32,
        ) -> Vec<Vec<LightSample>> {
            {
                let mut rows = rows.lock().unwrap();
                rows.rays.clear();
                rows.asked.clear();
                rows.queries = points
                    .iter()
                    .enumerate()
                    .flat_map(|(k, (p, normal))| {
                        (0..n).map(move |i| query(*p, *normal, k as u32 * n + i))
                    })
                    .collect();
            }
            frames.run(1, queue, scene, rays, renderer);
            let probe = renderer.offered(EMITTER_PROBE).unwrap();
            let samples: Vec<LightSample> = read_from(device, queue, &probe.lights.samples);
            points
                .iter()
                .enumerate()
                .map(|(k, _)| samples[k * n as usize..(k + 1) * n as usize].to_vec())
                .collect()
        }

        /// The answers to `queries`.
        #[allow(clippy::too_many_arguments)]
        fn answer(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            scene: &mut pulsar_scenedb::SceneDb,
            rays: &mut SceneDbRayTracing,
            renderer: &mut helio::Renderer,
            frames: &Frames,
            rows: &Arc<Mutex<Rows>>,
            queries: Vec<LightQuery>,
        ) -> Vec<LightSample> {
            let n = queries.len();
            {
                let mut rows = rows.lock().unwrap();
                rows.rays.clear();
                rows.asked.clear();
                rows.queries = queries;
            }
            frames.run(1, queue, scene, rays, renderer);
            let probe = renderer.offered(EMITTER_PROBE).unwrap();
            let samples: Vec<LightSample> = read_from(device, queue, &probe.lights.samples);
            samples[..n].to_vec()
        }

        /// A drawn sample's point on an emitter (its triangle and where on
        /// it, in the emitter's own coordinates) asked again with an "at"
        /// query: at the draw's receiver the answer is the draw (direction,
        /// distance, density) in the emitter's area measure (its emission
        /// times `cos_l / d^2`), and from another receiver it is the same
        /// place on the panel.
        #[test]
        fn an_emitter_answers_at_the_point_a_sample_names() {
            let Some((device, queue)) = device() else {
                return;
            };
            let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut scene = scene_db(&device, &queue);
            let (centre, normal, u_axis, side) = (Vec3::new(0.0, 1.2, 0.0), -Vec3::Y, Vec3::X, 1.0);
            spawn_square(
                &mut scene.world,
                centre,
                normal,
                u_axis,
                side,
                glowing(10.0, None),
            );
            let rows = Arc::new(Mutex::new(Rows::default()));
            let mut renderer = renderer(&device, &queue, &scene, &rows, false);
            let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
            rays.set_view(None, helio_pass_mesh_rays::RayTracingSettings::default());
            let frames = Frames::new(&device);
            frames.run(12, &queue, &mut scene, &mut rays, &mut renderer);
            let (here, there) = (Vec3::new(0.2, 0.0, 0.1), Vec3::new(-0.3, 0.1, 0.25));
            let drawn = answer(
                &device,
                &queue,
                &mut scene,
                &mut rays,
                &mut renderer,
                &frames,
                &rows,
                (0..2048).map(|i| query(here, Vec3::Y, i)).collect(),
            );
            let kept: Vec<LightSample> = drawn.into_iter().filter(|s| s.found()).collect();
            assert!(kept.len() > 2000, "{} of 2048 drawn", kept.len());
            let at = |from: Vec3, s: &LightSample| LightQuery {
                position: from.to_array(),
                width: 0.0,
                normal: stream::pack_unit([0.0, 1.0, 0.0]),
                random: s.point,
                pick: s.light,
                space: QUERY_AT,
            };
            let mut asks: Vec<LightQuery> = kept.iter().map(|s| at(here, s)).collect();
            asks.extend(kept.iter().map(|s| at(there, s)));
            let answers = answer(
                &device,
                &queue,
                &mut scene,
                &mut rays,
                &mut renderer,
                &frames,
                &rows,
                asks,
            );
            let (same, other) = answers.split_at(kept.len());
            let mut triangles = [0usize; 2];
            for ((s, a), b) in kept.iter().zip(same).zip(other) {
                assert_eq!(
                    (a.light, a.point),
                    (s.light, s.point),
                    "an answer names its question"
                );
                let dir = Vec3::from(stream::unpack_unit(s.dir));
                assert!(Vec3::from(stream::unpack_unit(a.dir)).dot(dir) > 1.0 - 1e-6);
                assert!((a.distance - s.distance).abs() <= 1e-4 * s.distance);
                assert_eq!(a.pdf, 0.0, "a density is a question of its own");
                let measure = normal.dot(-dir) / (s.distance * s.distance);
                let expected = luminance(s.radiance) * f64::from(s.pdf * measure);
                assert!(
                    (luminance(a.radiance) - expected).abs() <= 1e-3 * expected,
                    "answered {} against the draw's {expected}",
                    luminance(a.radiance)
                );
                // The same place from the other receiver, on the panel.
                assert!(b.found(), "the other receiver sees the whole panel");
                let y = here + dir * s.distance;
                let y_there = there + Vec3::from(stream::unpack_unit(b.dir)) * b.distance;
                assert!(
                    (y - y_there).length() <= 4e-4,
                    "{y} from here, {y_there} from there"
                );
                assert!((y.y - centre.y).abs() < 1e-4);
                // Which of the panel's two triangles (its low bit).
                triangles[(s.point & 1) as usize] += 1;
            }
            assert!(
                triangles.iter().all(|&n| n > 500),
                "both triangles drawn: {triangles:?}"
            );
            assert!(pollster::block_on(errors.pop()).is_none());
        }

        #[test]
        fn a_textured_emitter_lights_by_its_texels() {
            let Some((device, queue)) = device() else {
                return;
            };
            let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut scene = scene_db(&device, &queue);
            // Bright where u < 1/2, dark past it.
            let texture = register_texture(&scene.world, &device, &queue, 64, |x, _| {
                if x < 32 {
                    [255; 4]
                } else {
                    [16, 16, 16, 255]
                }
            });
            let (centre, normal, u_axis, side) = (Vec3::new(0.0, 2.0, 0.0), -Vec3::Y, Vec3::X, 1.0);
            spawn_square(
                &mut scene.world,
                centre,
                normal,
                u_axis,
                side,
                glowing(20.0, Some(texture)),
            );
            let points = [
                (Vec3::new(-0.6, 0.8, 0.0), Vec3::Y),
                (Vec3::new(0.6, 0.8, 0.0), Vec3::Y),
            ];
            let n = 8192;
            let frames = Frames::new(&device);
            let mut results = Vec::new();
            for mean in [false, true] {
                let rows = Arc::new(Mutex::new(Rows::default()));
                let mut renderer = renderer(&device, &queue, &scene, &rows, mean);
                let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
                // The bake, the bottom tree, the records, the tree's rebuild.
                frames.run(12, &queue, &mut scene, &mut rays, &mut renderer);
                let reference = quadrature(
                    &device,
                    &queue,
                    &mut scene,
                    &mut rays,
                    &mut renderer,
                    &frames,
                    &rows,
                    centre,
                    normal,
                    u_axis,
                    side,
                    128,
                    &points,
                );
                let samples = sample_at(
                    &device,
                    &queue,
                    &mut scene,
                    &mut rays,
                    &mut renderer,
                    &frames,
                    &rows,
                    &points,
                    n,
                );
                let found = samples.iter().flatten().filter(|s| s.found()).count();
                assert!(found > (n as usize), "{found} samples found");
                for (k, point) in points.iter().enumerate() {
                    let (e, se) = estimate(&samples[k], point.1);
                    eprintln!(
                        "{} point {k}: sampled {e:.5} (se {se:.5}) against the quadrature's {:.5}",
                        if mean {
                            "mean emission"
                        } else {
                            "exact emission"
                        },
                        reference[k]
                    );
                    results.push((mean, e, se, reference[k]));
                }
            }
            for (mean, e, se, reference) in results {
                let miss = (e - reference).abs();
                if mean {
                    assert!(
                        miss > 10.0 * se + 0.02 * reference,
                        "the mean's shortcut should miss: {e} against {reference} (se {se})"
                    );
                } else {
                    assert!(
                        miss <= 5.0 * se + 2e-3 * reference,
                        "the exact emission: {e} against {reference} (se {se})"
                    );
                }
            }
            let error = pollster::block_on(errors.pop());
            assert!(error.is_none(), "{error:?}");
        }

        /// The points a batch's samples are evaluated at take a row a query,
        /// tens of MiB of each: only a scene with an emitting mesh holds them.
        #[test]
        fn only_a_scene_with_an_emitter_holds_its_points() {
            let Some((device, queue)) = device() else {
                return;
            };
            let mut scene = scene_db(&device, &queue);
            spawn_box(
                &mut scene.world,
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::splat(0.5),
                [0.5; 3],
            );
            let rows = Arc::new(Mutex::new(Rows::default()));
            let mut renderer = renderer(&device, &queue, &scene, &rows, false);
            let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
            let frames = Frames::new(&device);
            let held = || {
                device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll");
                let report = device.generate_allocator_report()?;
                let points = |name: &str| name.contains("Mesh emitter point");
                Some(
                    report
                        .allocations
                        .iter()
                        .filter(|a| points(&a.name))
                        .count(),
                )
            };
            if held().is_none() {
                return; // This backend reports no allocations.
            }
            frames.run(4, &queue, &mut scene, &mut rays, &mut renderer);
            assert_eq!(held(), Some(0), "no mesh emits");
            let panel = spawn_square(
                &mut scene.world,
                Vec3::new(0.0, 2.0, 0.0),
                -Vec3::Y,
                Vec3::X,
                1.0,
                glowing(20.0, None),
            );
            frames.run(12, &queue, &mut scene, &mut rays, &mut renderer);
            // One set at most, however many batches the graph resolves (or
            // buffers another stage was done with).
            assert!(held() <= Some(3), "a mesh emits");
            scene.world.despawn(panel);
            // The graph's pool gives back what no pass took for a while.
            let idle = helio_core::graph::IDLE_FRAMES as usize + 20;
            frames.run(idle, &queue, &mut scene, &mut rays, &mut renderer);
            assert_eq!(held(), Some(0), "it is gone, and what was held for it");
        }

        #[test]
        fn an_emitter_keeps_its_light_culled_and_laid_out_again() {
            let Some((device, queue)) = device() else {
                return;
            };
            let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut scene = scene_db(&device, &queue);
            spawn_box(
                &mut scene.world,
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::splat(0.5),
                [0.5; 3],
            );
            // A 2 m panel 2 km away facing the origin (0.06 degrees from it:
            // past the culling radius and under its angle).
            let (centre, normal, u_axis, side) =
                (Vec3::new(0.0, 0.0, 2000.0), -Vec3::Z, Vec3::X, 2.0);
            let strength = 10.0;
            spawn_square(
                &mut scene.world,
                centre,
                normal,
                u_axis,
                side,
                glowing(strength, None),
            );
            let rows = Arc::new(Mutex::new(Rows::default()));
            let mut renderer = renderer(&device, &queue, &scene, &rows, false);
            let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
            let settings = helio_pass_mesh_rays::RayTracingSettings::default();
            rays.set_view(Some(glam::DVec3::ZERO), settings);
            let frames = Frames::new(&device);
            frames.run(12, &queue, &mut scene, &mut rays, &mut renderer);
            assert_eq!(rays.culled_count(), 1, "the panel is culled from the rays");
            // The quadrature of a uniform panel (no rays needed: its
            // emission is its strength).
            let point = (Vec3::new(0.3, 0.2, 1998.5), Vec3::Z);
            let grid = 256;
            let mut reference = 0.0;
            for j in 0..grid {
                for i in 0..grid {
                    let a = ((i as f32 + 0.5) / grid as f32 - 0.5) * side;
                    let b = ((j as f32 + 0.5) / grid as f32 - 0.5) * side;
                    let y = centre + u_axis * a + normal.cross(u_axis) * b;
                    let gap = y - point.0;
                    let l = gap.normalize();
                    reference += f64::from(strength)
                        * f64::from(point.1.dot(l).max(0.0))
                        * f64::from(normal.dot(-l).max(0.0))
                        / f64::from(gap.length_squared())
                        * f64::from(side * side)
                        / f64::from(grid * grid);
                }
            }
            let n = 4096;
            let check = |samples: &[LightSample], what: &str| -> u32 {
                let (e, se) = estimate(samples, point.1);
                eprintln!("{what}: {e:.5} (se {se:.5}) against {reference:.5}");
                assert!(
                    (e - reference).abs() <= 5.0 * se + 2e-3 * reference,
                    "{what}: {e} against {reference} (se {se})"
                );
                let light = samples.iter().find(|s| s.found()).expect("a sample").light;
                assert!(samples
                    .iter()
                    .filter(|s| s.found())
                    .all(|s| s.light == light));
                light
            };
            let culled = sample_at(
                &device,
                &queue,
                &mut scene,
                &mut rays,
                &mut renderer,
                &frames,
                &rows,
                &[point],
                n,
            );
            let light = check(&culled[0], "culled");
            // The rows laid out again: an object before... another one in.
            spawn_box(
                &mut scene.world,
                Vec3::new(3.0, -1.0, 0.0),
                Vec3::splat(0.5),
                [0.5; 3],
            );
            frames.run(4, &queue, &mut scene, &mut rays, &mut renderer);
            let again = sample_at(
                &device,
                &queue,
                &mut scene,
                &mut rays,
                &mut renderer,
                &frames,
                &rows,
                &[point],
                n,
            );
            assert_eq!(check(&again[0], "laid out again"), light, "the same light");
            // Traced again (no eye: no culling), and its densities.
            rays.set_view(None, settings);
            frames.run(4, &queue, &mut scene, &mut rays, &mut renderer);
            assert_eq!(rays.culled_count(), 0);
            let traced = sample_at(
                &device,
                &queue,
                &mut scene,
                &mut rays,
                &mut renderer,
                &frames,
                &rows,
                &[point],
                n,
            );
            assert_eq!(check(&traced[0], "traced"), light, "the same light");
            {
                let mut rows = rows.lock().unwrap();
                rows.queries.clear();
                rows.rays = traced[0]
                    .iter()
                    .map(|s| {
                        SceneRay::new(
                            point.0.to_array(),
                            10.0,
                            stream::unpack_unit(s.dir),
                            SceneRay::cone(0.0, 0.0, MASK_ALL),
                        )
                    })
                    .collect();
                rows.asked = (0..n)
                    .map(|i| LightPdfQuery {
                        position: point.0.to_array(),
                        width: 0.0,
                        normal: stream::pack_unit(point.1.to_array()),
                        space: 0,
                        row: i,
                        _pad: 0,
                    })
                    .collect();
            }
            frames.run(1, &queue, &mut scene, &mut rays, &mut renderer);
            let probe = renderer.offered(EMITTER_PROBE).unwrap();
            let hits: Vec<SceneHit> = read_from(&device, &queue, &probe.rays.hits);
            let densities: Vec<f32> = read_from(&device, &queue, &probe.pdfs.densities);
            // A ray along a sample's packed direction (`pack_unit`, within
            // `PACKED` radians) from a point whose f32 coordinates near 2 km
            // are `ULP` apart may meet the triangle beside the drawn one
            // where the point lies on their shared diagonal: there its
            // density is that triangle's (by solid angle, not the drawn
            // one's), so such hits are not compared.
            const PACKED: f32 = 5e-5;
            let ulp = 2000.0f32.next_up() - 2000.0;
            let corners = [-1.0f32, 1.0].map(|a| {
                [-1.0f32, 1.0].map(|b| {
                    centre + u_axis * (a * side * 0.5) + normal.cross(u_axis) * (b * side * 0.5)
                })
            });
            let diagonals = [
                (corners[0][0], corners[1][1]),
                (corners[0][1], corners[1][0]),
            ];
            let mut compared = 0;
            let mut on_diagonal = 0;
            for (i, s) in traced[0].iter().enumerate() {
                if !s.found() || hits[i].t <= 0.0 {
                    continue;
                }
                let dir = Vec3::from_array(stream::unpack_unit(s.dir));
                let at = point.0 + dir * hits[i].t;
                let cos = normal.dot(-dir).abs().max(1e-6);
                let reach = hits[i].t * 2.0 * PACKED / cos + 4.0 * ulp;
                let near = diagonals.iter().any(|(a, b)| {
                    let line = (*b - *a).normalize();
                    let off = at - *a;
                    (off - line * off.dot(line)).length() < reach
                });
                if near {
                    on_diagonal += 1;
                    continue;
                }
                assert!(
                    (densities[i] - s.pdf).abs() <= 2e-3 * s.pdf,
                    "sample {i}: density {} against the sample's {}",
                    densities[i],
                    s.pdf
                );
                compared += 1;
            }
            eprintln!("densities: {compared} compared, {on_diagonal} on the shared diagonal");
            assert!(compared > n / 2, "{compared} compared");
            let error = pollster::block_on(errors.pop());
            assert!(error.is_none(), "{error:?}");
        }
    }
}

/// A scene pool grows while a level loads, and each growth finds the stream
/// idle: neither the trace nor the surfaces draw again, and still only the
/// pool's own buffer is left.
#[test]
fn an_idle_stream_keeps_no_pool_that_grew() {
    let Some(gpu) = gpu() else {
        return;
    };
    const LABEL: &str = "an_idle_stream_keeps_no_pool_that_grew";
    pulsar_scenedb::gpu::on_buffer_replaced(helio_core::gpu_cache::release_replaced_buffer);
    let pool = pulsar_scenedb::gpu::VarLenGpuPool::<u32>::new(gpu.device.clone(), LABEL, 1 << 12);
    let pool_buffer = || {
        let mut buffer = None;
        pool.with_buffer(&mut |b| buffer = Some(b.clone()));
        buffer.unwrap()
    };
    let mut scene = scene(gpu, &[Quad::default()]);
    let stand_in = scene.vertices.clone();
    let stream = Stream::new("mesh_rays_test_idle", RayClass::Nearest, 1);
    let buffers = StreamBuffers::new(&gpu.device, &stream);
    let down = ray(Vec3::new(0.3, 0.2, 2.0), Vec3::NEG_Z, 10.0, 0.0, MASK_ALL);
    gpu.queue
        .write_buffer(&buffers.rays, 0, bytemuck::bytes_of(&down));
    buffers.set_count(&gpu.queue, 1);
    let mut tracer =
        MeshRayTracer::new(&gpu.device, &gpu.queue, RayClass::Nearest, MESHES).unwrap();
    let mut surfaces =
        MeshHitSurfaces::new(&gpu.device, hit_programs(gpu), SurfaceDetail::Full, MESHES);
    let live = || {
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        gpu.device.generate_allocator_report().map(|report| {
            let named = |a: &&wgpu::wgt::AllocationReport| a.name.contains(LABEL);
            report.allocations.iter().filter(named).count()
        })
    };
    let epoch = pool.epoch();
    for step in 0..5u32 {
        scene.vertices = pool_buffer();
        let bindings = StreamBindings {
            header: &buffers.header,
            rays: &buffers.rays,
            hits: &buffers.hits,
            surfaces: buffers.surfaces.as_ref(),
            origins: buffers.origins.as_ref(),
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            buffers.clear(&mut cmds);
            tracer.record(&gpu.device, &mut cmds, bindings, Some(scene.rays()), None);
            surfaces.record(&gpu.device, &mut cmds, bindings, Some(scene.hits()), None);
        }
        gpu.queue.submit([encoder.finish()]);
        scene.vertices = stand_in.clone();
        // More than the pool has left: it grows.
        let words = vec![0u32; 1 << (12 + step)];
        for _ in 0..2 {
            pool.write_var_row(&gpu.queue, Default::default(), &words)
                .unwrap();
        }
        assert!(live().is_none_or(|live| live == 1), "after growth {step}");
    }
    assert!(pool.epoch() >= epoch + 5, "it grew each time");
}
