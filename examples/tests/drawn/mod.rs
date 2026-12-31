//! A small scene drawn by the deferred preset and read back: the surface a
//! G-buffer texel holds, and the light that leaves it before the camera's
//! exposure and tone curve.
#![allow(dead_code)] // each test reads its own part

use std::sync::{Arc, RwLock};

use glam::{Mat4, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_core::graph::ports::{Contract, Io, PortDecl, Ports, Texture};
use helio_frame_api::{color, gbuffer, FrameNode};
use helio_mats::MaterialRow;
use meshes_examples::v3_demo_common::*;
use pulsar_scenedb::gpu::TextureStore;
use pulsar_scenedb::{Entity, SceneDb};
use wgpu::util::DeviceExt;

pub const SIZE: u32 = 64;
/// Texture slots a test may fill (slot 0 is the store's fallback).
const TEXTURES: u32 = 9;

/// What a drawn texel's surface is, decoded by the G-buffer's own reader.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub albedo: Vec3,
    pub normal: Vec3,
    pub ao: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub f0: Vec3,
    pub emissive: Vec3,
    /// The light that leaves it, scene-linear.
    pub light: Vec3,
}

/// The columns a test reads after the frame.
const READ: [Contract<Texture>; 7] = [
    gbuffer::ALBEDO,
    gbuffer::NORMAL,
    gbuffer::ORM,
    gbuffer::EMISSIVE,
    gbuffer::LOBES,
    gbuffer::SPECULAR,
    color::SCENE_COLOR,
];

/// Keeps the columns of [`READ`] past the frame: a texture no later pass
/// reads is another column's by its end.
struct Kept(Vec<PortDecl>);

impl Ports for Kept {
    fn declare(io: &mut Io) -> Self {
        for column in READ {
            io.previous(column.name, column);
        }
        Self(Vec::new())
    }
}

impl helio_core::RenderPass for Kept {
    fn name(&self) -> &'static str {
        "Kept"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.0
    }

    fn execute(&mut self, _: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

struct Keeps;

impl helio_feature_api::Feature for Keeps {
    fn id(&self) -> &'static str {
        "test.keeps"
    }

    fn register(&self, registrar: &mut helio_feature_api::FeatureRegistrar<'_>) {
        registrar.node(
            helio_feature_api::pass_node(
                "kept",
                "Kept",
                "Test",
                "Keeps what a test reads.",
                |build| {
                    build
                        .graph
                        .add_pass(Box::new(Kept(Kept::declared(Vec::new()).0)));
                    Ok(())
                },
            )
            .drawer(helio_frame_api::Phase::Overlay, 1000)
            .with_ports::<Kept>(),
        );
    }
}

const DECODE: &str = r#"//!use frame_hash
//!use frame_ray_stream
//!use frame_surface
@group(0) @binding(0) var albedo: texture_2d<f32>;
@group(0) @binding(1) var normal: texture_2d<u32>;
@group(0) @binding(2) var orm: texture_2d<f32>;
@group(0) @binding(3) var emissive: texture_2d<u32>;
@group(0) @binding(4) var lobes: texture_2d<u32>;
@group(0) @binding(5) var specular: texture_2d<u32>;
@group(0) @binding(6) var light: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(albedo);
    if any(id.xy >= size) { return; }
    let at = vec2<i32>(id.xy);
    let s = gbuffer_surface_at(GBufferSurfaceTexels(textureLoad(albedo, at, 0),
        textureLoad(normal, at, 0).x, textureLoad(orm, at, 0), textureLoad(emissive, at, 0).x,
        textureLoad(lobes, at, 0).xy, textureLoad(specular, at, 0).x));
    let row = (id.y * size.x + id.x) * 5u;
    out[row] = vec4<f32>(s.albedo.rgb, s.ao);
    out[row + 1u] = vec4<f32>(s.normal, s.roughness);
    out[row + 2u] = vec4<f32>(s.specular_f0, s.metallic);
    out[row + 3u] = vec4<f32>(s.emissive, s.alpha);
    out[row + 4u] = textureLoad(light, at, 0);
}
"#;

pub struct Drawn {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub scene: SceneDb,
    pub renderer: Renderer,
    pub camera: Camera,
    textures: Arc<RwLock<TextureStore>>,
    target: wgpu::Texture,
}

impl Drawn {
    /// An empty scene seen by `camera`, without ambient light; `None` (and it
    /// says so) without an adapter.
    pub fn new(camera: Camera) -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping: no GPU adapter available");
            return None;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: helio::required_wgpu_features(
                adapter.features() - wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            ),
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(adapter.features()),
            ..Default::default()
        }))
        .expect("device");
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let scene = new_scene_db_with_gpu_mirror(&device, &queue);
        let textures = Arc::new(RwLock::new(TextureStore::new(TEXTURES)));
        let handle = scene_db_handle(&scene)
            .with_texture_store(textures.clone())
            .expect("the scene has no texture store yet");
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut renderer = RendererBuilder::new(
            RendererConfig::new(SIZE, SIZE, format).with_render_scale(1.0),
            handle,
        )
        .with_external_device()
        .with_pass_build_context(Box::new(|ctx| {
            let keeps = helio_feature_api::FeatureSet::new().with(Keeps);
            helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &keeps).build(ctx)
        }))
        .build(device.clone(), queue.clone(), SIZE, SIZE, format);
        renderer.set_clear_color([0.0, 0.0, 0.0, 1.0]);
        renderer.set_feature_live(helio::AmbientLight {
            color: [0.0; 3],
            intensity: 0.0,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("drawn"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Some(Self {
            device,
            queue,
            scene,
            renderer,
            camera,
            textures,
            target,
        })
    }

    /// Adds a square image of linear `rgba` texels: the slot a material names.
    pub fn texture(&self, side: u32, rgba: &[u8]) -> u32 {
        self.texture_of(side, &[rgba])
    }

    /// [`Self::texture`] of a mip level each, the first `side` texels a side.
    pub fn texture_of(&self, side: u32, levels: &[&[u8]]) -> u32 {
        self.textures
            .write()
            .unwrap()
            .register_mips(
                &self.device,
                &self.queue,
                &wgpu::TextureDescriptor {
                    label: Some("chart"),
                    size: wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: levels.len() as u32,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                levels,
            )
            .expect("a texture slot")
    }

    /// A mesh at the origin wearing `row`: its material.
    pub fn object(
        &mut self,
        mesh: helio_mesh_api::MeshUpload,
        radius: f32,
        row: MaterialRow,
    ) -> Entity {
        let world = &mut self.scene.world;
        let material = spawn_material(world, row.into());
        let mesh = spawn_mesh(world, mesh);
        spawn_object(world, mesh, material, Mat4::IDENTITY, radius).expect("the object");
        material
    }

    pub fn wear(&mut self, material: Entity, row: MaterialRow) {
        self.scene.world.insert(
            material,
            helio_mats::host_rows::MaterialComponent::from(row),
        );
    }

    /// Draws until every pipeline is there and `frames` more frames are done.
    pub fn settle(&mut self, frames: usize) {
        let view = self.target.create_view(&Default::default());
        let device = self.device.clone();
        settle(&device, frames, || {
            flush_scene_db(&self.scene, &self.queue);
            self.renderer.render(&self.camera, &view).unwrap();
        });
    }

    fn column(&self, contract: Contract<Texture>) -> &wgpu::TextureView {
        self.renderer
            .view_of(contract)
            .unwrap_or_else(|| panic!("the graph has no {}", contract.name))
    }

    /// The last frame's surfaces, row by row.
    pub fn surfaces(&self) -> Vec<Surface> {
        use helio_frame_api::rays::stream::SNIPPET as STREAM;
        use helio_frame_api::sampling::HASH_SNIPPET;
        let source = helio_core::shader::resolve_with(
            DECODE,
            &[HASH_SNIPPET, STREAM, gbuffer::SURFACE_SNIPPET],
        );
        #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("decode the G-buffer"),
                source: wgpu::ShaderSource::Wgsl(source),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("decode the G-buffer"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let texels = (SIZE * SIZE) as usize;
        let out = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("surfaces"),
                contents: &vec![0u8; texels * 80],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let mut entries: Vec<wgpu::BindGroupEntry> = READ
            .into_iter()
            .zip(0..)
            .map(|(column, binding)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(self.column(column)),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: READ.len() as u32,
            resource: out.as_entire_binding(),
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(SIZE.div_ceil(8), SIZE.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        let bytes = self.read(&out);
        let texels: &[[[f32; 4]; 5]] = bytemuck::cast_slice(&bytes);
        texels
            .iter()
            .map(|[a, n, f, e, l]| Surface {
                albedo: Vec3::new(a[0], a[1], a[2]),
                normal: Vec3::new(n[0], n[1], n[2]),
                ao: a[3],
                roughness: n[3],
                metallic: f[3],
                f0: Vec3::new(f[0], f[1], f[2]),
                emissive: Vec3::new(e[0], e[1], e[2]),
                light: Vec3::new(l[0], l[1], l[2]),
            })
            .collect()
    }

    /// The last frame's scene-linear colour, row by row.
    pub fn light(&self) -> Vec<Vec3> {
        self.surfaces().iter().map(|s| s.light).collect()
    }

    /// The last frame's picture, as shown.
    pub fn picture(&self) -> Vec<[u8; 4]> {
        bytemuck::cast_slice(&self.texels(&self.target, 4)).to_vec()
    }

    fn texels(&self, texture: &wgpu::Texture, size: u32) -> Vec<u8> {
        assert_eq!((texture.width(), texture.height()), (SIZE, SIZE));
        let row = SIZE * size;
        assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * SIZE),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        self.read(&staging)
    }

    /// The bytes of `buffer`.
    pub fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
        bytes
    }
}
