//! Forward shades ordinary meshes as the Deferred pipeline does: the same scene
//! through both presets gives the same picture, within what the G-buffer's
//! packing rounds. The scene holds what the two paths light by different code:
//! the sun with its shadow, the sky's ambient and its reflection, two lamps with
//! shadows, a two-sided sheet lit from behind and an emitter. What forward does
//! not have (screen-space occlusion, contact shadows and reflections) is off in both.
//!
//! `FORWARD_PICTURES=<dir>` keeps both pictures there, as PPM.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use helio::{required_wgpu_limits, Camera, RendererBuilder, RendererConfig};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{pass_node, Feature, FeatureRegistrar, FeatureSet};
use helio_frame_api::lighting::{inputs_order, InputsOrder};
use helio_frame_api::{gbuffer, FrameNode, Phase, Slot};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mats::{BINDLESS_MATERIAL_FEATURES, FLAG_DOUBLE_SIDED};
use helio_mesh_host::{presets, MeshComponent, StaticObjectComponent};
use helio_pass_sky::host_rows::AtmosphereComponent;
use helio_presets::{AoQuality, AoSettings, Preset};

const SIZE: [u32; 2] = [320, 180];
/// Frames before the picture is read, once no pipeline compiles any more: the
/// shadow maps have their final size and the sky's tables are filled.
const FRAMES: u32 = 40;

/// A box of half extent 1, and a sheet of it in the plane `y = 0`.
fn boxes() -> [(Vec<helio_mesh_api::PackedVertex>, Vec<u32>); 2] {
    let mut solid = (Vec::new(), Vec::new());
    let mut sheet = (Vec::new(), Vec::new());
    let face = |out: &mut (Vec<_>, Vec<u32>), n: Vec3, u: Vec3, v: Vec3, offset: f32| {
        let base = out.0.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            out.0.push(helio_mesh_api::PackedVertex::from_components(
                (n * offset + u * a + v * b).to_array(),
                n.to_array(),
                [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                u.to_array(),
                1.0,
            ));
        }
        out.1
            .extend([0, 1, 2, 0, 2, 3].map(|corner: u32| base + corner));
    };
    for (n, u) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
        face(&mut solid, n, u, n.cross(u), 1.0);
        face(&mut solid, -n, n.cross(u), u, 1.0);
    }
    face(&mut sheet, Vec3::Y, Vec3::Z, Vec3::X, 0.0);
    [solid, sheet]
}

fn populate(world: &mut pulsar_scenedb::World) {
    let meshes = boxes().map(|(vertices, indices)| {
        let mesh = world.spawn();
        world.insert(mesh, MeshComponent { vertices, indices });
        mesh
    });
    let store = world.gpu_mirror().cloned().unwrap();
    let mut object = |kind: usize, place: Mat4, radius: f32, material: helio_mats::MaterialRow| {
        let mesh = meshes[kind];
        let vertices = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
        let indices = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
        let class = material.material_class;
        let material_entity = world.spawn();
        world.insert(material_entity, MaterialComponent::from(material));
        let centre = place.w_axis;
        let row = helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material_entity.index(),
            material_entity.generation().wrapping_add(1),
            place,
            [centre.x, centre.y, centre.z, radius],
            indices.count,
            indices.offset,
            vertices.offset as i32,
            class,
            0,
            helio_mesh_api::INSTANCE_FLAG_CASTS_SHADOW,
        );
        let entity = world.spawn();
        world.insert(entity, StaticObjectComponent::from(row));
    };
    let at = |half: [f32; 3], turn: f32, centre: [f32; 3]| {
        Mat4::from_scale_rotation_translation(
            half.into(),
            Quat::from_rotation_y(turn),
            centre.into(),
        )
    };
    let paint = |color: [f32; 3], roughness: f32, metallic: f32| {
        let [r, g, b] = color;
        helio_mats::MaterialRow::new([r, g, b, 1.0], roughness, metallic, [0.0; 3], 0.0)
    };
    // The ground, a rough box, a smooth one, a metal one, an emitter.
    object(
        0,
        at([20.0, 0.5, 20.0], 0.0, [0.0, -0.5, 0.0]),
        29.0,
        paint([0.5, 0.5, 0.5], 0.8, 0.0),
    );
    object(
        0,
        at([0.8, 1.2, 0.8], 0.4, [-3.0, 1.2, 0.0]),
        1.8,
        paint([0.8, 0.2, 0.1], 0.9, 0.0),
    );
    object(
        0,
        at([0.8, 0.8, 0.8], 0.9, [-0.8, 0.8, 0.5]),
        1.4,
        paint([0.1, 0.3, 0.8], 0.25, 0.0),
    );
    object(
        0,
        at([0.7, 1.0, 0.7], 0.2, [1.3, 1.0, 0.0]),
        1.5,
        paint([0.9, 0.7, 0.3], 0.35, 1.0),
    );
    let glow = helio_mats::MaterialRow::new([0.1, 0.1, 0.1, 1.0], 0.8, 0.0, [0.2, 1.0, 0.4], 2.0);
    object(0, at([0.3, 0.3, 0.3], 0.0, [0.2, 0.3, 2.0]), 0.6, glow);
    // A two-sided sheet, its back to the camera and to the sun's far side.
    let mut two_sided = paint([0.3, 0.7, 0.2], 0.8, 0.0);
    two_sided.flags |= FLAG_DOUBLE_SIDED;
    let leaning = Mat4::from_translation(Vec3::new(3.6, 1.2, 0.0))
        * Mat4::from_rotation_x(-1.2)
        * Mat4::from_scale(Vec3::new(1.0, 1.0, 1.2));
    object(1, leaning, 1.7, two_sided);

    let sun = Vec3::new(0.5, -0.8, -0.35).normalize();
    let mut light = |row: helio_light_api::GpuLight| {
        let entity = world.spawn();
        world.insert(
            entity,
            LightComponent::from(helio_light_api::LightRow::from(row)),
        );
    };
    light(helio_light_api::GpuLight {
        direction_outer: [sun.x, sun.y, sun.z, 0.0],
        color_intensity: [1.0, 0.95, 0.9, 3.0],
        shadow_index: 0,
        light_type: helio_light_api::LightType::Directional as u32,
        ..Default::default()
    });
    for (position, color) in [
        ([-1.9, 2.5, 2.2], [1.0, 0.3, 0.2]),
        ([2.6, 1.8, 2.0], [0.2, 0.4, 1.0]),
    ] {
        let [x, y, z] = position;
        let [r, g, b] = color;
        light(helio_light_api::GpuLight {
            position_range: [x, y, z, 8.0],
            color_intensity: [r, g, b, 12.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Point as u32,
            ..Default::default()
        });
    }
    let sky = world.spawn();
    world.insert(
        sky,
        AtmosphereComponent::from(helio_pass_sky::AtmosphereRow::earth()),
    );
}

fn scene(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> pulsar_scenedb::SceneDb {
    let mut scene = pulsar_scenedb::SceneDb::new();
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
    LightComponent::register_gpu_columns_growable(&store, helio_light_api::MAX_LIGHTS, device);
    AtmosphereComponent::register_gpu_columns_growable(&store, 4, device);
    scene
        .world
        .attach_gpu_mirror(pulsar_scenedb::gpu::GpuMirrorHandle::new(
            Arc::new(store),
            queue.clone(),
        ));
    populate(&mut scene.world);
    scene.world.flush_gpu_mirror(queue);
    scene
}

/// The last of [`FRAMES`] frames of `preset` on a device with `features`: RGBA
/// bytes, row by row, and the passes of the frame.
async fn picture(
    adapter: &wgpu::Adapter,
    features: wgpu::Features,
    preset: Preset,
    extra: FeatureSet,
) -> (Vec<u8>, Vec<&'static str>) {
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        })
        .await
        .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let scene = scene(&device, &queue);
    let [width, height] = SIZE;
    let config = RendererConfig::new(width, height, wgpu::TextureFormat::Rgba8Unorm)
        .with_ssr(false)
        .with_planar_reflections(false)
        .with_feature(AoSettings {
            quality: AoQuality::Off,
            ..AoSettings::default()
        })
        .with_feature(helio_light_api::ShadowSettings {
            contact_distance: 0.0,
            // Deferred reads the same maps with an edge one texel wide.
            forward_sun_edge_texels: 0.5,
            ..Default::default()
        });
    let extra = extra.with(helio_pass_sky::SkyFeature);
    let mut renderer = RendererBuilder::new(
        config.clone(),
        scene.world.gpu_mirror().cloned().expect("mirror"),
    )
    .with_pass_build_context(Box::new(move |ctx| {
        presets::with(preset, &extra).build(ctx)
    }))
    .with_external_device()
    .build(
        Arc::clone(&device),
        Arc::clone(&queue),
        width,
        height,
        config.surface_format,
    );
    renderer.set_jitter_enabled(false);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 3.0, 8.0),
        Vec3::new(0.2, 0.9, 0.0),
        Vec3::Y,
        0.9,
        width as f32 / height as f32,
        0.1,
        200.0,
    );
    let mut settled = 0;
    while settled < FRAMES {
        renderer.render(&camera, &view).expect("frame");
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // The material variants compile off the frame.
        settled = if helio_core::compile::in_flight() == 0 {
            settled + 1
        } else {
            0
        };
    }
    if let Some(error) = errors.pop().await {
        panic!("{preset:?}: {error}");
    }

    let row = width * 4;
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().expect("range");
    let rows = mapped.chunks(stride as usize);
    let bytes: Vec<u8> = rows
        .flat_map(|line| &line[..row as usize])
        .copied()
        .collect();
    // A pipeline that did not build draws black, like any other.
    let lit = bytes.chunks(4).filter(|p| p[..3].iter().any(|&c| c > 16));
    assert!(lit.count() * 8 > bytes.len(), "{preset:?} drew nothing");
    (bytes, renderer.graph_members())
}

fn keep(name: &str, picture: &[u8]) {
    let Some(folder) = std::env::var_os("FORWARD_PICTURES") else {
        return;
    };
    let mut ppm = format!("P6 {} {} 255\n", SIZE[0], SIZE[1]).into_bytes();
    ppm.extend(picture.chunks(4).flat_map(|pixel| &pixel[..3]));
    std::fs::write(std::path::Path::new(&folder).join(name), ppm).expect("picture");
}

fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    let off = a.iter().zip(b).map(|(a, b)| f64::from(a.abs_diff(*b)));
    off.sum::<f64>() / a.len() as f64
}

/// The two pictures differ by rounding.
fn assert_alike(a: &[u8], b: &[u8]) {
    let off: Vec<u8> = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = mean_difference(a, b);
    let far = off.chunks(4).filter(|p| p.iter().any(|d| *d > 8)).count();
    let share = far as f64 / (off.len() / 4) as f64;
    eprintln!("mean difference {mean:.3} of 255, {share:.4} of the pixels off by over 8");
    assert!(
        mean < 0.25 && share < 0.002,
        "mean {mean:.3}, share {share:.4}"
    );
}

#[derive(Clone, Copy)]
struct ProbePorts {
    frame: Port<Buffer>,
    records: Port<Buffer>,
}

impl Ports for ProbePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.publish("gi_frame", helio_gi_api::GI_FRAME),
            records: io.publish("gi_probes", helio_gi_api::GI_PROBES),
        }
    }
}

/// GI's probes without its rays: every probe holds the same light, more of it
/// from one side, on a clipmap round the eye.
struct Probes {
    decls: Vec<PortDecl>,
    io: ProbePorts,
    frame: wgpu::Buffer,
    records: wgpu::Buffer,
}

impl Probes {
    fn new(device: &wgpu::Device) -> Self {
        let mut io = Io::default();
        let ports = ProbePorts::declare(&mut io);
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test probes"),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let bytes = u64::from(helio_gi_api::PROBES * helio_gi_api::PROBE_WORDS) * 4;
        Self {
            decls: io.into_ports(),
            io: ports,
            frame: buffer(helio_gi_api::FRAME_BYTES, wgpu::BufferUsages::UNIFORM),
            records: buffer(bytes, wgpu::BufferUsages::STORAGE),
        }
    }

    /// A probe's record (`gi_common.wgsl`): its harmonics, red and green in one
    /// word and blue with the next one's red, its state, and its glow.
    fn record() -> Vec<u32> {
        let half2 = |a: f32, b: f32| {
            u32::from(half::f16::from_f32(a).to_bits())
                | u32::from(half::f16::from_f32(b).to_bits()) << 16
        };
        // Harmonics by basis function: constant, y, z, x.
        let harmonics = |h: [[f32; 3]; 4]| {
            let [c, y, z, x] = h;
            [
                half2(c[0], c[1]),
                half2(c[2], y[0]),
                half2(y[1], y[2]),
                half2(z[0], z[1]),
                half2(z[2], x[0]),
                half2(x[1], x[2]),
            ]
        };
        let mut record = vec![0; helio_gi_api::PROBE_WORDS as usize];
        let ambient = [
            [0.9, 0.5, 0.3],
            [-0.2, -0.1, 0.1],
            [0.1, 0.2, 0.0],
            [0.3, 0.0, -0.1],
        ];
        record[..6].copy_from_slice(&harmonics(ambient));
        // Active, and updated often.
        record[6] = 1 | 255 << 8;
        let glow = [[0.1, 0.3, 0.1], [0.0; 3], [0.0; 3], [0.0, 0.1, 0.0]];
        let at = helio_gi_api::GLOW_WORD as usize;
        record[at..at + 6].copy_from_slice(&harmonics(glow));
        record
    }
}

impl RenderPass for Probes {
    fn name(&self) -> &'static str {
        "TestProbes"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let eye = helio_gi_api::eye(ctx);
        let clipmap = helio_gi_api::Clipmap::around(eye, helio_gi_api::DEFAULT_FINEST_SPACING);
        let frame = helio_gi_api::GpuFrame {
            levels: clipmap.levels(eye),
            sky: [0.0; 4],
            ground: [0.0; 4],
            rotation: [0.0, 0.0, 0.0, 1.0],
            turns: 0,
            reset: 0,
            pixels_sampled: 0,
            pace: 1.0,
        };
        ctx.queue
            .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        if ctx.frame_num < 2 {
            let records = Self::record().repeat(helio_gi_api::PROBES as usize);
            ctx.queue
                .write_buffer(&self.records, 0, bytemuck::cast_slice(&records));
        }
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        ports.publish_buffer(self.io.frame, &self.frame);
        ports.publish_buffer(self.io.records, &self.records);
    }
}

/// [`Probes`] where GI updates its own, and GI's own resolve of them for the
/// deferred lighting.
struct ProbesFeature;

impl Feature for ProbesFeature {
    fn id(&self) -> &'static str {
        "test.probes"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            pass_node("test_probes", "Test: Probes", "Test", "", |build| {
                let pass = Probes::new(build.env.device);
                build.graph.add_pass(Box::new(pass));
                Ok(())
            })
            .with_ports::<ProbePorts>()
            .in_slot(Slot::Geometry, 0),
        );
        registrar.node(
            pass_node("test_resolve", "Test: Resolve", "Test", "", |build| {
                if inputs_order(build.env) == InputsOrder::BeforeLighting {
                    let pass = helio_pass_gi::GiResolvePass::new(build.env.device);
                    build.graph.add_pass(Box::new(pass));
                }
                Ok(())
            })
            .with_ports::<helio_pass_gi::GiResolvePorts>()
            .in_slot(Slot::LightingInputs, 0),
        );
    }
}

/// The G-buffer's targets and its depth, drawn over.
struct GBufferPorts {
    targets: gbuffer::GBufferTargets,
    depth: Option<Port<Texture>>,
}

impl GBufferPorts {
    fn new(io: &mut Io, with_depth: bool) -> Self {
        Self {
            targets: gbuffer::GBufferTargets::declare(io),
            depth: with_depth.then(|| io.draw("depth", gbuffer::DEPTH)),
        }
    }
}

struct SlabPorts;
struct TouchPorts;

impl Ports for SlabPorts {
    fn declare(io: &mut Io) -> Self {
        GBufferPorts::new(io, true);
        Self
    }
}

impl Ports for TouchPorts {
    fn declare(io: &mut Io) -> Self {
        GBufferPorts::new(io, false);
        Self
    }
}

/// A kind that only knows the G-buffer: a slab standing among the meshes, or,
/// without a pipeline, a pass that could change what others drew there and
/// leaves it as it is.
struct GBufferKind {
    decls: Vec<PortDecl>,
    io: GBufferPorts,
    slab: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    /// Whether it has something to draw.
    drawing: Arc<AtomicBool>,
}

const SLAB: &str = "//!use helio_prelude
//!use frame_surface
//!use gbuffer_output
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let u = select(-1.0, 1.0, i == 1u || i == 2u || i == 4u);
    let v = select(0.0, 2.2, i == 2u || i == 4u || i == 5u);
    return cameras[0].view_proj * vec4<f32>(u - 0.6, v, 1.4, 1.0);
}

@fragment
fn fs_main() -> GBufferOutput {
    let surface = surface_data(vec3<f32>(0.7, 0.3, 0.2), vec3<f32>(0.0, 0.0, 1.0), 0.35, 0.0, vec3<f32>(0.0));
    return gbuffer_output(surface, GBUFFER_TAG_PLAIN, vec4<f32>(0.0));
}
";

impl GBufferKind {
    fn new(device: &wgpu::Device, slab: bool, drawing: Arc<AtomicBool>) -> Self {
        let mut io = Io::default();
        let ports = GBufferPorts::new(&mut io, slab);
        let pipeline = || {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let snippets = [gbuffer::SURFACE_SNIPPET, gbuffer::OUTPUT_SNIPPET];
            let module = helio_core::shader::module_with(device, "slab", SLAB, &snippets);
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    }),
                ),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    targets: &gbuffer::color_targets(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            (pipeline, layout)
        };
        Self {
            slab: slab.then(pipeline),
            decls: io.into_ports(),
            io: ports,
            drawing,
        }
    }
}

impl RenderPass for GBufferKind {
    fn name(&self) -> &'static str {
        if self.slab.is_some() {
            "Slab"
        } else {
            "Touch"
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.drawing.load(Ordering::Relaxed)
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &helio_core::graph::DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color = self.io.targets.ports().into_iter();
        let color = color.zip(gbuffer::TARGET_CLEARS).map(|(port, clear)| {
            Some(wgpu::RenderPassColorAttachment {
                view: ctx.ports.view(port),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: ctx.load_op(port, clear),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        Some(wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: storage
                .retain_boxed_slice(color.collect::<Vec<_>>().into_boxed_slice()),
            depth_stencil_attachment: self.io.depth.map(|depth| {
                wgpu::RenderPassDepthStencilAttachment {
                    view: ctx.ports.view(depth),
                    depth_ops: Some(wgpu::Operations {
                        load: ctx.load_op(depth, helio_core::depth::CLEAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some((pipeline, layout)) = &self.slab else {
            return Ok(());
        };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ctx.camera.as_entire_binding(),
            }],
        });
        let mut pass = ctx.render_cmds().expect("a render pass");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..6, 0..1);
        Ok(())
    }
}

/// [`GBufferKind`] in the G-buffer phase, as a plugin that was never told of the
/// forward pipeline places one.
struct GBufferKindFeature {
    slab: bool,
    drawing: Arc<AtomicBool>,
}

impl Feature for GBufferKindFeature {
    fn id(&self) -> &'static str {
        "test.gbuffer_kind"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let (slab, drawing) = (self.slab, Arc::clone(&self.drawing));
        let node = pass_node("test_kind", "Test: Kind", "Test", "", move |build| {
            let pass = GBufferKind::new(build.env.device, slab, Arc::clone(&drawing));
            build.graph.add_pass(Box::new(pass));
            Ok(())
        });
        let node = if slab {
            node.with_ports::<SlabPorts>()
        } else {
            node.with_ports::<TouchPorts>()
        };
        registrar.node(node.drawer(Phase::GBuffer, 50));
    }
}

/// The adapter and the least features the tests draw with.
async fn adapter(test: &str) -> Option<(wgpu::Adapter, wgpu::Features)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: {test}");
        return None;
    };
    let needed = wgpu::Features::INDIRECT_FIRST_INSTANCE | BINDLESS_MATERIAL_FEATURES;
    if !adapter.features().contains(needed) {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_BINDLESS_TIER: {test}");
        return None;
    }
    Some((adapter, needed))
}

#[test]
fn forward_takes_the_light_of_the_probes_as_deferred_does() {
    pollster::block_on(async {
        let Some((adapter, needed)) = adapter("the probes' light").await else {
            return;
        };
        let probes = || FeatureSet::new().with(ProbesFeature);
        let (deferred, _) = picture(&adapter, needed, Preset::DeferredFxaa, probes()).await;
        let (forward, _) = picture(&adapter, needed, Preset::Forward, probes()).await;
        keep("deferred_probes.ppm", &deferred);
        keep("forward_probes.ppm", &forward);
        assert_alike(&deferred, &forward);
        // The probes' light is in the picture: without them it is another one.
        let (dark, _) = picture(&adapter, needed, Preset::Forward, FeatureSet::new()).await;
        let changed = mean_difference(&forward, &dark);
        assert!(changed > 2.0, "the probes change {changed:.3} of 255");
    });
}

/// The passes of a forward frame that go through the G-buffer.
fn gbuffer_part(passes: &[&'static str]) -> Vec<&'static str> {
    let part = ["GBufferClear", "GBuffer", "Slab", "Touch", "ForwardResolve"];
    let mut held = passes.to_vec();
    held.retain(|pass| part.contains(pass) || *pass == "ForwardLit");
    held
}

#[test]
fn a_kind_without_a_forward_version_is_in_forwards_picture() {
    pollster::block_on(async {
        let Some((adapter, needed)) = adapter("a kind without a forward version").await else {
            return;
        };
        let kind = |slab, drawing| {
            FeatureSet::new().with(GBufferKindFeature {
                slab,
                drawing: Arc::new(AtomicBool::new(drawing)),
            })
        };
        // Its own surfaces go through the G-buffer, the meshes do not, and each
        // hides and shadows as in Deferred.
        let (deferred, _) = picture(&adapter, needed, Preset::DeferredFxaa, kind(true, true)).await;
        let (forward, passes) = picture(&adapter, needed, Preset::Forward, kind(true, true)).await;
        keep("deferred_slab.ppm", &deferred);
        keep("forward_slab.ppm", &forward);
        assert_eq!(
            gbuffer_part(&passes),
            ["GBufferClear", "Slab", "ForwardResolve", "ForwardLit"]
        );
        assert_alike(&deferred, &forward);

        // With nothing to draw, the frame is as if the plugin were not there.
        let (without, passes) = picture(&adapter, needed, Preset::Forward, kind(true, false)).await;
        assert_eq!(gbuffer_part(&passes), ["ForwardLit"]);
        let changed = mean_difference(&forward, &without);
        assert!(changed > 1.0, "the slab changes {changed:.3} of 255");

        // What may change others' surfaces takes them all to the G-buffer, and
        // the picture is the same.
        let (touched, passes) = picture(&adapter, needed, Preset::Forward, kind(false, true)).await;
        keep("forward_touched.ppm", &touched);
        assert_eq!(
            gbuffer_part(&passes),
            ["GBufferClear", "GBuffer", "Touch", "ForwardResolve"]
        );
        assert_alike(&without, &touched);
    });
}

#[test]
fn forward_draws_the_deferred_picture() {
    pollster::block_on(async {
        let Some((adapter, needed)) = adapter("forward like deferred").await else {
            return;
        };
        let (deferred, _) =
            picture(&adapter, needed, Preset::DeferredFxaa, FeatureSet::new()).await;
        let (forward, _) = picture(&adapter, needed, Preset::Forward, FeatureSet::new()).await;
        keep("deferred.ppm", &deferred);
        keep("forward.ppm", &forward);
        assert_alike(&deferred, &forward);

        // Where Deferred traces its lights, forward still draws them from the
        // shadow maps, and traces and denoises nothing for them.
        let traced = helio::required_wgpu_features(helio::usable_adapter_features(&adapter));
        if !traced.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_RAY_QUERIES: forward beside traced lights");
            return;
        }
        let (beside_rays, passes) =
            picture(&adapter, traced, Preset::Forward, FeatureSet::new()).await;
        eprintln!("forward's passes with ray queries: {passes:?}");
        assert!(
            !passes
                .iter()
                .any(|name| name.contains("Direct") || name.contains("Denoise")),
            "{passes:?}"
        );
        assert_alike(&forward, &beside_rays);
    });
}
