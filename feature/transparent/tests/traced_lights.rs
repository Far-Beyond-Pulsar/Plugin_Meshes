//! What a glass layer's fragment is lit by where the graph draws no shadow
//! maps (`SurfaceShadows::Rays`): the pass's own light function and
//! visibility, run for one point 4096 times over (one per fragment position),
//! beside a wall in the frame's TLAS. The lamps behind the wall give nothing,
//! diffuse or highlight; a point with few lamps is lit by all of them exactly;
//! a point with many traces `shadow_rays` rays and is lit right on average.
//! Without ray queries each test returns at once.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_core::{
    BlasGeometry, BlasManager, BlasSegment, BufferHandle, GpuCameraUniforms, RenderPass,
    ResourceKey, SceneBufferProjection, SceneInput, TlasInstanceInput, TlasManager,
};
use helio_light_api::{
    ForwardLampModel, GpuLight, LightType, LIGHT_ZBINS_COUNT, LIGHT_ZBIN_BINS_OFFSET,
    LIGHT_ZBIN_PREFIX_WORDS,
};
use helio_mesh_api::{
    OccluderAlpha, RayInstance, RayOccluders, MESH_INDICES, MESH_VERTICES, RAY_INSTANCES,
};
use helio_pass_transparent::{program_snippets, SurfaceShadows};
use wgpu::util::DeviceExt;

/// Fragments a side of the probe's square.
const SIDE: u32 = 64;
/// The lit point, seen from the origin.
const POINT: Vec3 = Vec3::new(0.0, 0.0, -5.0);
/// The wall: the plane `x = 1`, right of the point.
const WALL_X: f32 = 1.0;

fn program(binding: helio_mats::MaterialBindingConfig) -> String {
    format!(
        "enable wgpu_ray_query;
{header}
//!use helio_prelude
//!use frame_surface
//!use frame_bsdf
//!use light_list
//!use light_zbins
//!use sun_occlusion
//!use light_forward_lamp
//!use light_forward
//!use light_visibility
//!use light_rays
{occluders}
struct Globals {{ shadow_rays: u32 }}
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: Globals;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(3) var<storage, read> light_zbin_data: array<u32>;
@group(0) @binding(4) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(0) @binding(5) var sun_occlusion_maps: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> sun_occlusion_pages: array<u32>;
@group(0) @binding(7) var<storage, read_write> result: array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let lit = light_forward(vec2<f32>(id.xy) + 0.5, vec3<f32>({x:?}, {y:?}, {z:?}),
        vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.04), vec3<f32>(0.5), 0.6, 0.0);
    let at = 2u * (id.y * {SIDE}u + id.x);
    result[at] = vec4<f32>(lit.diffuse, 0.0);
    result[at + 1u] = vec4<f32>(lit.specular, 0.0);
}}",
        header = helio_mats::vg_alpha::module_header(binding),
        occluders = RayOccluders::bindings_wgsl(binding, OccluderAlpha::OwnTable, 1),
        x = POINT.x,
        y = POINT.y,
        z = POINT.z,
    )
}

/// Runs [`program`] over the inputs the test wrote.
struct Probe {
    pipeline: wgpu::ComputePipeline,
    occluders: RayOccluders,
    group: wgpu::BindGroup,
}

/// Publishes the frame's TLAS and its rows, as the meshes' projection does.
struct Casters {
    tlas: TlasManager,
    _blas: BlasManager,
    rows: wgpu::Buffer,
}

impl RenderPass for Casters {
    fn name(&self) -> &'static str {
        "Casters"
    }
    fn writes(&self) -> &'static [&'static str] {
        &[helio_core::resource_keys::RENDER_ENVIRONMENT, RAY_INSTANCES]
    }
    fn publish<'a>(&self, registry: &mut helio_core::ResourceRegistry<'a>) {
        // The pass outlives the frame it publishes to.
        let (tlas, rows): (&'a wgpu::Tlas, &'a wgpu::Buffer) = unsafe {
            (
                std::mem::transmute(self.tlas.tlas().unwrap()),
                std::mem::transmute(&self.rows),
            )
        };
        registry.write(
            helio_core::resource_keys::render_environment(),
            helio_core::RenderEnvironment {
                clear_color: [0.0; 4],
                ambient_color: [0.0; 3],
                ambient_intensity: 0.0,
                tlas: Some(tlas),
            },
            "Casters",
        );
        registry.write_buffer(ResourceKey::new(RAY_INSTANCES), rows, "Casters");
    }
    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        "Probe"
    }
    fn reads(&self) -> &'static [&'static str] {
        &[helio_core::resource_keys::RENDER_ENVIRONMENT, RAY_INSTANCES]
    }
    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let occluders = self.occluders.bind_group(ctx);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_bind_group(1, &occluders, &[]);
        pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
        Ok(())
    }
}

struct Frame {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
}

impl SceneInput for Frame {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn frame_count(&self) -> u64 {
        1
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

/// The device; none without ray queries.
fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("no ray queries on {:?}: skipped", adapter.get_info().name);
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY
            | adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES,
        required_limits: adapter.limits(),
        // wgpu's ray queries are experimental, and what this test is about.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .expect("a device with the adapter's own limits");
    Some((Arc::new(device), Arc::new(queue)))
}

/// One tile over the whole frame, every lamp in its every depth bin.
fn one_tile(count: u32) -> Vec<u32> {
    let mut words = vec![0u32; LIGHT_ZBIN_PREFIX_WORDS as usize];
    let mask_words = count.div_ceil(32);
    let sorted = LIGHT_ZBIN_PREFIX_WORDS;
    let masks = sorted + count;
    let end = masks + mask_words;
    words[..13].copy_from_slice(&[
        1,
        1,
        16,
        mask_words,
        0,
        count,
        0,
        LIGHT_ZBINS_COUNT,
        0.1f32.to_bits(),
        1.0f32.to_bits(),
        sorted,
        masks,
        end,
    ]);
    for bin in 0..LIGHT_ZBINS_COUNT {
        words[(LIGHT_ZBIN_BINS_OFFSET + 2 * bin + 1) as usize] = count - 1;
    }
    words.extend(0..count);
    words.extend((0..mask_words).map(|w| {
        let left = count - 32 * w;
        if left >= 32 {
            u32::MAX
        } else {
            (1 << left) - 1
        }
    }));
    words
}

/// The diffuse and highlight light every fragment gets from `lamps` with
/// `shadow_rays` rays each (0: no limit).
fn light(
    (device, queue): &(Arc<wgpu::Device>, Arc<wgpu::Queue>),
    lamps: &[GpuLight],
    shadow_rays: u32,
    wall: bool,
) -> Vec<[Vec3; 2]> {
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("traced lights"),
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let projection = helio_core::depth::perspective(1.0, 1.0, 0.1);
    let data = GpuCameraUniforms::new(
        Mat4::IDENTITY,
        projection,
        Vec3::ZERO,
        0.1,
        100.0,
        0,
        [0.0; 2],
        projection,
    );
    let camera = init(bytemuck::cast_slice(&[data; 2]), storage);

    // The wall: a 20 m square.
    let stride = helio_mesh_api::PackedVertex::STRIDE as usize;
    let mut words = vec![0u8; stride * 4];
    for (i, (y, z)) in [
        (-10.0f32, -15.0f32),
        (10.0, -15.0),
        (10.0, 5.0),
        (-10.0, 5.0),
    ]
    .into_iter()
    .enumerate()
    {
        words[i * stride..i * stride + 12].copy_from_slice(bytemuck::cast_slice(&[WALL_X, y, z]));
    }
    let pool = storage | wgpu::BufferUsages::BLAS_INPUT;
    let vertices = init(&words, pool);
    let indices = init(bytemuck::cast_slice(&[0u32, 1, 2, 0, 2, 3]), pool);
    let mut blas = BlasManager::new(device.clone());
    let mut tlas = TlasManager::new(device.clone(), 1);
    let mut encoder = device.create_command_encoder(&Default::default());
    blas.build(
        0,
        &mut encoder,
        vec![BlasSegment {
            geometry: BlasGeometry {
                positions_revision: 0,
                topology_revision: 0,
                vertices: &vertices,
                first_vertex: 0,
                vertex_count: 4,
                vertex_stride: helio_mesh_api::PackedVertex::STRIDE,
                indices: Some(&indices),
                first_index: 0,
                index_count: 6,
            },
            opaque: true,
        }],
        helio_core::Movability::Static,
    )
    .unwrap();
    let placed = TlasInstanceInput {
        geometry_id: 0,
        custom_data: 0,
        transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    };
    let instances = if wall { vec![placed] } else { vec![] };
    let masks = vec![helio_mesh_api::ray_instance_mask(0, false); instances.len()];
    tlas.build_masked(&mut encoder, &instances, &blas, &masks)
        .unwrap();
    queue.submit([encoder.finish()]);

    let occluders = RayOccluders::new(
        device,
        queue,
        wgpu::ShaderStages::COMPUTE,
        OccluderAlpha::OwnTable,
    );
    let binding = helio_mats::MaterialBindingConfig::for_device(device);
    let module = helio_core::shader::module_with(
        device,
        "traced lights",
        &*program(binding),
        &[
            program_snippets(SurfaceShadows::Rays, ForwardLampModel::Point),
            vec![helio_frame_api::gbuffer::SURFACE_SNIPPET],
        ]
        .concat(),
    );
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buffer = |ty| wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let rows = buffer(wgpu::BufferBindingType::Storage { read_only: true });
    let uniform = buffer(wgpu::BufferBindingType::Uniform);
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, rows),
            entry(1, uniform),
            entry(2, rows),
            entry(3, rows),
            entry(4, uniform),
            entry(
                5,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(6, rows),
            entry(
                7,
                buffer(wgpu::BufferBindingType::Storage { read_only: false }),
            ),
        ],
    });
    let target_usage =
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let texture = |format| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: target_usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    };
    let size = u64::from(SIDE * SIDE) * 32;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: storage | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    // No terrain between the point and a sun: no occlusion published.
    let no_occlusion = init(&[0; 1024], wgpu::BufferUsages::UNIFORM);
    let globals = init(
        bytemuck::cast_slice(&[shadow_rays, 0, 0, 0]),
        wgpu::BufferUsages::UNIFORM,
    );
    let lamp_rows = init(bytemuck::cast_slice(lamps), storage);
    let bins = init(bytemuck::cast_slice(&one_tile(lamps.len() as u32)), storage);
    let no_pages = init(&[0; 16], storage);
    let no_maps = texture(wgpu::TextureFormat::R32Float);
    let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            bind(0, camera.as_entire_binding()),
            bind(1, globals.as_entire_binding()),
            bind(2, lamp_rows.as_entire_binding()),
            bind(3, bins.as_entire_binding()),
            bind(4, no_occlusion.as_entire_binding()),
            bind(5, wgpu::BindingResource::TextureView(&no_maps)),
            bind(6, no_pages.as_entire_binding()),
            bind(7, output.as_entire_binding()),
        ],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("traced lights"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout), Some(occluders.layout())],
                immediate_size: 0,
            }),
        ),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut graph = helio_core::RenderGraph::new_with_external_device(device, queue);
    graph.add_pass(Box::new(Casters {
        tlas,
        _blas: blas,
        rows: init(
            bytemuck::bytes_of(&<RayInstance as bytemuck::Zeroable>::zeroed()),
            storage,
        ),
    }));
    graph.add_pass(Box::new(Probe {
        pipeline,
        occluders,
        group,
    }));
    graph.lock(SIDE, SIDE);
    let handles = [
        (MESH_VERTICES.key(), &vertices),
        (MESH_INDICES.key(), &indices),
    ]
    .map(|(key, buffer)| {
        (
            key,
            BufferHandle {
                buffer: buffer.clone(),
                epoch: 0,
                row_bytes: 4,
                content_generation: 0,
            },
        )
    });
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
        camera,
        data,
        projection: SceneBufferProjection::from_handles(handles),
    };
    let target = texture(wgpu::TextureFormat::Rgba16Float);
    graph.execute(&frame, &target, &target).unwrap();

    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
    bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)
        .chunks(2)
        .map(|two| two.iter().map(|v| Vec3::from_slice(v)).collect::<Vec<_>>())
        .map(|two| [two[0], two[1]])
        .collect()
}

/// `count` lamps in front of the point, every other one behind the wall, no
/// two the same colour or strength.
fn lamps(count: usize) -> Vec<GpuLight> {
    (0..count)
        .map(|i| {
            let at = i as f32 / count as f32;
            let side = if i % 2 == 0 { -1.0 } else { 1.0 };
            GpuLight {
                light_type: LightType::Point as u32,
                position_range: [side * (2.0 + at), at, -2.0 - at, 50.0],
                color_intensity: [1.0, 0.2 + 0.8 * at, 1.0 - 0.8 * at, 10.0 + 90.0 * at],
                ..Default::default()
            }
        })
        .collect()
}

/// The lamps the wall does not hide.
fn open(lamps: &[GpuLight]) -> Vec<GpuLight> {
    let left = lamps.iter().filter(|lamp| lamp.position_range[0] < 0.0);
    left.copied().collect()
}

fn mean(points: &[[Vec3; 2]]) -> [Vec3; 2] {
    [0, 1].map(|i| points.iter().map(|p| p[i]).sum::<Vec3>() / points.len() as f32)
}

fn close(a: Vec3, b: Vec3, share: f32) -> bool {
    (a - b).abs().cmple(b * share).all()
}

#[test]
fn a_lamp_behind_a_wall_gives_glass_neither_light_nor_highlight() {
    let Some(gpu) = gpu() else { return };
    let few = lamps(4);
    let behind: Vec<_> = few
        .iter()
        .filter(|l| l.position_range[0] > 0.0)
        .copied()
        .collect();
    let lit = light(&gpu, &behind, 4, false)[0];
    assert!(lit.iter().all(|part| part.min_element() > 0.0), "{lit:?}");
    for point in light(&gpu, &behind, 4, true) {
        assert_eq!(point, [Vec3::ZERO; 2]);
    }
    // Its own setting: a lamp that casts no traced shadow lights through.
    let mut through = behind.clone();
    through
        .iter_mut()
        .for_each(|lamp| lamp.set_ray_traced_shadows(false));
    assert_eq!(light(&gpu, &through, 4, true)[0], lit);
    // No more lamps than rays: every fragment holds the exact sum.
    let exact = light(&gpu, &open(&few), 0, false)[0];
    for point in light(&gpu, &few, 4, true) {
        assert!(
            (0..2).all(|i| close(point[i], exact[i], 1e-4)),
            "{point:?}, {exact:?}"
        );
    }
}

/// 60 lamps and 4 rays: a fragment holds the light of the few lamps it drew,
/// and the fragments' mean the sum over all. The standard error of 4096 draws
/// of 4 is under 1 % of the sum (half the light is behind the wall, so a
/// draw's deviation is about the sum itself; per channel up to about twice
/// it): 4 % is past four of it.
#[test]
fn many_lamps_are_lit_right_on_average_with_few_rays() {
    let Some(gpu) = gpu() else { return };
    let many = lamps(60);
    let exact = light(&gpu, &open(&many), 0, false)[0];
    let traced = light(&gpu, &many, 0, true)[0];
    assert!(
        (0..2).all(|i| close(traced[i], exact[i], 1e-4)),
        "{traced:?}, {exact:?}"
    );
    let drawn = light(&gpu, &many, 4, true);
    let average = mean(&drawn);
    assert!(
        (0..2).all(|i| close(average[i], exact[i], 0.04)),
        "{average:?}, {exact:?}"
    );
    assert!(
        drawn.iter().any(|point| *point != drawn[0]),
        "the draws differ by fragment"
    );
}
