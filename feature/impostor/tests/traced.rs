//! The grid of the traced sun shadows against a brute force trace: every
//! receiver's ray is marched once through the grid the GPU built and once
//! against every caster, with the same march and the same random values. The
//! grid may only leave out casters the ray cannot meet, so the stopped rays and
//! the casters marched must be the same.

use common::{device, Paint};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::{Impostor, ViewMapping};
use helio_light_api::{GpuLight, LightType};
use helio_mesh_api::{
    GpuInstanceData, REPRESENTATION_IMPOSTOR, REPRESENTATION_IMPOSTOR_FIRST,
    REPRESENTATION_SLOT_SHIFT, TRACED_SLOTS,
};
use helio_pass_impostor::traced::{self, GridBuilder, GridInputs};
use helio_pass_impostor::{GpuImpostorDesc, ImpostorAtlas};
use wgpu::util::DeviceExt;

mod common;

const CASTS_SHADOW: u32 = 1;
const MOVABLE: u32 = 8;
const IMPOSTOR_READY: u32 = 128;
const IMPOSTOR: u32 = 65536;

/// The grid and every caster, one receiver an invocation.
const ENTRY_POINTS: &str = "\
//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows

@group(1) @binding(0) var<storage, read> points: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> results: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> representation: array<u32>;

fn seed(i: u32) -> vec3<u32> { return vec3<u32>(i, 7u, 13u); }

@compute @workgroup_size(64)
fn grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) { return; }
    let p = points[id.x];
    let ray = traced_lookup(p.xyz, p.w, seed(id.x));
    results[id.x] = vec4<u32>(ray.mask, ray.entered, ray.references, 0u);
}

@compute @workgroup_size(64)
fn brute(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) { return; }
    let p = points[id.x];
    var ray: TracedRay;
    for (var i = 0u; i < arrayLength(&representation); i++) {
        let inst = instances[i];
        let bits = representation[inst.object_row];
        if (bits & REPRESENTATION_IMPOSTOR_FIRST) == 0u { continue; }
        let slot = bits >> REPRESENTATION_SLOT_SHIFT;
        var texels = 0u;
        if slot < MESH_TRACED_SLOTS { texels = traced_descs[slot].square; }
        if !mesh_traced_caster(inst.flags, bits, inst.bounds.w, texels) { continue; }
        traced_instance(i, slot, p.xyz, p.w, seed(id.x), &ray);
    }
    results[id.x] = vec4<u32>(ray.mask, ray.entered, 0u, 0u);
}
";

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// A crown of small triangles above a ground point.
fn crown(device: &wgpu::Device, queue: &wgpu::Queue, seed: u32, tall: f32) -> Impostor {
    let mut state = seed;
    let mut next = move || random(&mut state) * 2.0 - 1.0;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for _ in 0..900 {
        let a = Vec3::new(next(), next() * tall + tall + 0.5, next());
        let b = a + Vec3::new(next(), next(), next()) * 0.25;
        let c = a + Vec3::new(next(), next(), next()) * 0.25;
        let n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        positions.extend([a, b, c]);
        normals.extend([n; 3]);
    }
    let uvs = vec![Vec2::ZERO; positions.len()];
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let tangents = vec![Vec4::ZERO; positions.len()];
    let materials = vec![0; positions.len() / 3];
    let mesh = Mesh {
        tangents: &tangents,
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        indices: &indices,
        materials: &materials,
    };
    let options = BakeOptions {
        mapping: ViewMapping::Hemisphere,
        grid: 8,
        resolution: 128,
        supersample: 2,
        occlusion_rays: 1,
        ..Default::default()
    };
    common::bake(
        device,
        queue,
        &mesh,
        &[Paint {
            colour: [0.3, 0.6, 0.2],
            hole: false,
        }],
        &options,
    )
}

struct Scene {
    instances: Vec<GpuInstanceData>,
    representation: Vec<u32>,
    /// Casters the grid must hold, ones waiting for an atlas and ones that
    /// stay in the shadow maps.
    expected: [u32; 3],
}

/// Casters of two atlases over 600 m, among them every kind that is not traced.
fn scene(impostors: &[Impostor]) -> Scene {
    let mut state = 3u32;
    let mut next = move || random(&mut state);
    let mut instances = Vec::new();
    let mut representation = Vec::new();
    let mut expected = [0u32; 3];
    for i in 0..2400u32 {
        let mut slot = i % 2;
        let mut flags = CASTS_SHADOW | IMPOSTOR | IMPOSTOR_READY;
        let mut scale = 0.5 + 5.0 * next() * next();
        let mut kind = 0;
        match i % 40 {
            3 => (flags, kind) = (flags | MOVABLE, 2),
            // No atlas yet.
            7 => (flags, kind) = (flags & !IMPOSTOR_READY, 1),
            // Larger than the tracer takes.
            11 => (scale, kind) = (60.0, 2),
            // A slot with nothing resident.
            13 => (slot, kind) = (5, 2),
            _ => {}
        }
        let desc = &impostors[(slot % 2) as usize].desc;
        let position = Vec3::new(
            next() * 600.0 - 300.0,
            next() * 20.0,
            next() * 600.0 - 300.0,
        );
        let tilt = Quat::from_rotation_y(next() * std::f32::consts::TAU)
            * Quat::from_rotation_x((next() - 0.5) * 0.4);
        // One in nine is mirrored.
        let sx = if i % 9 == 0 { -scale } else { scale };
        let model =
            Mat4::from_scale_rotation_translation(Vec3::new(sx, scale, scale), tilt, position);
        let normal = Mat3::from_mat4(model).inverse().transpose();
        let mut data: GpuInstanceData = bytemuck::Zeroable::zeroed();
        data.model = model.to_cols_array();
        data.prev_model = data.model;
        for c in 0..3 {
            data.normal_mat[4 * c..4 * c + 3].copy_from_slice(&normal.col(c).to_array());
        }
        let centre = model.transform_point3(desc.center);
        data.bounds = [centre.x, centre.y, centre.z, desc.radius * scale];
        data.flags = flags;
        data.object_row = i;
        representation.push(
            REPRESENTATION_IMPOSTOR
                | REPRESENTATION_IMPOSTOR_FIRST
                | (slot << REPRESENTATION_SLOT_SHIFT),
        );
        if data.bounds[3] > 64.0 {
            kind = if kind == 1 { 1 } else { 2 };
        }
        expected[kind] += 1;
        instances.push(data);
    }
    Scene {
        instances,
        representation,
        expected,
    }
}

fn init(device: &wgpu::Device, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: data,
        usage,
    })
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, from: &wgpu::Buffer) -> Vec<u32> {
    let to = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: from.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(from, 0, &to, 0, from.size());
    queue.submit([encoder.finish()]);
    to.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device");
    let data = to.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice(&data).to_vec()
}

fn sun(toward: Vec3) -> GpuLight {
    let mut light: GpuLight = bytemuck::Zeroable::zeroed();
    let along = -toward;
    light.direction_outer = [along.x, along.y, along.z, 0.0];
    light.color_intensity = [1.0, 1.0, 1.0, 10.0];
    light.light_type = LightType::Directional as u32;
    light.shadow_index = 0;
    light
}

#[test]
fn the_grid_meets_what_a_trace_of_every_caster_meets() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    if !helio_core::texture_table_uses_binding_arrays(device.features()) {
        eprintln!("no binding arrays: skipped");
        return;
    }
    let impostors = [
        crown(&device, &queue, 21, 1.0),
        crown(&device, &queue, 77, 2.5),
    ];
    let atlas_layout = ImpostorAtlas::layout(&device, wgpu::ShaderStages::COMPUTE);
    let atlases: Vec<ImpostorAtlas> = impostors
        .iter()
        .map(|i| ImpostorAtlas::new(&device, &queue, &atlas_layout, i, ""))
        .collect();
    let scene = scene(&impostors);
    let rows = scene.instances.len() as u32;

    use wgpu::BufferUsages as U;
    let storage = U::STORAGE | U::COPY_DST | U::COPY_SRC;
    let camera = init(&device, &[0u8; 4096], storage);
    let instances = init(&device, bytemuck::cast_slice(&scene.instances), storage);
    let representation = init(
        &device,
        bytemuck::cast_slice(&scene.representation),
        storage,
    );
    let spaces = init(
        &device,
        bytemuck::cast_slice(&Mat4::IDENTITY.to_cols_array()),
        storage,
    );
    let casters: Vec<u32> = (0..rows).flat_map(|i| [3, 1, 0, 0, i]).collect();
    let casters = init(&device, bytemuck::cast_slice(&casters), storage);
    let batch_counts = init(&device, bytemuck::cast_slice(&[rows, rows, 0, 0]), storage);
    let stats = init(
        &device,
        &vec![0u8; helio_core::stats::CAPACITY as usize * 4],
        storage,
    );
    // The sun is not the first light: others come before it.
    let mut lights = vec![<GpuLight as bytemuck::Zeroable>::zeroed(); 200];
    let lights_buffer = init(&device, bytemuck::cast_slice(&lights), storage);

    let mut builder = GridBuilder::new(&device);
    let grid = builder.buffers(&device, rows);
    let mut descs = vec![<GpuImpostorDesc as bytemuck::Zeroable>::zeroed(); TRACED_SLOTS as usize];
    for (slot, impostor) in impostors.iter().enumerate() {
        descs[slot] = GpuImpostorDesc::from(&impostor.desc);
    }
    queue.write_buffer(&grid.descs, 0, bytemuck::cast_slice(&descs));

    let build = |builder: &mut GridBuilder| {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            builder.record(
                &device,
                &mut cmds,
                &|buffer, data| queue.write_buffer(buffer, 0, data),
                GridInputs {
                    camera: &camera,
                    lights: &lights_buffer,
                    casters: &casters,
                    batch_counts: &batch_counts,
                    instances: &instances,
                    coordinate_spaces: &spaces,
                    representation: &representation,
                    stats: &stats,
                },
                [1, 2, 0, 0],
                [0, 1, 2, 3, 4, 5, 6, 7],
                0,
            );
        }
        queue.submit([encoder.finish()]);
    };

    // The traversal's own layout.
    let entry = |binding, ty, count| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count,
    };
    let buffer = |read_only| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let mut entries: Vec<_> = (0..7).map(|b| entry(b, buffer(true), None)).collect();
    entries.push(entry(
        7,
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        std::num::NonZeroU32::new(TRACED_SLOTS),
    ));
    entries.push(entry(
        8,
        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        None,
    ));
    let core_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    });
    let io_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, buffer(true), None),
            entry(1, buffer(false), None),
            entry(2, buffer(true), None),
        ],
    });
    let source = traced::traversal_source(ENTRY_POINTS);
    let module = helio_core::shader::module_with(
        &device,
        "traced test",
        source.as_str(),
        &traced::traced_snippets(),
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&core_layout), Some(&io_layout)],
        immediate_size: 0,
    });
    let pipelines = ["grid", "brute"].map(|name| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let views: Vec<wgpu::TextureView> = (0..TRACED_SLOTS as usize)
        .map(|slot| atlases[slot.min(1)].textures()[1].create_view(&Default::default()))
        .collect();
    let views: Vec<&wgpu::TextureView> = views.iter().collect();

    let mut builds = 0;
    // A high sun and one near the horizon: the second is a rebuild.
    for toward in [
        Vec3::new(0.3, 0.9, 0.2).normalize(),
        Vec3::new(-0.8, 0.12, 0.55).normalize(),
    ] {
        lights[150] = sun(toward);
        queue.write_buffer(&lights_buffer, 0, bytemuck::cast_slice(&lights));
        build(&mut builder);
        builds += 1;
        let counts = read(&device, &queue, builder.counts());
        assert_eq!(counts[7], builds, "a new sun builds the grid again");
        // Unchanged inputs build nothing.
        build(&mut builder);
        let counts = read(&device, &queue, builder.counts());
        assert_eq!(counts[7], builds, "an unchanged grid is kept");
        let (trees, references, dropped) = (counts[2], counts[3], counts[4]);
        println!(
            "{trees} casters, {references} references, {} cells, longest {}",
            counts[8], counts[9]
        );
        assert_eq!([trees, counts[5], counts[6]], scene.expected);
        assert_eq!(dropped, 0);

        // Receivers behind casters, and anywhere.
        let mut state = 99u32;
        let mut next = move || random(&mut state);
        let points: Vec<[f32; 4]> = (0..16_384usize)
            .map(|i| {
                let at = if i % 2 == 0 {
                    let bounds =
                        scene.instances[(next() * rows as f32) as usize % rows as usize].bounds;
                    let off = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 1.6 * bounds[3];
                    Vec3::new(bounds[0], bounds[1], bounds[2]) + off - toward * (next() * 30.0)
                } else {
                    Vec3::new(
                        next() * 640.0 - 320.0,
                        next() * 30.0 - 5.0,
                        next() * 640.0 - 320.0,
                    )
                };
                [at.x, at.y, at.z, 0.005 + 0.1 * next()]
            })
            .collect();
        let points_buffer = init(&device, bytemuck::cast_slice(&points), storage);
        let results = pipelines.each_ref().map(|pipeline| {
            let out = init(&device, &vec![0u8; points.len() * 16], storage);
            let mut resources: Vec<_> = [
                &grid.frame,
                &grid.cells,
                &grid.refs,
                &grid.trees,
                &instances,
                &spaces,
                &grid.descs,
            ]
            .iter()
            .map(|b| b.as_entire_binding())
            .collect();
            resources.push(wgpu::BindingResource::TextureViewArray(&views));
            resources.push(wgpu::BindingResource::Sampler(&sampler));
            let group = |layout, resources: Vec<wgpu::BindingResource<'_>>| {
                let entries: Vec<_> = resources
                    .into_iter()
                    .enumerate()
                    .map(|(b, resource)| wgpu::BindGroupEntry {
                        binding: b as u32,
                        resource,
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout,
                    entries: &entries,
                })
            };
            let core = group(&core_layout, resources);
            let io = group(
                &io_layout,
                vec![
                    points_buffer.as_entire_binding(),
                    out.as_entire_binding(),
                    representation.as_entire_binding(),
                ],
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &core, &[]);
                pass.set_bind_group(1, &io, &[]);
                pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
            }
            queue.submit([encoder.finish()]);
            read(&device, &queue, &out)
        });
        let (mut shaded, mut whole, mut different, mut listed, mut marched) =
            (0u32, 0u32, 0u32, 0u64, 0u64);
        for (grid, brute) in results[0].chunks_exact(4).zip(results[1].chunks_exact(4)) {
            shaded += u32::from(brute[0] != 0);
            whole += u32::from(brute[0] == 0xffff);
            listed += u64::from(grid[2]);
            marched += u64::from(grid[1]);
            // A ray stopped for every threshold ends the grid's walk early.
            if grid[0] != brute[0] || (brute[0] != 0xffff && grid[1] != brute[1]) {
                different += 1;
            }
        }
        println!(
            "{shaded} receivers shaded ({whole} wholly), {listed} listed, {marched} marched, {different} differ"
        );
        assert!(shaded > 1500, "the test's receivers are barely shaded");
        assert!(shaded - whole > 200, "no partly shaded receivers");
        assert_eq!(different, 0, "the grid and the brute force differ");
    }
}
