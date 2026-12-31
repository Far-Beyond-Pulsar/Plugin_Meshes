//! The grid of the traced sun shadows against a brute force trace: every
//! receiver's ray is marched once through the grid the GPU built and once
//! against every caster, with the same march and the same random values. The
//! grid may only leave out casters the ray cannot meet, so the stopped rays and
//! the casters marched must be the same.

use common::{device, Paint};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::{Impostor, ViewMapping};
use helio_light_api::{DirectionalLight, DirectionalLights};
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
    let ray = traced_lookup(p.xyz, p.w, seed(id.x), true);
    results[id.x] = vec4<u32>(ray.mask, ray.entered, ray.references, ray.cut | (ray.steps << 1u));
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
    results[id.x] = vec4<u32>(ray.mask, ray.entered, 0u, ray.steps << 1u);
}

// One sun line of the coarse map against every caster, with the map's own
// random draws: the texel `id.x` of a map `MAP_SIDE` a side. xy of the result:
// the rays stopped, the highest stopping caster's height.
const MAP_SIDE: u32 = 128u;

@compute @workgroup_size(64)
fn column(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) { return; }
    let p = points[id.x];
    var mask = 0u;
    var height = -1e30;
    for (var i = 0u; i < arrayLength(&representation); i++) {
        let inst = instances[i];
        let bits = representation[inst.object_row];
        if (bits & REPRESENTATION_IMPOSTOR_FIRST) == 0u { continue; }
        let slot = bits >> REPRESENTATION_SLOT_SHIFT;
        var texels = 0u;
        if slot < MESH_TRACED_SLOTS { texels = traced_descs[slot].square; }
        if !mesh_traced_caster(inst.flags, bits, inst.bounds.w, texels) { continue; }
        var one: TracedRay;
        traced_instance(i, slot, p.xyz, p.w, vec3<u32>(id.x % MAP_SIDE, id.x / MAP_SIDE, 0u), &one);
        if one.mask != 0u {
            mask |= one.mask;
            // The grid's centre of the caster (its box's, not the bounds').
            let desc = traced_descs[slot];
            let centre = (impostor_world(inst) * vec4<f32>(0.5 * (desc.bounds_min + desc.bounds_max), 1.0)).xyz;
            height = max(height, dot(centre, traced_frame.toward.xyz));
        }
    }
    results[id.x] = vec4<u32>(mask, bitcast<u32>(height), 0u, 0u);
}
";

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// A crown of small triangles above a ground point.
fn crown(device: &wgpu::Device, queue: &wgpu::Queue, seed: u32, tall: f32) -> Impostor {
    leaves(device, queue, seed, tall, 900)
}

/// The corners of [`leaves`]' triangles, three each, from draws in -1..1.
fn leaf_triangles(next: &mut impl FnMut() -> f32, tall: f32, count: usize) -> Vec<Vec3> {
    let mut positions = Vec::new();
    for _ in 0..count {
        let a = Vec3::new(next(), next() * tall + tall + 0.5, next());
        let b = a + Vec3::new(next(), next(), next()) * 0.25;
        let c = a + Vec3::new(next(), next(), next()) * 0.25;
        positions.extend([a, b, c]);
    }
    positions
}

/// A crown of `count` small triangles above a ground point.
fn leaves(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    seed: u32,
    tall: f32,
    count: usize,
) -> Impostor {
    let mut state = seed;
    let mut next = move || random(&mut state) * 2.0 - 1.0;
    let positions = leaf_triangles(&mut next, tall, count);
    let normals: Vec<Vec3> = positions
        .chunks_exact(3)
        .flat_map(|t| [(t[1] - t[0]).cross(t[2] - t[0]).normalize_or(Vec3::Y); 3])
        .collect();
    let uvs = vec![Vec2::ZERO; positions.len()];
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let tangents = vec![Vec4::ZERO; positions.len()];
    let materials = vec![0; positions.len() / 3];
    let mesh = Mesh {
        tangents: &tangents,
        colors: &[],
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

/// The lights' directional row with `toward` the primary sun, casting shadows (a hard edge).
fn sun(toward: Vec3) -> DirectionalLights {
    let mut row = DirectionalLights::default();
    row.lights[0] = DirectionalLight {
        toward: [toward.x, toward.y, toward.z, 1.0],
        // The first row of the light list.
        radiance: [10.0, 10.0, 10.0, f32::from_bits(1)],
        disk: [0.0; 4],
    };
    row.count = [1, 0, 0, 0];
    row
}

/// A scene's casters in a grid the GPU builds, and the traversal's two entry points over receivers.
struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    builder: GridBuilder,
    grid: traced::GridBuffers,
    camera: wgpu::Buffer,
    instances: wgpu::Buffer,
    representation: wgpu::Buffer,
    spaces: wgpu::Buffer,
    casters: wgpu::Buffer,
    caster_counts: wgpu::Buffer,
    stats: wgpu::Buffer,
    lights: wgpu::Buffer,
    light_list: wgpu::Buffer,
    core_layout: wgpu::BindGroupLayout,
    io_layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 2],
    column: wgpu::ComputePipeline,
    /// `brute` with `TRACED_ONCE` (`impostors.traced_coverage_once`).
    brute_once: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    views: Vec<wgpu::TextureView>,
}

/// One receiver's lookup: the rays it stopped, the casters it marched, the references its cell lists, whether it
/// was cut and the march steps it took.
#[derive(Clone, Copy)]
struct Lookup {
    mask: u32,
    entered: u32,
    references: u32,
    cut: bool,
    steps: u32,
}

impl Lookup {
    fn from(row: &[u32]) -> Self {
        Self {
            mask: row[0],
            entered: row[1],
            references: row[2],
            cut: row[3] & 1 != 0,
            steps: row[3] >> 1,
        }
    }
}

impl Rig {
    /// `None` without a GPU that binds texture arrays.
    fn new(
        impostors: impl FnOnce(&wgpu::Device, &wgpu::Queue) -> Vec<Impostor>,
        scene: impl FnOnce(&[Impostor]) -> Scene,
    ) -> Option<(Self, Scene)> {
        let Some((device, queue)) = device() else {
            eprintln!("no GPU adapter: skipped");
            return None;
        };
        if !helio_core::texture_table_uses_binding_arrays(device.features()) {
            eprintln!("no binding arrays: skipped");
            return None;
        }
        let impostors = impostors(&device, &queue);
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
        let caster_counts = init(
            &device,
            bytemuck::cast_slice(&[rows, 0, 0, 0, 0, 0, 0]),
            storage,
        );
        let stats = init(
            &device,
            &vec![0u8; helio_core::stats::CAPACITY as usize * 4],
            storage,
        );
        let lights = init(
            &device,
            bytemuck::bytes_of(&DirectionalLights::default()),
            storage,
        );
        // The sun's row: it casts shadows.
        let light_list = init(
            &device,
            bytemuck::bytes_of(&helio_light_api::GpuLight::default()),
            storage,
        );

        let mut builder = GridBuilder::new(&device);
        let grid = builder.buffers(&device, rows);
        let mut descs =
            vec![<GpuImpostorDesc as bytemuck::Zeroable>::zeroed(); TRACED_SLOTS as usize];
        for (slot, impostor) in impostors.iter().enumerate() {
            descs[slot] = GpuImpostorDesc::from(&impostor.desc);
        }
        queue.write_buffer(&grid.descs, 0, bytemuck::cast_slice(&descs));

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
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = ["grid", "brute"].map(pipeline);
        let column = pipeline("column");
        let brute_once = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("brute once"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("brute"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("TRACED_ONCE", 1.0)],
                ..Default::default()
            },
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let views: Vec<wgpu::TextureView> = (0..TRACED_SLOTS as usize)
            .map(|slot| {
                atlases[slot.min(atlases.len() - 1)].textures()[1].create_view(&Default::default())
            })
            .collect();
        let rig = Self {
            device,
            queue,
            builder,
            grid,
            camera,
            instances,
            representation,
            spaces,
            casters,
            caster_counts,
            stats,
            lights,
            light_list,
            core_layout,
            io_layout,
            pipelines,
            column,
            brute_once,
            sampler,
            views,
        };
        Some((rig, scene))
    }

    /// Builds the grid for a sun `toward` (nothing when nothing changed), and returns the builder's counters.
    fn build(&mut self, toward: Vec3) -> Vec<u32> {
        self.queue
            .write_buffer(&self.lights, 0, bytemuck::bytes_of(&sun(toward)));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            let queue = &self.queue;
            self.builder.record(
                &self.device,
                &mut cmds,
                &|buffer, offset, data| queue.write_buffer(buffer, offset, data),
                GridInputs {
                    camera: &self.camera,
                    sun: &self.lights,
                    lights: &self.light_list,
                    casters: &self.casters,
                    caster_counts: &self.caster_counts,
                    instances: &self.instances,
                    coordinate_spaces: &self.spaces,
                    representation: &self.representation,
                    stats: &self.stats,
                    sources: &[],
                    origin: [0.0; 4],
                    instances_traced: true,
                },
                [1, 2, 0, 0],
                [0, 1, 2, 3, 4, 5, 6, 7],
                0,
                traced::GRID_CELL_DEFAULT,
            );
        }
        self.queue.submit([encoder.finish()]);
        read(&self.device, &self.queue, self.builder.counts())
    }

    /// Every receiver (`xyz`, `w` its footprint) looked up in the grid, and traced against every caster.
    fn trace(&self, points: &[[f32; 4]]) -> [Vec<Lookup>; 2] {
        self.pipelines.each_ref().map(|pipeline| {
            self.run(pipeline, points)
                .chunks_exact(4)
                .map(Lookup::from)
                .collect()
        })
    }

    /// One dispatch of `pipeline` over `points`: four words a point.
    fn run(&self, pipeline: &wgpu::ComputePipeline, points: &[[f32; 4]]) -> Vec<u32> {
        use wgpu::BufferUsages as U;
        let storage = U::STORAGE | U::COPY_DST | U::COPY_SRC;
        let device = &self.device;
        let points_buffer = init(device, bytemuck::cast_slice(points), storage);
        let views: Vec<&wgpu::TextureView> = self.views.iter().collect();
        let out = init(device, &vec![0u8; points.len() * 16], storage);
        let mut resources: Vec<_> = [
            &self.grid.frame,
            &self.grid.cells,
            &self.grid.refs,
            &self.grid.trees,
            &self.instances,
            &self.spaces,
            &self.grid.descs,
        ]
        .iter()
        .map(|b| b.as_entire_binding())
        .collect();
        resources.push(wgpu::BindingResource::TextureViewArray(&views));
        resources.push(wgpu::BindingResource::Sampler(&self.sampler));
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
        let core = group(&self.core_layout, resources);
        let io = group(
            &self.io_layout,
            vec![
                points_buffer.as_entire_binding(),
                out.as_entire_binding(),
                self.representation.as_entire_binding(),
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
        self.queue.submit([encoder.finish()]);
        read(device, &self.queue, &out)
    }
}

#[test]
fn the_grid_meets_what_a_trace_of_every_caster_meets() {
    let Some((mut rig, scene)) = Rig::new(
        |device, queue| vec![crown(device, queue, 21, 1.0), crown(device, queue, 77, 2.5)],
        scene,
    ) else {
        return;
    };
    let rows = scene.instances.len() as u32;
    let mut builds = 0;
    // A high sun and one near the horizon: the second is a rebuild.
    for toward in [
        Vec3::new(0.3, 0.9, 0.2).normalize(),
        Vec3::new(-0.8, 0.12, 0.55).normalize(),
    ] {
        let counts = rig.build(toward);
        builds += 1;
        assert_eq!(counts[7], builds, "a new sun builds the grid again");
        // Unchanged inputs build nothing.
        let counts = rig.build(toward);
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
        let [grid, brute] = rig.trace(&points);
        let (mut shaded, mut whole, mut different, mut listed, mut marched, mut cut, mut most) =
            (0u32, 0u32, 0u32, 0u64, 0u64, 0u32, 0u32);
        for (grid, brute) in grid.iter().zip(&brute) {
            shaded += u32::from(brute.mask != 0);
            whole += u32::from(brute.mask == 0xffff);
            listed += u64::from(grid.references);
            marched += u64::from(grid.entered);
            cut += u32::from(grid.cut);
            most = most.max(grid.steps);
            // A ray stopped for every threshold ends the grid's walk early.
            if grid.mask != brute.mask || (brute.mask != 0xffff && grid.entered != brute.entered) {
                different += 1;
            }
        }
        println!(
            "{shaded} receivers shaded ({whole} wholly), {listed} listed, {marched} marched, {different} differ, {cut} cut, most steps {most}"
        );
        assert!(shaded > 1500, "the test's receivers are barely shaded");
        assert!(shaded - whole > 200, "no partly shaded receivers");
        // Within its bounds the walk is whole: the comparison is with every caster.
        assert_eq!(cut, 0, "a lookup of this scene was cut");
        assert_eq!(different, 0, "the grid and the brute force differ");
    }
}

/// The trees name instance rows, so a re-sort that moves the same casters to other rows (the object batch's
/// order word) has to build the grid again in the frame it happens (Pulsar-Native#2277): a kept grid marched
/// another object's placement for every tree that moved.
#[test]
fn the_grid_builds_again_when_the_casters_move_to_other_instance_rows() {
    let Some((mut rig, _)) = Rig::new(
        |device, queue| vec![crown(device, queue, 21, 1.0), crown(device, queue, 77, 2.5)],
        scene,
    ) else {
        return;
    };
    let toward = Vec3::new(0.3, 0.9, 0.2).normalize();
    assert_eq!(rig.build(toward)[7], 1);
    assert_eq!(rig.build(toward)[7], 1, "an unchanged grid is kept");
    // Same count of casters, other rows: word 5 of the batch's caster counts.
    rig.queue
        .write_buffer(&rig.caster_counts, 20, bytemuck::bytes_of(&0x1234_5678u32));
    assert_eq!(rig.build(toward)[7], 2, "the casters moved rows");
    assert_eq!(rig.build(toward)[7], 2, "and the new grid is kept");
    // A static caster moved in place: word 6.
    rig.queue
        .write_buffer(&rig.caster_counts, 24, bytemuck::bytes_of(&1u32));
    assert_eq!(rig.build(toward)[7], 3, "a caster was moved");
}

/// Casters of one sparse atlas stacked on one spot, so their cells list far more than a lookup walks and a ray
/// under them marches many before it is stopped.
fn stack(impostors: &[Impostor]) -> Scene {
    let mut state = 5u32;
    let mut next = move || random(&mut state);
    let desc = &impostors[0].desc;
    let mut scene = Scene {
        instances: Vec::new(),
        representation: Vec::new(),
        expected: [0; 3],
    };
    for i in 0..3000u32 {
        let position = Vec3::new(next() * 2.0 - 1.0, next() * 40.0, next() * 2.0 - 1.0);
        let model = Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_y(next() * std::f32::consts::TAU),
            position,
        );
        let normal = Mat3::from_mat4(model).inverse().transpose();
        let mut data: GpuInstanceData = bytemuck::Zeroable::zeroed();
        data.model = model.to_cols_array();
        data.prev_model = data.model;
        for c in 0..3 {
            data.normal_mat[4 * c..4 * c + 3].copy_from_slice(&normal.col(c).to_array());
        }
        let centre = model.transform_point3(desc.center);
        data.bounds = [centre.x, centre.y, centre.z, desc.radius];
        data.flags = CASTS_SHADOW | IMPOSTOR | IMPOSTOR_READY;
        data.object_row = i;
        scene
            .representation
            .push(REPRESENTATION_IMPOSTOR | REPRESENTATION_IMPOSTOR_FIRST);
        scene.expected[0] += 1;
        scene.instances.push(data);
    }
    scene
}

/// A sun whose shadows are turned off throws none, traced ones included: no grid is built for it.
#[test]
fn a_sun_that_casts_no_shadows_builds_no_grid() {
    let Some((mut rig, _)) = Rig::new(
        |device, queue| vec![crown(device, queue, 21, 1.0), crown(device, queue, 77, 2.5)],
        scene,
    ) else {
        return;
    };
    let toward = Vec3::new(0.4, 0.8, 0.3).normalize();
    let traces = |rig: &mut Rig, casts: bool| {
        let mut row = helio_light_api::GpuLight::default();
        row.set_ray_traced_shadows(casts);
        rig.queue
            .write_buffer(&rig.light_list, 0, bytemuck::bytes_of(&row));
        rig.build(toward);
        let frame = read(&rig.device, &rig.queue, &rig.grid.frame);
        f32::from_bits(frame[3]) > 0.5
    };
    assert!(traces(&mut rig, true));
    assert!(!traces(&mut rig, false));
    assert!(traces(&mut rig, true));
}

#[test]
fn a_lookup_in_a_crowded_cell_does_bounded_work_and_counts_the_cut() {
    let Some((mut rig, scene)) = Rig::new(
        |device, queue| vec![leaves(device, queue, 21, 1.0, 24)],
        stack,
    ) else {
        return;
    };
    let toward = Vec3::new(0.05, 1.0, 0.03).normalize();
    let counts = rig.build(toward);
    assert_eq!(counts[2], scene.expected[0], "every caster is in the grid");
    assert!(
        counts[9] > traced::TRACED_MAX_REFS,
        "the stack's cell lists {} casters, no more than a lookup walks",
        counts[9]
    );
    // Under the stack, whose rays march its sparse crowns until the step budget, and above it in the same cells,
    // whose rays pass every caster by its depth along the sun: those walk the reference bound. Both are cut.
    let mut state = 17u32;
    let mut next = move || random(&mut state);
    let points: Vec<[f32; 4]> = (0..4096usize)
        .map(|i| {
            let y = if i % 2 == 0 { -2.0 } else { 120.0 };
            [next() * 2.0 - 1.0, y, next() * 2.0 - 1.0, 0.01]
        })
        .collect();
    let [grid, brute] = rig.trace(&points);
    let bound = traced::TRACED_PIXEL_STEPS + traced::TRACED_MARCH_STEPS;
    let most = grid.iter().map(|l| l.steps).max().unwrap_or(0);
    let unbounded = brute.iter().map(|l| l.steps).max().unwrap_or(0);
    let cut = grid.iter().filter(|l| l.cut).count();
    let listed = grid.iter().map(|l| l.references).max().unwrap_or(0);
    println!(
        "{cut} of {} cut, cells list {listed}, most steps {most} (every caster: {unbounded})",
        grid.len()
    );
    assert!(
        listed > traced::TRACED_MAX_REFS,
        "the receivers' cells list {listed}"
    );
    assert!(
        most <= bound,
        "a lookup took {most} steps, past its bound {bound}"
    );
    assert!(
        unbounded > bound,
        "every caster costs only {unbounded} steps: the stack does not test the bound"
    );
    assert!(cut > 0, "no lookup was cut");
    let spent = grid
        .iter()
        .zip(&points)
        .filter(|(l, p)| p[1] < 0.0 && l.steps >= traced::TRACED_PIXEL_STEPS && l.cut)
        .count();
    assert!(
        spent > 0,
        "no receiver under the stack reached the step budget (most {most})"
    );
    for (lookup, point) in grid.iter().zip(&points).filter(|(_, p)| p[1] > 0.0) {
        assert!(
            lookup.cut && lookup.mask == 0,
            "a receiver above every caster at {point:?}"
        );
    }
    for (lookup, every) in grid.iter().zip(&brute) {
        // A cut lookup still stops nothing the full walk would not.
        assert_eq!(lookup.mask & !every.mask, 0);
        // A ray wholly stopped misses nothing: it is not cut.
        if lookup.mask == 0xffff {
            assert!(!lookup.cut);
        }
    }
}

/// The coarse sun map against every caster: each texel's sun line, from the map
/// the GPU built over the grid, is what a march of every caster along the same
/// line with the same draws stops. It is built again only when its key moves.
#[test]
fn the_coarse_map_holds_what_every_caster_stops_of_its_sun_lines() {
    use helio_light_api::CoarseSunFrame;
    use helio_pass_impostor::traced::{CoarseSunBuilder, MapInputs, MapParams};
    const SIDE: u32 = 128;
    let Some((mut rig, scene)) = Rig::new(
        |device, queue| vec![crown(device, queue, 21, 1.0), crown(device, queue, 77, 2.5)],
        scene,
    ) else {
        return;
    };
    let counts = rig.build(Vec3::new(0.3, 0.9, 0.2).normalize());
    assert_eq!(counts[2], scene.expected[0]);

    let mut kit = CoarseSunBuilder::new(&rig.device);
    let (frame, map) = CoarseSunBuilder::outputs(&rig.device, SIDE);
    let atlas_views = rig.views.clone();
    let record = |rig: &Rig, kit: &mut CoarseSunBuilder, params: MapParams| {
        let mut encoder = rig.device.create_command_encoder(&Default::default());
        {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            let queue = &rig.queue;
            let matrices = kit.no_matrices().clone();
            let depths = |slot: u32| atlas_views.get(slot as usize).cloned();
            kit.record(
                &rig.device,
                &mut cmds,
                &|buffer, offset, data| queue.write_buffer(buffer, offset, data),
                &MapInputs {
                    camera: &rig.camera,
                    lights: &rig.light_list,
                    matrices: &matrices,
                    grid: &rig.grid,
                    instances: &rig.instances,
                    coordinate_spaces: &rig.spaces,
                    atlas_revision: 1,
                    depths: &depths,
                },
                params,
                &frame,
                &map,
            );
        }
        rig.queue.submit([encoder.finish()]);
    };
    let params = MapParams {
        side: SIDE,
        kept_cascades: 0,
        traced: 1,
        reach: 256.0,
    };
    let builds = |rig: &Rig, kit: &CoarseSunBuilder| read(&rig.device, &rig.queue, kit.state())[7];
    record(&rig, &mut kit, params);
    assert_eq!(builds(&rig, &kit), 1);
    record(&rig, &mut kit, params);
    assert_eq!(builds(&rig, &kit), 1, "an unchanged map is kept");

    let row: CoarseSunFrame =
        bytemuck::pod_read_unaligned(bytemuck::cast_slice(&read(&rig.device, &rig.queue, &frame)));
    assert!(row.toward[3] > 0.5, "the map holds the sun");
    let vec3 = |v: [f32; 4]| Vec3::new(v[0], v[1], v[2]);
    let (toward, u, v) = (vec3(row.toward), vec3(row.u), vec3(row.v));
    let texel = row.u[3];
    // The camera is at the origin: lines start 2048 m below it.
    let points: Vec<[f32; 4]> = (0..SIDE * SIDE)
        .map(|i| {
            let at = Vec2::new(row.window[0], row.window[1])
                + (Vec2::new((i % SIDE) as f32, (i / SIDE) as f32) + 0.5) * texel;
            let p = u * at.x + v * at.y - toward * 2048.0;
            [p.x, p.y, p.z, texel]
        })
        .collect();
    let every = rig.run(&rig.column, &points);
    let held: Vec<f32> =
        bytemuck::cast_slice::<u32, f32>(&read(&rig.device, &rig.queue, &map)).to_vec();
    let (mut stopped, mut differing) = (0u32, 0u32);
    for i in 0..(SIDE * SIDE) as usize {
        let (height, share) = (held[2 * i], held[2 * i + 1]);
        let wanted = every[4 * i].count_ones() as f32 / 16.0;
        stopped += u32::from(share > 0.0);
        // The points are the CPU's arithmetic of the shader's: an edge texel
        // may round the other way.
        if share != wanted
            || (share > 0.0 && (height - f32::from_bits(every[4 * i + 1])).abs() > 0.05)
        {
            differing += 1;
        }
    }
    println!("{stopped} texels stopped, {differing} differing");
    assert!(stopped > 200, "only {stopped} sun lines are stopped");
    assert!(differing <= SIDE * SIDE / 100, "{differing} texels differ");

    // Casters back in the faces: the map says nothing.
    record(
        &rig,
        &mut kit,
        MapParams {
            traced: 0,
            ..params
        },
    );
    let row: CoarseSunFrame =
        bytemuck::pod_read_unaligned(bytemuck::cast_slice(&read(&rig.device, &rig.queue, &frame)));
    assert_eq!(row.toward[3], 0.0);
}

/// Whether the ray from `from` towards `toward` meets any of the triangles.
fn blocked(triangles: &[Vec3], from: Vec3, toward: Vec3) -> bool {
    triangles.chunks_exact(3).any(|t| {
        let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
        let p = toward.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-9 {
            return false;
        }
        let s = from - t[0];
        let u = s.dot(p) / det;
        let q = s.cross(e1);
        let v = toward.dot(q) / det;
        u >= 0.0 && v >= 0.0 && u + v <= 1.0 && e2.dot(q) / det > 0.0
    })
}

/// The sun reaching the ground under an open crown, against the rays through
/// its triangles. Deciding at every layer of the crown's depth counts the
/// view's coverage, which is already the whole depth's, several times over: a
/// ray that crosses the whole box counts it once, with or without
/// `impostors.traced_coverage_once`, which is for receivers inside the crown.
#[test]
fn a_crown_lets_the_sun_through_to_the_ground_as_its_leaves_do() {
    const SEED: u32 = 5;
    const TALL: f32 = 1.0;
    const COUNT: usize = 300;
    let one = |impostors: &[Impostor]| {
        let desc = &impostors[0].desc;
        let mut data: GpuInstanceData = bytemuck::Zeroable::zeroed();
        data.model = Mat4::IDENTITY.to_cols_array();
        data.prev_model = data.model;
        for c in 0..3 {
            data.normal_mat[4 * c + c] = 1.0;
        }
        data.bounds = [desc.center.x, desc.center.y, desc.center.z, desc.radius];
        data.flags = CASTS_SHADOW | IMPOSTOR | IMPOSTOR_READY;
        Scene {
            instances: vec![data],
            representation: vec![REPRESENTATION_IMPOSTOR | REPRESENTATION_IMPOSTOR_FIRST],
            expected: [1, 0, 0],
        }
    };
    let Some((mut rig, _)) = Rig::new(|d, q| vec![leaves(d, q, SEED, TALL, COUNT)], one) else {
        return;
    };
    let toward = Vec3::new(0.3, 1.0, 0.2).normalize();
    rig.build(toward);

    let mut state = SEED;
    let triangles = leaf_triangles(&mut || random(&mut state) * 2.0 - 1.0, TALL, COUNT);
    // Ground receivers whose sun lines cross the middle of the crown.
    let centre = Vec3::new(0.0, TALL + 0.5, 0.0);
    let right = toward.cross(Vec3::Z).normalize();
    let up = right.cross(toward);
    let mut points = Vec::new();
    let mut through = 0.0;
    for y in 0..32 {
        for x in 0..32 {
            let across = |i: i32| (i as f32 + 0.5) / 32.0 * 1.4 - 0.7;
            let q = centre + right * across(x) + up * across(y);
            let p = q + toward * ((-0.5 - q.y) / toward.y);
            points.push([p.x, p.y, p.z, 0.005]);
            through += f32::from(u8::from(!blocked(&triangles, p, toward)));
        }
    }
    through /= points.len() as f32;

    let lit = |pipeline: &wgpu::ComputePipeline, points: &[[f32; 4]]| {
        let rows = rig.run(pipeline, points);
        let open: u32 = rows.chunks_exact(4).map(|r| 16 - r[0].count_ones()).sum();
        let steps: u32 = rows.chunks_exact(4).map(|r| r[3] >> 1).sum();
        (open as f32 / (16 * points.len()) as f32, steps)
    };
    let (ground, ground_steps) = lit(&rig.pipelines[1], &points);
    let (once, once_steps) = lit(&rig.brute_once, &points);
    eprintln!("sun through the crown: rays {through:.3}, traced {ground:.3}, set once {once:.3}");
    assert!(through > 0.1 && through < 0.8, "an open crown: {through}");
    assert_eq!(
        (ground, ground_steps),
        (once, once_steps),
        "from the ground"
    );
    assert!(
        (ground - through).abs() < 0.5 * through,
        "rays {through}, traced {ground}"
    );

    // From inside the crown only part of its depth is towards the sun: the
    // layers still shade, and the setting still takes them away.
    let inside: Vec<[f32; 4]> = (0..256)
        .map(|i| {
            let across = |i: u32| (i as f32 + 0.5) / 16.0 - 0.5;
            [across(i % 16), TALL, across(i / 16), 0.005]
        })
        .collect();
    let (layered, _) = lit(&rig.pipelines[1], &inside);
    let (counted_once, _) = lit(&rig.brute_once, &inside);
    assert!(layered < counted_once, "inside: {layered} {counted_once}");
}
