//! `IndirectDispatchPass` on a device against a CPU reference, over random
//! cameras and object places, most of them near the view's edges. Skipped
//! without an adapter.
//!
//! The reference shares nothing with the shader: it works in f64, in view
//! space, with the planes of the camera's field of view (not the ones read off
//! the matrix). An instance within `MARGIN` of a plane, or of the sub-pixel
//! limit, may go either way.

use std::sync::{Arc, Mutex};

use glam::{DMat4, DVec3, Mat4, Quat, Vec3};
use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Io, Port, PortDecl, Value};
use helio_core::{
    DescriptorContext, GpuCameraUniforms, PassContext, PassIo, PortReads, RenderGraph, RenderPass,
    Result as HelioResult,
};
use helio_mesh_api::{
    DrawIndexedIndirectArgs, GpuDrawCall, GpuInstanceData, INSTANCE_FLAG_ALWAYS_VISIBLE,
    INSTANCE_FLAG_CLASSIC_SUPPRESSED, IndirectDispatchArgs, OBJECT_BATCH, ObjectBatchFrameData,
};
use helio_pass_indirect_dispatch::{
    INDIRECT_DISPATCH, IndirectDispatchFrameData, IndirectDispatchPass,
};

#[path = "../../occlusion-cull/tests/support.rs"]
mod support;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;
const INSTANCES: usize = 4096;
const SPACES: usize = 4;
const TRIALS: u32 = 64;
/// Metres either side of a plane in which f32 and f64 may disagree.
const MARGIN: f64 = 5e-3;
/// The shader's sub-pixel limit: the radius in NDC under which an instance
/// does not keep its group.
const SUBPIXEL: f64 = 0.001;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.unit() * n as f32) as u32).min(n - 1)
    }
    fn direction(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            if (0.01..1.0).contains(&v.length_squared()) {
                return v.normalize();
            }
        }
    }
}

struct View {
    uniforms: GpuCameraUniforms,
    view: Mat4,
    tan_y: f32,
    aspect: f32,
    near: f32,
    /// The one content space the view is restricted to, as a portal's or a
    /// capture's may be.
    only: Option<usize>,
}

impl View {
    fn random(rng: &mut Rng) -> Self {
        let eye = Vec3::new(
            rng.range(-200.0, 200.0),
            rng.range(-50.0, 50.0),
            rng.range(-200.0, 200.0),
        );
        // Any direction, up included: the up vector is turned with it.
        let turn = Quat::from_axis_angle(rng.direction(), rng.range(0.0, std::f32::consts::TAU));
        let view = glam::camera::rh::view::look_to_mat4(eye, turn * Vec3::NEG_Z, turn * Vec3::Y);
        let fov = rng.range(20f32, 120f32).to_radians();
        let aspect = rng.range(0.4, 3.5);
        let near = rng.range(0.01, 2.0);
        let proj = helio_core::depth::perspective(fov, aspect, near);
        Self {
            uniforms: GpuCameraUniforms::new(
                view,
                proj,
                eye,
                near,
                1000.0,
                0,
                [0.0; 2],
                proj * view,
            ),
            view,
            tan_y: (fov * 0.5).tan(),
            aspect,
            near,
            only: None,
        }
    }

    /// A world point at, inside or around the frustum's sides at a random depth.
    fn place(&self, rng: &mut Rng) -> Vec3 {
        let depth = match rng.below(8) {
            0 => rng.range(-20.0, self.near * 2.0),
            1 => rng.range(100.0, 500.0),
            _ => rng.range(self.near, 60.0),
        };
        let half_y = depth.abs() * self.tan_y;
        let half_x = half_y * self.aspect;
        let side = |rng: &mut Rng| match rng.below(3) {
            // On an edge.
            0 => (if rng.below(2) == 0 { -1.0 } else { 1.0 }) * rng.range(0.9, 1.1),
            _ => rng.range(-1.8, 1.8),
        };
        let p = Vec3::new(side(rng) * half_x, side(rng) * half_y, -depth);
        self.view.inverse().transform_point3(p)
    }

    /// The five planes in view space, inward unit normal and offset.
    fn planes(&self) -> [(DVec3, f64); 5] {
        let y = f64::from(self.tan_y);
        let x = y * f64::from(self.aspect);
        let n = |a: f64, b: f64, c: f64| (DVec3::new(a, b, c).normalize(), 0.0);
        [
            n(1.0, 0.0, -x),
            n(-1.0, 0.0, -x),
            n(0.0, 1.0, -y),
            n(0.0, -1.0, -y),
            (DVec3::NEG_Z, -f64::from(self.near)),
        ]
    }
}

/// What a frame culls: the groups and their instances, and the spaces they are in.
struct Batch {
    draws: Vec<GpuDrawCall>,
    instances: Vec<GpuInstanceData>,
    aabbs: Vec<[f32; 8]>,
    spaces: [Mat4; SPACES],
}

impl Batch {
    fn random(rng: &mut Rng, view: &View) -> Self {
        // Slot 0 is the frame itself; the others turn, move and scale.
        let spaces: [Mat4; SPACES] = std::array::from_fn(|i| {
            if i == 0 {
                return Mat4::IDENTITY;
            }
            let turn = Quat::from_axis_angle(rng.direction(), rng.range(0.0, 6.0));
            Mat4::from_scale_rotation_translation(
                Vec3::splat(rng.range(0.5, 2.0)),
                turn,
                Vec3::new(
                    rng.range(-30.0, 30.0),
                    rng.range(-30.0, 30.0),
                    rng.range(-30.0, 30.0),
                ),
            )
        });
        let mut batch = Self {
            draws: Vec::new(),
            instances: Vec::new(),
            aabbs: Vec::new(),
            spaces,
        };
        while batch.instances.len() < INSTANCES {
            // Small groups mostly, some past one workgroup's 64 lanes.
            let count = match rng.below(10) {
                0 => 65 + rng.below(200),
                1..=4 => 1,
                _ => 1 + rng.below(8),
            }
            .min((INSTANCES - batch.instances.len()) as u32);
            let tiny = rng.below(8) == 0;
            batch.draws.push(GpuDrawCall {
                index_count: 3 + batch.draws.len() as u32,
                first_index: rng.below(1000),
                vertex_offset: rng.below(1000) as i32 - 500,
                first_instance: batch.instances.len() as u32,
                instance_count: count,
            });
            for _ in 0..count {
                batch.instance(rng, view, tiny);
            }
        }
        batch
    }

    fn instance(&mut self, rng: &mut Rng, view: &View, tiny: bool) {
        let space = if rng.below(4) == 0 {
            1 + rng.below(SPACES as u32 - 1) as usize
        } else {
            0
        };
        let radius = if tiny {
            rng.range(1e-5, 5e-3)
        } else {
            // 2 cm to 40 m, evenly by magnitude.
            0.02 * 2000f32.powf(rng.unit())
        };
        let to_space = self.spaces[space].inverse();
        let scale = self.spaces[space].x_axis.truncate().length();
        let center = to_space.transform_point3(view.place(rng));
        let radius = radius / scale;
        let mut flags = (space as u32) << 8;
        match rng.below(32) {
            0 => flags |= INSTANCE_FLAG_ALWAYS_VISIBLE,
            1 => flags |= INSTANCE_FLAG_CLASSIC_SUPPRESSED,
            _ => {}
        }
        // One in sixteen has no box: its sphere is tested.
        let reach = if rng.below(16) == 0 { 0.0 } else { radius };
        let (lo, hi) = (center - reach, center + reach);
        self.aabbs
            .push([lo.x, lo.y, lo.z, 0.0, hi.x, hi.y, hi.z, 0.0]);
        let mut instance: GpuInstanceData = bytemuck::Zeroable::zeroed();
        instance.model = Mat4::from_translation(center).to_cols_array();
        instance.bounds = [center.x, center.y, center.z, radius];
        instance.flags = flags;
        self.instances.push(instance);
    }

    /// Whether the view sees instance `i`, every plane moved out by `slack`.
    fn seen(&self, view: &View, i: usize, slack: f64) -> bool {
        let inst = &self.instances[i];
        if inst.flags & INSTANCE_FLAG_CLASSIC_SUPPRESSED != 0 {
            return false;
        }
        let space = ((inst.flags >> 8) & 0xff) as usize;
        if view.only.is_some_and(|only| only != space) {
            return false;
        }
        if inst.flags & INSTANCE_FLAG_ALWAYS_VISIBLE != 0 {
            return true;
        }
        let world = self.spaces[space].as_dmat4();
        let eye = view.view.as_dmat4();
        let b = self.aabbs[i];
        let (lo, hi) = (
            Vec3::new(b[0], b[1], b[2]).as_dvec3(),
            Vec3::new(b[4], b[5], b[6]).as_dvec3(),
        );
        if lo == hi {
            let (center, radius) = self.sphere(i);
            let p = eye.transform_point3(center);
            return view
                .planes()
                .iter()
                .all(|(n, d)| n.dot(p) + d + radius >= -slack);
        }
        let (mut lo, mut hi) = (lo, hi);
        if space != 0 {
            (lo, hi) = bounds_of(world, lo, hi);
        }
        view.planes().iter().all(|(n, d)| {
            (0..8).any(|k| n.dot(eye.transform_point3(corner(lo, hi, k))) + d >= -slack)
        })
    }

    /// The bounding sphere in the frame.
    fn sphere(&self, i: usize) -> (DVec3, f64) {
        let inst = &self.instances[i];
        let world = self.spaces[((inst.flags >> 8) & 0xff) as usize].as_dmat4();
        let [x, y, z, r] = inst.bounds;
        let scale = [world.x_axis, world.y_axis, world.z_axis]
            .map(|a| a.truncate().length())
            .into_iter()
            .fold(0.0, f64::max);
        (
            world.transform_point3(Vec3::new(x, y, z).as_dvec3()),
            f64::from(r) * scale,
        )
    }

    /// Whether instance `i` keeps its group from being dropped as sub-pixel:
    /// `lean` above 1 asks "surely", under 1 "possibly".
    fn over_a_pixel(&self, view: &View, i: usize, lean: f64) -> bool {
        if self.instances[i].flags & INSTANCE_FLAG_ALWAYS_VISIBLE != 0 {
            return true;
        }
        let (center, radius) = self.sphere(i);
        let w = -view.view.as_dmat4().transform_point3(center).z;
        let behind = if lean > 1.0 { -MARGIN } else { MARGIN };
        w <= behind || radius / f64::from(view.tan_y) / w.abs() >= SUBPIXEL * lean
    }
}

fn corner(lo: DVec3, hi: DVec3, k: u32) -> DVec3 {
    DVec3::new(
        if k & 1 == 0 { lo.x } else { hi.x },
        if k & 2 == 0 { lo.y } else { hi.y },
        if k & 4 == 0 { lo.z } else { hi.z },
    )
}

fn bounds_of(m: DMat4, lo: DVec3, hi: DVec3) -> (DVec3, DVec3) {
    (0..8)
        .map(|k| m.transform_point3(corner(lo, hi, k)))
        .fold((DVec3::MAX, DVec3::MIN), |(a, b), p| (a.min(p), b.max(p)))
}

/// Publishes the batch in place of `ObjectBatchPass`.
struct Source {
    decls: Vec<PortDecl>,
    port: Port<Value<ObjectBatchFrameData>>,
    batch: ObjectBatchFrameData,
}

impl RenderPass for Source {
    fn name(&self) -> &'static str {
        "Source"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.port, self.batch.clone());
    }
    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

/// Keeps what the cull published.
struct Sink {
    decls: Vec<PortDecl>,
    port: Port<Value<IndirectDispatchFrameData>>,
    out: Arc<Mutex<Option<IndirectDispatchFrameData>>>,
}

impl RenderPass for Sink {
    fn name(&self) -> &'static str {
        "Sink"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        *self.out.lock().unwrap() = Some(IndirectDispatchFrameData::clone(&ctx.value(self.port)));
        Ok(())
    }
}

fn read<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Vec<T> {
    let copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, buffer.size());
    queue.submit([encoder.finish()]);
    copy.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = bytemuck::pod_collect_to_vec(&copy.slice(..).get_mapped_range().unwrap());
    data
}

fn buffer(device: &wgpu::Device, size: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[test]
fn frustum_cull_matches_the_cpu_reference_over_random_views_and_places() {
    let Some((device, queue)) =
        pollster::block_on(support::request_test_device("IndirectDispatch cull"))
    else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: indirect-dispatch cull");
        return;
    };
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let storage = wgpu::BufferUsages::STORAGE;
    let instances = buffer(&device, INSTANCES * size_of::<GpuInstanceData>(), storage);
    let aabbs = buffer(&device, INSTANCES * 32, storage);
    let draws = buffer(&device, INSTANCES * size_of::<GpuDrawCall>(), storage);
    let spaces = buffer(&device, SPACES * 64, storage);
    let dispatch = buffer(&device, 12, wgpu::BufferUsages::INDIRECT);
    let unused = draws.clone();
    let batch = ObjectBatchFrameData {
        instances: instances.clone(),
        aabbs: aabbs.clone(),
        draw_calls: draws.clone(),
        indirect: unused.clone(),
        group_capacity: INSTANCES as u32,
        group_dispatch: IndirectDispatchArgs {
            buffer: dispatch.clone(),
            offset: 0,
        },
        readback_draw_count: 0,
        readback_instance_count: 0,
        opaque_ranges: Arc::from([]),
        transparent_ranges: Arc::from([]),
        forward_ranges: Arc::from([]),
        opaque_ranges_gpu: unused.clone(),
        transparent_ranges_gpu: unused.clone(),
        forward_ranges_gpu: unused.clone(),
        range_counts_gpu: unused.clone(),
        draw_counts_gpu: unused.clone(),
        range_slot_capacity: 0,
        shadow_static_indirect: unused.clone(),
        readback_shadow_static_draw_count: 0,
        shadow_movable_indirect: unused.clone(),
        readback_shadow_movable_draw_count: 0,
        shadow_transmissive_indirect: unused.clone(),
        readback_shadow_transmissive_draw_count: 0,
        shadow_static_generation: 0,
        draw_counts: None,
    };

    let mut io = Io::with_params(Vec::new());
    let port = io.publish("object_batch", OBJECT_BATCH);
    let source = Source {
        decls: io.into_ports(),
        port,
        batch,
    };
    let mut io = Io::with_params(Vec::new());
    let port = io.read("indirect_dispatch", INDIRECT_DISPATCH);
    let out = Arc::new(Mutex::new(None));
    let sink = Sink {
        decls: io.into_ports(),
        port,
        out: out.clone(),
    };
    let stats = helio_core::FrameStats::new(&device);
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(source));
    graph.add_pass(Box::new(IndirectDispatchPass::new(&device, &stats)));
    graph.add_pass(Box::new(sink));
    graph.lock(WIDTH, HEIGHT);
    let column = graph.host(COORDINATE_SPACES).expect("the cull reads them");
    graph.set_buffer(column, &spaces);
    let (target, depth) = support::frame_views(&device, WIDTH, HEIGHT);
    let mut scene = support::TestSceneInput::new(device.clone(), queue.clone());

    let mut rng = Rng(0x5eed_0003);
    // Totals: instances that must be drawn, must not, may either way; groups drawn in part, dropped as sub-pixel.
    let (mut inside, mut outside, mut either, mut partial, mut subpixel) = (0, 0, 0, 0, 0);
    for trial in 0..TRIALS {
        let mut view = View::random(&mut rng);
        // One view in four is of one content space (`view_info.w`: it plus one).
        if trial % 4 == 3 {
            let only = rng.below(SPACES as u32);
            view.only = Some(only as usize);
            view.uniforms.view_info[3] = only + 1;
        }
        let batch = Batch::random(&mut rng, &view);
        scene.set_camera(view.uniforms);
        queue.write_buffer(&instances, 0, bytemuck::cast_slice(&batch.instances));
        queue.write_buffer(&aabbs, 0, bytemuck::cast_slice(&batch.aabbs));
        queue.write_buffer(&draws, 0, bytemuck::cast_slice(&batch.draws));
        queue.write_buffer(&spaces, 0, bytemuck::cast_slice(&batch.spaces));
        let groups = batch.draws.len() as u32;
        queue.write_buffer(&dispatch, 0, bytemuck::cast_slice(&[groups, 1, 1]));
        graph
            .execute(&scene, &target, &depth)
            .expect("a frame must execute");
        let culled = out.lock().unwrap().take().expect("the cull published");
        let indirect: Vec<DrawIndexedIndirectArgs> = read(&device, &queue, &culled.indirect);
        let compacted: Vec<u32> = read(&device, &queue, &culled.compacted_indices);

        for (g, (draw, args)) in batch.draws.iter().zip(&indirect).enumerate() {
            let at = format!("trial {trial}, group {g}");
            assert_eq!(
                (
                    args.index_count,
                    args.first_index,
                    args.base_vertex,
                    args.first_instance
                ),
                (
                    draw.index_count,
                    draw.first_index,
                    draw.vertex_offset,
                    draw.first_instance
                ),
                "{at}"
            );
            let slots = draw.first_instance..draw.first_instance + draw.instance_count;
            let must: Vec<u32> = slots
                .clone()
                .filter(|&i| batch.seen(&view, i as usize, -MARGIN))
                .collect();
            let may: Vec<u32> = slots
                .clone()
                .filter(|&i| batch.seen(&view, i as usize, MARGIN))
                .collect();
            inside += must.len();
            either += may.len() - must.len();
            outside += draw.instance_count as usize - may.len();

            if args.instance_count == 0 {
                let lost: Vec<u32> = must
                    .iter()
                    .copied()
                    .filter(|&i| batch.over_a_pixel(&view, i as usize, 1.001))
                    .collect();
                assert!(
                    lost.is_empty(),
                    "{at}: visible instances {lost:?} are not drawn"
                );
                subpixel += usize::from(!must.is_empty());
                continue;
            }
            let first = draw.first_instance as usize;
            let mut drawn = compacted[first..first + args.instance_count as usize].to_vec();
            drawn.sort_unstable();
            assert!(drawn.windows(2).all(|w| w[0] != w[1]), "{at}: drawn twice");
            for i in &must {
                assert!(
                    drawn.binary_search(i).is_ok(),
                    "{at}: visible instance {i} is not drawn"
                );
            }
            for i in &drawn {
                assert!(
                    may.contains(i),
                    "{at}: instance {i} is drawn from outside the view"
                );
            }
            assert!(
                drawn
                    .iter()
                    .any(|&i| batch.over_a_pixel(&view, i as usize, 0.999)),
                "{at}: a group under a pixel is drawn"
            );
            partial += usize::from((args.instance_count) < draw.instance_count);
        }
    }
    eprintln!(
        "{inside} inside, {outside} outside, {either} on a plane; {partial} groups in part, {subpixel} sub-pixel"
    );
    assert!(inside > 10_000 && outside > 10_000, "both sides are tried");
    assert!(either * 100 < inside, "the margin decides too much");
    assert!(partial > 100 && subpixel > 10, "both paths are tried");
}
