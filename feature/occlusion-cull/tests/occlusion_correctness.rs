//! End-to-end correctness test for the Hi-Z occlusion algorithm itself:
//! runs the REAL `HiZBuildPass` -> `OcclusionCullPass` pipeline (exactly the
//! production pass pair, wired through a real `RenderGraph`) against a
//! synthetic scene with a known-correct answer, instead of only trusting
//! visual inspection of `indoor_cathedral`.
//!
//! Scene: a single, uniform depth value is cleared into the depth buffer,
//! standing in for a flat wall spanning the whole screen at a known distance
//! from the camera (`WALL_DIST`). Three instances, all dead-center on
//! screen (so all three share the wall's footprint):
//!   - `front`  -- well in front of the wall  -> must stay visible.
//!   - `behind` -- well behind the wall        -> must be culled.
//!   - `always_visible` -- behind the wall too, but flagged
//!     `INSTANCE_FLAG_ALWAYS_VISIBLE` -> must stay visible (flag override).
//!
//! A uniform depth value makes every Hi-Z mip level read back the same
//! number regardless of which one `pick_mip` selects, so this test is
//! insensitive to mip-selection details and isolates exactly the thing
//! that actually needs pinning down: the near/far comparison direction in
//! `instance_hiz_occluded`, the `ALWAYS_VISIBLE` bypass, and the real
//! resource wiring between the two passes (bind groups, `hiz_warmed_up`
//! gating, `coordinate_spaces`/`object_batch`/`indirect_dispatch`
//! contracts). Reads the result back from `indirect`'s `instance_count`
//! field per draw slot -- the documented "occluded draws get
//! instance_count=0" signal `OcclusionCullPass` mutates in place.

use std::sync::Arc;

use glam::{DVec3, Mat4, Quat, Vec3};
use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Io, Port, PortDecl, Value};
use helio_core::{
    DescriptorContext, PassContext, PassIo, RenderGraph, RenderPass, Result as HelioResult,
};
use helio_mesh_api::{
    DrawIndexedIndirectArgs, GpuDrawCall, GpuInstanceData, INSTANCE_FLAG_ALWAYS_VISIBLE,
};
use helio_mesh_api::{IndirectDispatchArgs, ObjectBatchFrameData, OBJECT_BATCH};
use helio_pass_hiz::HiZBuildPass;
use helio_pass_indirect_dispatch::{IndirectDispatchFrameData, INDIRECT_DISPATCH};
use helio_pass_occlusion_cull::OcclusionCullPass;
use wgpu::util::DeviceExt;

mod support;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const WALL_DIST: f32 = 5.0;
const FRONT_DIST: f32 = 2.0;
const BEHIND_DIST: f32 = 10.0;
const RADIUS: f32 = 0.3;

/// Publishes a hand-built object batch and dispatch every frame, standing in
/// for `ObjectBatchPass`/`IndirectDispatchPass` so this test can drive
/// `HiZBuildPass`/`OcclusionCullPass` without SceneDB. The depth is the one the
/// test gives the graph, the coordinate spaces the host column.
struct SceneInjectorPass {
    decls: Vec<PortDecl>,
    batch_port: Port<Value<ObjectBatchFrameData>>,
    dispatch_port: Port<Value<IndirectDispatchFrameData>>,
    batch: ObjectBatchFrameData,
    dispatch: IndirectDispatchFrameData,
}

impl RenderPass for SceneInjectorPass {
    fn name(&self) -> &'static str {
        "SceneInjector"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.batch_port, self.batch.clone());
        ports.publish(self.dispatch_port, self.dispatch.clone());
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

/// NDC depth (WGPU's [0,1] range) of a point `dist` units in front of a
/// camera at the world origin looking down -Z, under `view_proj`.
fn ndc_depth_at_distance(view_proj: Mat4, dist: f32) -> f32 {
    let clip = view_proj * Vec3::new(0.0, 0.0, -dist).extend(1.0);
    clip.z / clip.w
}

fn make_instance(center_z: f32, flags: u32) -> GpuInstanceData {
    let model = Mat4::from_translation(Vec3::new(0.0, 0.0, center_z));
    GpuInstanceData {
        model: model.to_cols_array(),
        normal_mat: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0,
        ],
        bounds: [0.0, 0.0, center_z, RADIUS],
        prev_model: model.to_cols_array(),
        mesh_id: 0,
        material_id: 0,
        flags,
        object_row: 0,
    }
}

fn draw_call(slot: u32) -> GpuDrawCall {
    GpuDrawCall {
        index_count: 3,
        first_index: 0,
        vertex_offset: 0,
        first_instance: slot,
        instance_count: 1,
    }
}

fn indirect_args(slot: u32) -> DrawIndexedIndirectArgs {
    DrawIndexedIndirectArgs {
        index_count: 3,
        instance_count: 1, // frustum-stage survivor count, as IndirectDispatchPass would leave it
        first_index: 0,
        base_vertex: 0,
        first_instance: slot,
    }
}

/// Blocking readback of a whole buffer's contents as `u32`s.
fn read_buffer_u32(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let size = buffer.size();
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Test Readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Test Readback Encoder"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).expect("send map result");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll readback");
    receiver
        .recv()
        .expect("receive map result")
        .expect("readback buffer must map");
    let mapped = slice
        .get_mapped_range()
        .expect("read mapped readback bytes");
    let data: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    readback.unmap();
    data
}

/// What a frame draws from: the instances, one draw each, and a depth the size of the screen. Its graph is
/// the production pass pair, the pyramid's build and the cull.
struct Rig {
    queue: Arc<wgpu::Queue>,
    device: Arc<wgpu::Device>,
    scene_input: support::TestSceneInput,
    graph: RenderGraph,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
    indirect: Vec<DrawIndexedIndirectArgs>,
    indirect_buf: Arc<wgpu::Buffer>,
}

impl Rig {
    /// The depth is `wall_depth` everywhere but at the pixels `gaps` (x, y, width, height), which are as far
    /// as can be.
    fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        [width, height]: [u32; 2],
        camera: helio_core::GpuCameraUniforms,
        instances: &[GpuInstanceData],
        wall_depth: f32,
        gaps: &[[u32; 4]],
    ) -> Self {
        let mut scene_input = support::TestSceneInput::new(Arc::clone(&device), Arc::clone(&queue));
        scene_input.set_camera(camera);
        let count = instances.len() as u32;
        let draw_calls: Vec<_> = (0..count).map(draw_call).collect();
        let indirect: Vec<_> = (0..count).map(indirect_args).collect();
        let compacted_indices: Vec<u32> = (0..count).collect();
        let identity = Mat4::IDENTITY.to_cols_array();
        let instances_buf = Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Test Instances"),
                contents: bytemuck::cast_slice(instances),
                usage: wgpu::BufferUsages::STORAGE,
            },
        ));
        let draw_calls_buf = Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Test Draw Calls"),
                contents: bytemuck::cast_slice(&draw_calls),
                usage: wgpu::BufferUsages::STORAGE,
            },
        ));
        let indirect_buf = Arc::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Test Indirect"),
                contents: bytemuck::cast_slice(&indirect),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }),
        );
        let compacted_indices_buf = Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Test Compacted Indices"),
                contents: bytemuck::cast_slice(&compacted_indices),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        ));
        let coordinate_spaces_buf = Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Test Coordinate Spaces"),
                contents: bytemuck::bytes_of(&identity),
                usage: wgpu::BufferUsages::STORAGE,
            },
        ));
        let depth_texture = Arc::new(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Test Depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        }));
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Seed Wall Depth"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Seed Wall Depth Clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wall_depth),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !gaps.is_empty() {
                pass.set_pipeline(&far_pipeline(&device));
                for &[x, y, w, h] in gaps {
                    pass.set_scissor_rect(x, y, w, h);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        queue.submit(Some(encoder.finish()));

        let group_dispatch = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Test Group Dispatch"),
            contents: bytemuck::cast_slice(&[count, 1, 1]),
            usage: wgpu::BufferUsages::INDIRECT,
        });
        let unused = (*indirect_buf).clone();
        let batch = ObjectBatchFrameData {
            instances: (*instances_buf).clone(),
            // Unused by OcclusionCullPass; any valid buffer satisfies the type.
            aabbs: (*instances_buf).clone(),
            draw_calls: (*draw_calls_buf).clone(),
            indirect: unused.clone(),
            group_capacity: count,
            group_dispatch: IndirectDispatchArgs {
                buffer: group_dispatch,
                offset: 0,
            },
            readback_draw_count: count,
            readback_instance_count: count,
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
            structure_changed: false,
        };
        let mut io = Io::with_params(Vec::new());
        let batch_port = io.publish("object_batch", OBJECT_BATCH);
        let dispatch_port = io.publish("indirect_dispatch", INDIRECT_DISPATCH);
        let injector = SceneInjectorPass {
            decls: io.into_ports(),
            batch_port,
            dispatch_port,
            batch,
            dispatch: IndirectDispatchFrameData {
                indirect: unused,
                compacted_indices: (*compacted_indices_buf).clone(),
            },
        };

        let hiz_pass = HiZBuildPass::new(&device, &queue, width, height);
        let stats = helio_core::FrameStats::new(&device);
        let occlusion_pass = OcclusionCullPass::new(&device, width, height, &stats);

        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(injector));
        graph.add_pass(Box::new(hiz_pass));
        graph.add_pass(Box::new(occlusion_pass));
        graph.lock(width, height);
        let spaces = graph.host(COORDINATE_SPACES).expect("the cull reads them");
        graph.set_buffer(spaces, &coordinate_spaces_buf);

        let (target, _) = support::frame_views(&device, width, height);
        Self {
            queue,
            device,
            scene_input,
            graph,
            target,
            depth: depth_view,
            indirect,
            indirect_buf,
        }
    }

    /// Runs a frame on every instance and says which are left.
    fn frame(&mut self) -> Vec<bool> {
        self.queue
            .write_buffer(&self.indirect_buf, 0, bytemuck::cast_slice(&self.indirect));
        self.graph
            .execute(&self.scene_input, &self.target, &self.depth)
            .expect("a frame must execute");
        // The instance count is the second of a draw's five words.
        let words = read_buffer_u32(&self.device, &self.queue, &self.indirect_buf);
        words
            .as_chunks::<5>()
            .0
            .iter()
            .map(|draw| draw[1] != 0)
            .collect()
    }
}

/// Draws the farthest depth over everything the scissor leaves.
fn far_pipeline(device: &wgpu::Device) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Test Gap"),
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
            }"
            .into(),
        ),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Test Gap"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

/// A camera at the origin looking down -Z.
fn camera([width, height]: [u32; 2]) -> (Mat4, helio_core::GpuCameraUniforms) {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
    let aspect = width as f32 / height as f32;
    let proj = helio_core::depth::perspective(60f32.to_radians(), aspect, 0.1);
    let view_proj = proj * view;
    let uniforms = helio_core::GpuCameraUniforms::new(
        view,
        proj,
        Vec3::ZERO,
        0.1,
        1000.0,
        0,
        [0.0, 0.0],
        view_proj,
    );
    (view_proj, uniforms)
}

/// The test's device, or none with the marker the runs look for.
async fn test_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let found = support::request_test_device("OcclusionCull Correctness").await;
    if found.is_none() {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: occlusion-cull correctness");
    }
    found.map(|(device, queue)| (Arc::new(device), Arc::new(queue)))
}

#[test]
fn front_object_survives_behind_object_culled_always_visible_overrides() {
    pollster::block_on(async {
        let Some((device, queue)) = test_device().await else {
            return;
        };
        let (view_proj, camera) = camera([WIDTH, HEIGHT]);
        // One draw each, all dead-center on screen but the last: `front` (closer than the wall), `behind`
        // (farther than the wall), `always_visible` (farther too, but flag-exempt).
        let mut off_axis = make_instance(-5.21, 0);
        off_axis.bounds = [3.9, 0.0, -5.21, 0.25];
        let instances = [
            make_instance(-FRONT_DIST, 0),
            make_instance(-BEHIND_DIST, 0),
            make_instance(-BEHIND_DIST, INSTANCE_FLAG_ALWAYS_VISIBLE),
            off_axis,
        ];
        let wall_depth = ndc_depth_at_distance(view_proj, WALL_DIST);
        assert!(
            (0.0..=1.0).contains(&wall_depth),
            "test setup bug: wall NDC depth {wall_depth} must be inside [0,1]"
        );
        let mut rig = Rig::new(
            device,
            queue,
            [WIDTH, HEIGHT],
            camera,
            &instances,
            wall_depth,
            &[],
        );
        // Frame 1 passes everything through: no pyramid yet. Frame 2 is a real test, against the pyramid
        // built from the wall's depth, which is the same in every frame.
        rig.frame();
        let left = rig.frame();
        assert!(left[0], "an object in front of the wall must stay visible");
        assert!(!left[1], "an object behind the wall must be culled");
        assert!(
            left[2],
            "an ALWAYS_VISIBLE object behind the wall must stay visible"
        );
        assert!(
            left[3],
            "an off-axis sphere reaches through the front of the wall: the point nearest the eye must not cull it"
        );
        // A camera-generation change invalidates old depth.
        rig.scene_input.set_camera(camera);
        assert!(
            rig.frame()[1],
            "changed camera must not reject against stale history"
        );
        for _ in 0..8 {
            let left = rig.frame();
            assert!(!left[1], "stable camera resumes occlusion");
            assert!(
                left[3],
                "off-axis visible sphere must not alternate visibility"
            );
        }
    });
}

/// The wall has a gap one pixel wide, and spheres stand behind it all over the screen. One that shows through
/// the gap must stay, wherever the gap is and whatever the screen's size: a level's last texel also covers the
/// odd rest of the one below, so on an odd-sized screen a lookup by share of the screen reads the texel beside
/// the gap's.
#[test]
fn a_gap_of_one_pixel_keeps_what_shows_through_it() {
    const DIST: f32 = 10.0;
    pollster::block_on(async {
        let Some((device, queue)) = test_device().await else {
            return;
        };
        for screen in [[95, 79], [64, 48]] {
            let [width, height] = screen.map(|side| side as f32);
            let (view_proj, camera) = camera(screen);
            // What a pixel is wide at the spheres.
            let pixel = 2.0 * DIST * 30f32.to_radians().tan() / height;
            let mut spheres = Vec::new();
            for radius in [1.0, 2.5, 6.0] {
                for along in 0..screen[0].max(screen[1]) {
                    // Across the screen in both directions, near its top and its left edge.
                    let along = along as f32 + 0.5;
                    spheres.push(([along, height * 0.12], radius));
                    spheres.push(([width * 0.12, along], radius));
                }
            }
            spheres.retain(|([x, y], _)| *x < width && *y < height);
            let instances: Vec<_> = spheres
                .iter()
                .map(|&([x, y], radius)| {
                    let mut instance = make_instance(-DIST, 0);
                    instance.bounds = [
                        (x - width * 0.5) * pixel,
                        (height * 0.5 - y) * pixel,
                        -DIST,
                        radius * pixel,
                    ];
                    instance
                })
                .collect();
            for share in [0.3, 0.55, 0.77, 0.9] {
                let gap = [share * width, share * height].map(|at| at as u32);
                let mut rig = Rig::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    screen,
                    camera,
                    &instances,
                    ndc_depth_at_distance(view_proj, WALL_DIST),
                    &[[gap[0], 0, 1, screen[1]], [0, gap[1], screen[0], 1]],
                );
                rig.frame();
                let left = rig.frame();
                for (&(at, radius), &left) in spheres.iter().zip(&left) {
                    let shows = (0..2).any(|axis| {
                        let middle = gap[axis] as f32 + 0.5;
                        (at[axis] - middle).abs() < radius
                    });
                    assert!(
                        left || !shows,
                        "{screen:?}: a sphere at {at:?}, {radius} pixels wide each way, shows through the gap at {gap:?}"
                    );
                }
                let hidden = left.iter().filter(|left| !**left).count();
                assert!(
                    hidden * 10 > left.len(),
                    "{screen:?}: only {hidden} of {} are hidden with the gap at {gap:?}",
                    left.len()
                );
            }
        }
    });
}

/// Spheres of all sizes across the view's edges and its near plane, seen by cameras turned any way, before
/// and behind a wall with holes. One that shows anywhere must stay: a point of it is on screen, past the near
/// plane and nearer than the depth of its pixel. The points are projected in f64, not by the cull's rectangle.
#[test]
fn a_sphere_across_the_views_edge_or_near_plane_stays_when_it_shows() {
    const SPHERES: usize = 1024;
    const POINTS: usize = 256;
    const TRIALS: usize = 12;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    pollster::block_on(async {
        let Some((device, queue)) = test_device().await else {
            return;
        };
        // Points spread evenly over a unit sphere.
        let points: Vec<DVec3> = (0..POINTS)
            .map(|k| {
                let y = 1.0 - (2.0 * k as f64 + 1.0) / POINTS as f64;
                let (sin, cos) = (k as f64 * 2.399_963_229_728_653).sin_cos();
                let r = (1.0 - y * y).sqrt();
                DVec3::new(r * cos, y, r * sin)
            })
            .collect();
        let (mut hidden, mut at_edge, mut at_near) = (0, 0, 0);
        for trial in 0..TRIALS {
            let [width, height] = [[95, 79], [64, 48], [131, 37]][trial % 3];
            let mut range = |lo: f32, hi: f32| lo + (hi - lo) * unit();
            let turn = Quat::from_euler(
                glam::EulerRot::YXZ,
                range(-3.0, 3.0),
                range(-1.5, 1.5),
                range(-3.0, 3.0),
            );
            let eye = Vec3::new(range(-50.0, 50.0), range(-50.0, 50.0), range(-50.0, 50.0));
            let view =
                glam::camera::rh::view::look_to_mat4(eye, turn * Vec3::NEG_Z, turn * Vec3::Y);
            let near = range(0.02, 0.5);
            let tan_y = range(0.3, 1.2);
            let aspect = width as f32 / height as f32;
            let proj = helio_core::depth::perspective(2.0 * tan_y.atan(), aspect, near);
            let camera = helio_core::GpuCameraUniforms::new(
                view,
                proj,
                eye,
                near,
                1000.0,
                0,
                [0.0; 2],
                proj * view,
            );
            let to_world = view.inverse();
            let instances: Vec<_> = (0..SPHERES)
                .map(|i| {
                    // One in three around the near plane, the others from it to 40 m, over an edge mostly.
                    let depth = if i % 3 == 0 {
                        near * range(0.2, 3.0)
                    } else {
                        near + 40.0 * range(0.0, 1.0).powi(2)
                    };
                    let mut at = [range(-1.0, 1.0), range(-1.0, 1.0)];
                    if i % 4 != 0 {
                        at[i % 2] = range(0.85, 1.15) * at[i % 2].signum();
                    }
                    let place = Vec3::new(at[0] * tan_y * aspect, at[1] * tan_y, -1.0) * depth;
                    let mut instance = make_instance(0.0, 0);
                    instance.bounds = to_world
                        .transform_point3(place)
                        .extend(depth * 0.01 * 60f32.powf(range(0.0, 1.0)))
                        .to_array();
                    instance
                })
                .collect();
            // Reversed Z: the wall stands `near / wall_depth` away.
            let wall_depth = near / range(2.0 * near, 6.0);
            let gaps: [[u32; 4]; 5] = std::array::from_fn(|_| {
                let [x, y] = [width, height].map(|side| (range(0.0, 1.0) * side as f32) as u32);
                let [w, h] =
                    [width - x, height - y].map(|rest| rest.min(1 + range(0.0, 9.0) as u32));
                [x, y, w, h]
            });
            let mut rig = Rig::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                [width, height],
                camera,
                &instances,
                wall_depth,
                &gaps,
            );
            rig.frame();
            let left = rig.frame();

            let view_proj = proj.as_dmat4() * view.as_dmat4();
            for (i, (instance, left)) in instances.iter().zip(&left).enumerate() {
                let [x, y, z, radius] = instance.bounds.map(f64::from);
                let (mut shows, mut off_screen, mut before_near) = (false, false, false);
                for point in &points {
                    let clip = view_proj * (DVec3::new(x, y, z) + *point * radius).extend(1.0);
                    if clip.z > clip.w {
                        before_near = true;
                        continue;
                    }
                    let ndc = clip.truncate() / clip.w;
                    if ndc.x.abs() >= 1.0 || ndc.y.abs() >= 1.0 {
                        off_screen = true;
                        continue;
                    }
                    let px = ((ndc.x * 0.5 + 0.5) * f64::from(width)) as u32;
                    let py = ((0.5 - ndc.y * 0.5) * f64::from(height)) as u32;
                    let far = gaps
                        .iter()
                        .any(|[x, y, w, h]| (*x..x + w).contains(&px) && (*y..y + h).contains(&py));
                    let depth = if far { 0.0 } else { f64::from(wall_depth) };
                    shows |= ndc.z > depth * 1.0001;
                }
                assert!(
                    *left || !shows,
                    "trial {trial}, sphere {i} {:?}: shows, but is hidden",
                    instance.bounds
                );
                hidden += usize::from(!left);
                at_edge += usize::from(shows && off_screen);
                at_near += usize::from(shows && before_near);
            }
        }
        println!("{hidden} hidden; seen across an edge {at_edge}, across the near plane {at_near}");
        // What is checked is there: spheres across both, and a cull that hides.
        let all = TRIALS * SPHERES;
        assert!(hidden * 10 > all, "only {hidden} of {all} are hidden");
        assert!(at_edge * 10 > all, "only {at_edge} of {all} cross an edge");
        assert!(
            at_near * 20 > all,
            "only {at_near} of {all} cross the near plane"
        );
    });
}
