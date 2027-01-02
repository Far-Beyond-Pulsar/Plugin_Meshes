//! The sets' shadow drawer over the views of the sun's pages: the pass itself in a graph, after a
//! stand-in for the mesh shadow drawer, which plans the views and draws its own casters first.

use std::sync::Arc;

use bytemuck::Zeroable;
use glam::{DVec3, Vec3};
use helio_core::graph::ports::{Io, Port, PortDecl, Value};
use helio_core::{
    BufferHandle, DescriptorContext, GpuCameraUniforms, PassContext, PassIo, RenderGraph,
    RenderPass, Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_light_api::{
    GpuShadowMatrix, ResidencyTable, ShadowAtlasControl, ShadowAtlasFrameData, ShadowBudget,
    ShadowDirtyBuffers, ShadowMatricesFrameData, MAX_SHADOW_CASTERS, SHADOW_ATLAS_TARGET,
    SHADOW_VIEWS,
};
use helio_mesh_api::instance_set_rows::*;
use helio_mesh_api::{
    random_of, sort_into_cells, MeshInstanceRecord, PackedVertex, StaticObjectRow, SunPageViews,
    MESH_INDICES, MESH_SUN_PAGE_VIEWS, MESH_VERTICES, OWNED_GEOMETRY_SECTIONS,
};
use helio_pass_instance_sets::shadow::MeshSetShadowPass;
use wgpu::util::DeviceExt;

/// More than one batch of faces.
const VIEWS: usize = 10;
/// Texels and metres along the side of a view: they stand side by side along x.
const SIDE: u32 = 64;
const METRES: f32 = 8.0;
/// The depth the objects left everywhere, behind the sets' casters.
const OBJECTS: f32 = 0.9;

/// Publishes what the lights and the mesh shadow drawer do, no face of the atlas among it.
struct Before {
    decls: Vec<PortDecl>,
    views_port: Port<Value<ShadowMatricesFrameData>>,
    atlas_port: Port<Value<ShadowAtlasFrameData>>,
    pages_port: Port<Value<SunPageViews>>,
    views: ShadowMatricesFrameData,
    atlas: ShadowAtlasFrameData,
    pages: SunPageViews,
}

impl RenderPass for Before {
    fn name(&self) -> &'static str {
        "Before"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.views_port, self.views.clone());
        ports.publish(self.atlas_port, self.atlas.clone());
        ports.publish(self.pages_port, self.pages.clone());
    }
    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut cmds = ctx.graphics_cmds();
        let _ = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Objects"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.pages.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(OBJECTS),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        Ok(())
    }
}

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> DVec3 {
        DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        0
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
        ..Default::default()
    }))
    .ok()?;
    let limits = adapter.limits();
    let features = wgpu::Features::INDIRECT_FIRST_INSTANCE;
    if limits.max_storage_buffers_per_shader_stage < 13 || !adapter.features().contains(features) {
        eprintln!("skipping: the adapter binds too few buffers or draws no indirect instances");
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: limits,
        ..Default::default()
    }))
    .ok()?;
    device.on_uncaptured_error(Arc::new(|error| panic!("{error}")));
    Some((Arc::new(device), Arc::new(queue)))
}

struct Rig {
    scene: Scene,
    graph: RenderGraph,
    link: MeshSetLink,
    depth: wgpu::Texture,
    target: [wgpu::TextureView; 2],
}

impl Rig {
    /// A set of cubes a metre wide at `places`, by the view each stands in and metres off its
    /// middle.
    fn new(places: &[(usize, f32)]) -> Option<Self> {
        let (device, queue) = gpu()?;
        let mut records: Vec<_> = places
            .iter()
            .map(|&(view, off)| {
                let at = [view as f32 * METRES + off, 0.0, 0.0];
                let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                MeshInstanceRecord::new(at, axes, random_of(at)).unwrap()
            })
            .collect();
        let cells: Vec<_> = sort_into_cells(&mut records)
            .iter()
            .map(|cell| {
                let own = &records[cell.first as usize..(cell.first + cell.count) as usize];
                MeshSetCell::new(cell, own, 0, 0)
            })
            .collect();
        let object = MeshSetPlace::new(glam::DMat4::IDENTITY);
        let set = MeshSetRow {
            object,
            prev_object: object,
            mesh_min: [-0.5; 3],
            mesh_max: [0.5; 3],
            flags: MESH_SET_ENABLED | MESH_SET_CASTS_SHADOW,
            section_count: 1,
            triangles: 12,
            ..Default::default()
        };
        let corners: Vec<_> = (0..8)
            .map(|corner| {
                let at = [0, 1, 2].map(|k| ((corner >> k & 1) as f32) - 0.5);
                PackedVertex::from_components(at, [0.0, 1.0, 0.0], [0.0; 2], [1.0, 0.0, 0.0], 1.0)
            })
            .collect();
        // Of each side the two triangles, whichever way round: both faces cast.
        let indices: Vec<u32> = [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
        ]
        .iter()
        .flat_map(|[a, b, c, d]| [*a, *b, *c, *a, *c, *d])
        .collect();
        let draw = MeshSetDraw {
            index_count: indices.len() as u32,
            ..Default::default()
        };

        let init = |contents: &[u8], usage: wgpu::BufferUsages| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: usage | wgpu::BufferUsages::STORAGE,
            })
        };
        let row = |bytes: &[u8], count: usize| BufferHandle {
            buffer: init(
                bytes,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
            ),
            epoch: 0,
            row_bytes: (bytes.len() / count) as u64,
            content_generation: 1,
        };
        let buffers = SceneBufferProjection::from_handles([
            (
                MESH_SET_CELLS.key(),
                row(bytemuck::cast_slice(&cells), cells.len()),
            ),
            (MESH_SETS.key(), row(bytemuck::bytes_of(&set), 1)),
            (
                MESH_SET_RECORDS.key(),
                row(bytemuck::cast_slice(&records), records.len()),
            ),
            (MESH_SET_DRAWS.key(), row(bytemuck::bytes_of(&draw), 1)),
            (
                MESH_SET_PROXIES.key(),
                row(bytemuck::bytes_of(&MeshSetProxy::default()), 1),
            ),
            (
                OWNED_GEOMETRY_SECTIONS.key(),
                row(bytemuck::bytes_of(&StaticObjectRow::zeroed()), 1),
            ),
            (
                MESH_VERTICES.key(),
                row(bytemuck::cast_slice(&corners), corners.len()),
            ),
            (
                MESH_INDICES.key(),
                row(bytemuck::cast_slice(&indices), indices.len()),
            ),
        ]);
        let link = MeshSetLink::default();
        link.set_table(MeshSetTable {
            cells: cells.len() as u32,
            sets: 1,
            groups: 1,
            records: records.len() as u32,
            draws: 1,
            casts: true,
            shadow_revision: 1,
            ..Default::default()
        });

        // Each view from above, over its own stretch of the x axis.
        let matrices: Vec<GpuShadowMatrix> = (0..VIEWS)
            .map(|view| {
                let middle = Vec3::X * view as f32 * METRES;
                let half = METRES * 0.5;
                let seen =
                    glam::camera::rh::view::look_at_mat4(middle + Vec3::Y * 5.0, middle, Vec3::Z);
                let proj = glam::camera::rh::proj::directx::orthographic(
                    -half, half, -half, half, 0.0, 10.0,
                );
                GpuShadowMatrix {
                    light_view_proj: (proj * seen).to_cols_array(),
                    atlas: [(view as u32 * SIDE) as f32, 0.0, SIDE as f32, 1.0],
                    policy: [0, 0, SIDE, 2],
                }
            })
            .collect();
        let matrices = init(bytemuck::cast_slice(&matrices), wgpu::BufferUsages::empty());
        let texture = |width, height, format, more| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | more,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let depth = texture(
            VIEWS as u32 * SIDE,
            SIDE,
            depth_format,
            wgpu::TextureUsages::COPY_SRC,
        );
        let none = wgpu::TextureUsages::empty();
        let target = [wgpu::TextureFormat::Rgba8Unorm, depth_format]
            .map(|format| texture(16, 16, format, none).create_view(&Default::default()));

        let mut io = Io::with_params(Vec::new());
        let views_port = io.publish("shadow_views", SHADOW_VIEWS);
        let atlas_port = io.publish("shadow_atlas_target", SHADOW_ATLAS_TARGET);
        let pages_port = io.publish("mesh_sun_page_views", MESH_SUN_PAGE_VIEWS);
        let atlas = &target[1];
        let before = Before {
            decls: io.into_ports(),
            views_port,
            atlas_port,
            pages_port,
            views: ShadowMatricesFrameData {
                shadow_matrices: matrices.clone(),
                desired_matrices: None,
                residency: Some(Arc::new(ResidencyTable::zeroed())),
                budget: ShadowBudget::default(),
                shadow_count: 0,
                per_caster_dirty_gen: [0; MAX_SHADOW_CASTERS],
                movable_objects_generation: 0,
                caster_layout: None,
            },
            atlas: ShadowAtlasFrameData {
                atlas_size: 16,
                dynamic_face_view: atlas.clone(),
                static_face_view: atlas.clone(),
                static_array_view: atlas.clone(),
                transmittance_face_view: atlas.clone(),
                transmittance_thickness_view: None,
                spread_back_view: None,
                spread_matrices: None,
                spread: None,
                selected: Arc::from([]),
                pending_bits: Arc::from([]),
                static_work: false,
                static_jobs: 0,
                has_transmissive: false,
            },
            pages: SunPageViews {
                matrices,
                depth: depth.create_view(&Default::default()),
                tiles: (0..VIEWS as u32)
                    .map(|view| [view * SIDE, 0, SIDE])
                    .collect(),
            },
        };
        let pass = MeshSetShadowPass::new(
            &device,
            link.clone(),
            ShadowDirtyBuffers::new(&device),
            ShadowAtlasControl::default(),
        );
        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(before));
        graph.add_pass(Box::new(pass));
        graph.lock(16, 16);
        let camera_data = GpuCameraUniforms::zeroed();
        let camera = init(
            bytemuck::cast_slice(&[camera_data; 2]),
            wgpu::BufferUsages::UNIFORM,
        );
        Some(Self {
            scene: Scene {
                device,
                queue,
                camera,
                camera_data,
                buffers,
            },
            graph,
            link,
            depth,
            target,
        })
    }

    fn frame(&mut self) {
        let [color, depth] = &self.target;
        self.graph
            .execute(&self.scene, color, depth)
            .expect("a frame");
        self.scene
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device answers");
    }

    /// By view: texels a caster of the set was drawn to. The others hold what the objects left.
    fn drawn(&self) -> [usize; VIEWS] {
        let (device, queue) = (&self.scene.device, &self.scene.queue);
        let width = VIEWS as u32 * SIDE;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(width * SIDE * 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.depth.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: None,
                },
            },
            self.depth.size(),
        );
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("maps"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device answers");
        let mapped = staging.slice(..).get_mapped_range().expect("mapped");
        let texels: Vec<f32> = bytemuck::pod_collect_to_vec(&mapped);
        let mut drawn = [0; VIEWS];
        for (at, depth) in texels.iter().enumerate() {
            if *depth != OBJECTS {
                // The cubes' tops are 4.5 m below the near plane, of 10 m.
                assert!((depth - 0.45).abs() < 1e-3, "{depth}");
                drawn[at % width as usize / SIDE as usize] += 1;
            }
        }
        drawn
    }
}

/// Texels a cube covers.
const CUBE: usize = 8 * 8;

#[test]
fn every_page_view_gets_the_casters_of_the_sets_that_stand_in_it() {
    // The last stands across the edge of two views.
    let Some(mut rig) = Rig::new(&[(0, 0.0), (3, 0.0), (3, 2.0), (8, 4.0)]) else {
        return;
    };
    rig.frame();
    let mut expected = [0; VIEWS];
    (expected[0], expected[3]) = (CUBE, 2 * CUBE);
    (expected[8], expected[9]) = (CUBE / 2, CUBE / 2);
    assert_eq!(rig.drawn(), expected);
    let report = rig.link.report();
    assert_eq!((report.shadow_left_out, report.shadow_lost), (0, 0));
}

/// A view is a shadow map of the sun: its small tile does not take from its budget.
#[test]
fn a_page_view_draws_a_whole_budget() {
    let Some(mut rig) = Rig::new(&[(9, 0.0), (9, 2.0)]) else {
        return;
    };
    // The two cubes' worth: a face of the atlas this small would draw a quarter of it.
    rig.link.set_limits(MeshSetLimits {
        shadow_triangles: 2,
        share_shadows: false,
        ..Default::default()
    });
    for _ in 0..3 {
        rig.frame();
    }
    assert_eq!(rig.drawn()[9], 2 * CUBE);
    assert_eq!(rig.link.report().shadow_left_out, 0);
}

/// A page is kept: what its view leaves out for the budget is reported as a face's is, and
/// stays out of the report no longer than until the pages are drawn anew.
#[test]
fn what_a_page_view_leaves_out_is_reported() {
    let Some(mut rig) = Rig::new(&[(9, 0.0), (9, 2.0)]) else {
        return;
    };
    // One cube's worth.
    rig.link.set_limits(MeshSetLimits {
        shadow_triangles: 1,
        share_shadows: false,
        ..Default::default()
    });
    for _ in 0..3 {
        rig.frame();
    }
    assert!(rig.drawn()[9] < 2 * CUBE);
    let report = rig.link.report();
    assert_eq!(report.shadow_left_out + report.shadow_lost, 2, "{report:?}");

    let before = rig.link.casters_revision();
    rig.frame();
    assert_eq!(rig.link.casters_revision(), before, "nothing changed");
    rig.link.set_limits(MeshSetLimits::default());
    for _ in 0..3 {
        rig.frame();
    }
    assert!(
        rig.link.casters_revision() > before,
        "the pages are drawn anew"
    );
    assert_eq!(rig.drawn()[9], 2 * CUBE);
    assert_eq!(rig.link.report().shadow_left_out, 0);
}
