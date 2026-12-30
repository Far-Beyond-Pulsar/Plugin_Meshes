//! A moved caster dirties the pages it left and the pages it entered, in the
//! faces that see it and in no other, however many casters moved at once, and so
//! does one that comes or goes; and the skinned casters a face draws are marked
//! for the skin cache.
//!
//! The faces are orthographic boxes side by side along x, so where a caster
//! stands says which face sees it and which of its 8x8 pages it covers: a
//! caster in the middle of a page, smaller than the page, covers that page
//! alone. What must come out is therefore known without the shader's tests.

use std::sync::Arc;

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Io, Port, PortDecl, Value};
use helio_core::{
    BufferHandle, DescriptorContext, PassContext, PassIo, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_light_api::{
    ShadowAtlasControl, ShadowBudget, ShadowDirtyBuffers, ShadowMatricesFrameData,
    MAX_SHADOW_CASTERS, MAX_SHADOW_FACES, SHADOW_VIEWS,
};
use helio_mesh_api::{
    DrawIndexedIndirectArgs, GpuInstanceData, IndirectDispatchArgs, ObjectBatchFrameData,
    SkinReachEntry, SkinReachHeader, INSTANCE_FLAG_SKINNED, OBJECT_BATCH, SKIN_SHADOW_REACH,
};
use helio_pass_shadow_dirty::ShadowDirtyPass;
use wgpu::util::DeviceExt;

/// More than one workgroup of faces, not a whole number of them, and of whole
/// casters (six faces each).
const FACES: usize = 90;
/// More than one workgroup of casters for every face.
const CASTERS: usize = 4_000;
/// A face's box is this wide and high, so a page is 1 m.
const SIDE: f32 = 8.0;
/// Metres between two faces' boxes: no caster reaches the next one.
const APART: f32 = 20.0;
const RADIUS: f32 = 0.2;
/// The face whose tile has no size: it is not drawn.
const WITHOUT_TILE: usize = 7;

/// The frame's inputs, standing in for the object batch and the shadow views.
struct Inputs {
    decls: Vec<PortDecl>,
    batch_port: Port<Value<ObjectBatchFrameData>>,
    views_port: Port<Value<ShadowMatricesFrameData>>,
    batch: ObjectBatchFrameData,
    views: ShadowMatricesFrameData,
}

impl RenderPass for Inputs {
    fn name(&self) -> &'static str {
        "Inputs"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.batch_port, self.batch.clone());
        ports.publish(self.views_port, self.views.clone());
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

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    camera_data: helio_core::GpuCameraUniforms,
    buffers: SceneBufferProjection,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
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
    fn camera_data(&self) -> &helio_core::GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .expect("the adapter creates a device");
        device.on_uncaptured_error(Arc::new(|error| panic!("{error}")));
        Some((Arc::new(device), Arc::new(queue)))
    })
}

/// Where a caster stands: a face and a page of it (column, row).
type Place = (usize, [u32; 2]);

fn instance((face, [column, row]): Place, mesh_id: u32, skinned: bool) -> GpuInstanceData {
    let centre = glam::vec3(
        face as f32 * APART + column as f32 + 0.5 - SIDE * 0.5,
        row as f32 + 0.5 - SIDE * 0.5,
        -5.0,
    );
    GpuInstanceData {
        model: glam::Mat4::from_translation(centre).to_cols_array(),
        normal_mat: [0.0; 12],
        bounds: centre.extend(RADIUS).to_array(),
        prev_model: glam::Mat4::from_translation(centre).to_cols_array(),
        mesh_id,
        material_id: 0,
        flags: if skinned { INSTANCE_FLAG_SKINNED } else { 0 },
        object_row: mesh_id,
    }
}

fn page_bit([column, row]: [u32; 2]) -> u64 {
    1 << (row * 8 + column)
}

struct Rig {
    scene: Scene,
    graph: RenderGraph,
    instances: wgpu::Buffer,
    counts: wgpu::Buffer,
    dirty: ShadowDirtyBuffers,
    reach: wgpu::Buffer,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
}

impl Rig {
    fn new(casters: &[GpuInstanceData]) -> Option<Self> {
        let (device, queue) = device()?;
        let count = casters.len() as u32;
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: usage | wgpu::BufferUsages::COPY_DST,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let instances = init("instances", bytemuck::cast_slice(casters), storage);
        let draws: Vec<_> = (0..count)
            .map(|i| DrawIndexedIndirectArgs {
                index_count: 3,
                instance_count: 1,
                first_index: 0,
                base_vertex: 0,
                first_instance: i,
            })
            .collect();
        let draws = init("draws", bytemuck::cast_slice(&draws), storage);
        // [groups, static, movable, transmissive].
        let counts = init("counts", bytemuck::cast_slice(&[0, 0, count, 0]), storage);
        let mut matrices: Vec<u32> = Vec::new();
        for face in 0..FACES {
            let half = SIDE * 0.5;
            let mat =
                glam::camera::rh::proj::directx::orthographic(-half, half, -half, half, 0.0, 10.0)
                    * glam::Mat4::from_translation(glam::vec3(-(face as f32) * APART, 0.0, 0.0));
            let size: f32 = if face == WITHOUT_TILE { 0.0 } else { 512.0 };
            matrices.extend(mat.to_cols_array().map(f32::to_bits));
            matrices.extend([0.0, 0.0, size, 1.0_f32].map(f32::to_bits));
            matrices.extend([0; 4]);
        }
        let matrices = init("matrices", bytemuck::cast_slice(&matrices), storage);
        let read = |label, words: usize| {
            Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: words as u64 * 4,
                usage: storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };
        let dirty = ShadowDirtyBuffers {
            face_dirty: read("face dirty", MAX_SHADOW_FACES),
            face_geom_count: read(
                "face counts",
                MAX_SHADOW_FACES * helio_light_api::FACE_GEOM_COUNT_REGIONS,
            ),
            face_pages: read("face pages", MAX_SHADOW_FACES * 2),
        };
        let header = std::mem::size_of::<SkinReachHeader>();
        let entry = std::mem::size_of::<SkinReachEntry>();
        let reach = (*read("reach", (header + entry * casters.len()) / 4)).clone();
        // The skin cache asks.
        queue.write_buffer(&reach, 0, bytemuck::bytes_of(&1_u32));

        let mut io = Io::with_params(Vec::new());
        let batch_port = io.publish("object_batch", OBJECT_BATCH);
        let views_port = io.publish("shadow_views", SHADOW_VIEWS);
        let inputs = Inputs {
            decls: io.into_ports(),
            batch_port,
            views_port,
            batch: ObjectBatchFrameData {
                structure_changed: false,
                instances: instances.clone(),
                aabbs: draws.clone(),
                draw_calls: draws.clone(),
                indirect: draws.clone(),
                group_capacity: count,
                group_dispatch: IndirectDispatchArgs {
                    buffer: draws.clone(),
                    offset: 0,
                },
                readback_draw_count: 0,
                readback_instance_count: 0,
                opaque_ranges: Arc::from([]),
                transparent_ranges: Arc::from([]),
                forward_ranges: Arc::from([]),
                opaque_ranges_gpu: draws.clone(),
                transparent_ranges_gpu: draws.clone(),
                forward_ranges_gpu: draws.clone(),
                range_counts_gpu: draws.clone(),
                draw_counts_gpu: counts.clone(),
                range_slot_capacity: 0,
                shadow_static_indirect: draws.clone(),
                readback_shadow_static_draw_count: 0,
                shadow_movable_indirect: draws.clone(),
                readback_shadow_movable_draw_count: count,
                shadow_transmissive_indirect: draws,
                readback_shadow_transmissive_draw_count: 0,
                shadow_static_generation: 0,
                draw_counts: None,
            },
            views: ShadowMatricesFrameData {
                shadow_matrices: matrices,
                desired_matrices: None,
                residency: None,
                budget: ShadowBudget::default(),
                shadow_count: FACES as u32,
                per_caster_dirty_gen: [0; MAX_SHADOW_CASTERS],
                movable_objects_generation: 0,
                caster_layout: None,
            },
        };
        let light_dirty = read("light dirty", MAX_SHADOW_CASTERS);
        let pass = ShadowDirtyPass::new(
            &device,
            light_dirty,
            dirty.clone(),
            ShadowAtlasControl::default(),
        );
        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(inputs));
        graph.add_pass(Box::new(pass));
        graph.lock(16, 16);
        let spaces = graph.host(COORDINATE_SPACES).expect("the pass reads them");
        let identity = glam::Mat4::IDENTITY.to_cols_array();
        graph.set_buffer(
            spaces,
            &init("spaces", bytemuck::cast_slice(&identity), storage),
        );
        let camera_data = bytemuck::Zeroable::zeroed();
        let camera = init(
            "camera",
            bytemuck::cast_slice(&[camera_data; 2] as &[helio_core::GpuCameraUniforms]),
            storage | wgpu::BufferUsages::UNIFORM,
        );
        let view = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: 16,
                        height: 16,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let target = view(wgpu::TextureFormat::Rgba8Unorm);
        let depth = view(wgpu::TextureFormat::Depth32Float);
        let buffers = SceneBufferProjection::from_handles([(
            SKIN_SHADOW_REACH.key(),
            BufferHandle {
                buffer: reach.clone(),
                epoch: 0,
                row_bytes: entry as u64,
                content_generation: 1,
            },
        )]);
        Some(Self {
            scene: Scene {
                device,
                queue,
                camera,
                camera_data,
                buffers,
            },
            graph,
            instances,
            counts,
            dirty,
            reach,
            target,
            depth,
        })
    }

    /// Runs a frame on `casters`, at most as many as the rig was made with, in
    /// the order they are drawn, from no face dirty. Each face's dirty bits and
    /// pages.
    fn frame(&mut self, casters: &[GpuInstanceData]) -> Vec<(u32, u64)> {
        let queue = &self.scene.queue;
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(casters));
        // Word 2 is the movable casters' count.
        let count = casters.len() as u32;
        queue.write_buffer(&self.counts, 8, bytemuck::bytes_of(&count));
        queue.write_buffer(&self.dirty.face_dirty, 0, &vec![0; MAX_SHADOW_FACES * 4]);
        queue.write_buffer(&self.dirty.face_pages, 0, &vec![0; MAX_SHADOW_FACES * 8]);
        self.graph
            .execute(&self.scene, &self.target, &self.depth)
            .expect("the frame runs");
        let dirty = self.read(&self.dirty.face_dirty);
        let pages = self.read(&self.dirty.face_pages);
        (0..FACES)
            .map(|face| {
                let pages = u64::from(pages[face * 2]) | u64::from(pages[face * 2 + 1]) << 32;
                (dirty[face], pages)
            })
            .collect()
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let (device, queue) = (&self.scene.device, &self.scene.queue);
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
            .map_async(wgpu::MapMode::Read, |r| r.expect("maps"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device answers");
        let mapped = staging.slice(..).get_mapped_range().expect("mapped");
        bytemuck::cast_slice(&mapped).to_vec()
    }
}

/// A caster's place in the first frame: in the left half of a face.
fn place(caster: usize) -> Place {
    let page = (caster / FACES) as u32;
    (caster % FACES, [page % 4, page / 4 % 8])
}

#[test]
fn moved_casters_dirty_the_pages_they_leave_and_enter() {
    let mut casters: Vec<_> = (0..CASTERS)
        .map(|i| instance(place(i), i as u32, i % 2 == 0))
        .collect();
    let Some(mut rig) = Rig::new(&casters) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    // The first frame knows no caster yet: every face is redrawn whole.
    for (face, seen) in rig.frame(&casters).into_iter().enumerate() {
        assert_eq!(seen, (1, u64::MAX), "face {face} of the first frame");
    }
    // Nothing moved: nothing is redrawn.
    for (face, seen) in rig.frame(&casters).into_iter().enumerate() {
        assert_eq!(seen, (0, 0), "face {face} of a still frame");
    }

    // Two casters in three of a face move four columns to the right, and every
    // ninth face's stay where they are.
    let mut wanted = vec![(0, 0); FACES];
    for (i, caster) in casters.iter_mut().enumerate() {
        let (face, [column, row]) = place(i);
        if i / FACES % 3 == face % 3 || face % 9 == 0 {
            continue;
        }
        let to = [column + 4, row];
        *caster = instance((face, to), i as u32, i % 2 == 0);
        if face != WITHOUT_TILE {
            wanted[face].0 = 1;
            wanted[face].1 |= page_bit([column, row]) | page_bit(to);
        }
    }
    assert!(wanted.iter().any(|w| w.1 != 0 && w.1 != u64::MAX));
    let seen = rig.frame(&casters);
    for face in 0..FACES {
        assert_eq!(
            seen[face], wanted[face],
            "face {face}: pages {:016x}, wanted {:016x}",
            seen[face].1, wanted[face].1
        );
    }

    // Every skinned caster is listed, and marked where a drawn face sees it.
    let words = rig.read(&rig.reach);
    let header = std::mem::size_of::<SkinReachHeader>() / 4;
    assert_eq!(words[1] as usize, CASTERS.div_ceil(2));
    let entries: &[SkinReachEntry] = bytemuck::cast_slice(&words[header..]);
    let mut listed = vec![false; CASTERS];
    for entry in &entries[..words[1] as usize] {
        let caster = entry.mesh_id as usize;
        assert!(!std::mem::replace(&mut listed[caster], true));
        let drawn = place(caster).0 != WITHOUT_TILE;
        assert_eq!(entry.hit != 0, drawn, "caster {caster}");
    }
}

/// One object more or less puts the others at other places of the draw list.
/// They have not changed for that, and no face is redrawn for them.
#[test]
fn a_caster_that_comes_or_goes_dirties_the_pages_that_see_it_alone() {
    let all: Vec<_> = (0..CASTERS)
        .map(|i| instance(place(i), i as u32, false))
        .collect();
    let Some(mut rig) = Rig::new(&all) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let only = |casters: &[usize]| {
        let mut wanted = vec![(0, 0); FACES];
        for &caster in casters {
            let (face, page) = place(caster);
            wanted[face].0 = 1;
            wanted[face].1 |= page_bit(page);
        }
        wanted
    };
    let still = only(&[]);
    // The first and the middle of the list, in two faces.
    let (guest, other) = (0, CASTERS / 2);
    assert_ne!(place(guest).0, place(other).0);
    let without = |gone: usize| -> Vec<_> {
        let kept = all.iter().enumerate().filter(|&(i, _)| i != gone);
        kept.map(|(_, &caster)| caster).collect()
    };

    rig.frame(&without(guest));
    assert_eq!(rig.frame(&without(guest)), still);
    assert_eq!(rig.frame(&all), only(&[guest]), "it comes");
    assert_eq!(rig.frame(&all), still);
    assert_eq!(rig.frame(&without(guest)), only(&[guest]), "it goes");
    assert_eq!(rig.frame(&without(guest)), still);
    // As many casters as before.
    let swapped = rig.frame(&without(other));
    assert_eq!(swapped, only(&[guest, other]), "one goes, another comes");

    // Another order of the same casters, as the batch may give them.
    let mut turned = without(other);
    turned.reverse();
    assert_eq!(rig.frame(&turned), still, "another order");

    // Another object in a row that was freed.
    let mut reused = without(other);
    let (from, to) = (place(guest), (place(guest).0 + 1, [7, 7]));
    reused[0] = instance(to, guest as u32, false);
    let mut wanted = only(&[guest]);
    wanted[to.0] = (1, page_bit(to.1));
    assert_eq!(from.0, 0);
    assert_eq!(rig.frame(&reused), wanted, "its row is another object's");
}
