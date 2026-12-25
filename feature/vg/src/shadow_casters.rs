//! Virtual geometry in the shadow atlas ([`helio_mesh_api::ClusterCasterDrawer`]).
//!
//! The shadow drawer decides which instances a face holds (one rule for every representation); here
//! each face becomes a view of the cluster cull (`vg_shadow_faces.wgsl`), whose cut keeps the error
//! under the settings' pixels measured in the face's texels, and the hardware bins are drawn into
//! the face's tile, depth alone. One cull, seeded with the instances a face chose and reused face
//! after face: no tree, no depth pyramid, no memory of another view.
//!
//! A face is drawn when something in it changes and kept from then on, often before the pages its
//! cut wants have streamed: what it asked for goes through the frame's page feedback like any
//! view's, and the face is drawn again when more of it is there
//! ([`ClusterCasterDrawer::stale_faces`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::gpu_cache::{BindGroupSlot, PooledBuffer, ReadbackPool};
use helio_core::shader::DeferredCompute;
use helio_core::CommandRecorder;
use helio_mesh_api::{ClusterCasterDrawer, ClusterCasterFace, ClusterCasterFrame};
use helio_pass_vg_cull::{
    state, stats, stats_ext, VgCullConfig, VgCullCore, VgCullDemand, VgCullFrame, VgCullInputs,
    VgCullShare,
};
use helio_pass_vg_raster::depth::{VgDepthInputs, VgDepthRaster};
use helio_vg_format::{GpuVgInstance, VgMode, INSTANCE_COUNT_WORDS};
use helio_vg_stream::runtime::VgRuntime;

/// Faces drawn in one frame at the most: the shadow drawer's culls list fewer.
const MAX_FACES: usize = 32;
/// Caster lists whose bind groups are kept: the static and the moving layer's, and the spread redraw's.
const MAX_LISTS: usize = 3;
/// The uniform stride of the faces' jobs (`min_uniform_buffer_offset_alignment` is at most this).
const JOB_STRIDE: u64 = 256;
/// Pixels across the view the cull is told of. A face's texels are in its camera instead
/// (`FaceJob::texels`), so one set of cull parameters serves faces of every size; what the cull
/// keeps per tile of the screen, which no face uses, stays one tile.
const VIEW_PX: u32 = helio_pass_vg_cull::TILE_SIZE;
/// Clusters one bin of a face holds. (16 MB of bins at the most.)
const MAX_BIN_CLUSTERS: u32 = 1 << 17;
/// Frames until a face that lacked detail is drawn again, and the most that grows to: it doubles
/// each time the detail is still not there.
const RETRY_FRAMES: u64 = 8;
const RETRY_FRAMES_MOST: u64 = 256;
/// Frames whose verdicts may be on their way to the CPU at once.
const VERDICTS_IN_FLIGHT: usize = 4;

const INSTANCE_BYTES: u64 = std::mem::size_of::<GpuVgInstance>() as u64;

/// The words of the cull's state a face is judged by, and where they are.
const JUDGED: [u32; 4] = [
    state::STATS_EXT + stats_ext::COARSER,
    state::STATS + stats::VISIBLE_OVERFLOW,
    state::STATS + stats::JOB_OVERFLOW,
    state::STATS_EXT + stats_ext::INSTANCES_WALKED,
];
const JUDGED_BYTES: u64 = JUDGED.len() as u64 * 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FaceJob {
    face: u32,
    bit: u32,
    texels: f32,
    tile: u32,
    gate: u32,
    _pad: [u32; 3],
}

fn shader_source() -> String {
    let source = helio_core::shader::resolve_with(
        include_str!("../shaders/vg_shadow_faces.wgsl"),
        &[helio_light_api::SHADOW_ATLAS_SNIPPET],
    );
    format!("{}\n{source}", helio_vg_format::WGSL)
}

/// The virtual geometry instances of the scene in the lights' shadow atlas.
pub struct VgShadowCasters {
    runtime: VgRuntime,
    raster: VgDepthRaster,
    layout: wgpu::BindGroupLayout,
    face: DeferredCompute,
    seed: DeferredCompute,
    seed_published: DeferredCompute,
    /// Bound as the published casters of a frame that has none.
    no_published: wgpu::Buffer,
    jobs: wgpu::Buffer,
    camera: wgpu::Buffer,
    counts: wgpu::Buffer,
    judged: wgpu::Buffer,
    held: Mutex<Held>,
}

struct Held {
    cull: VgCullCore,
    /// The seeds, with room for every instance row.
    seeds: Option<wgpu::Buffer>,
    /// A bind group for each caster list seen (a layer's), by the list.
    groups: Vec<(wgpu::Buffer, BindGroupSlot)>,
    readbacks: ReadbackPool,
    verdicts: VecDeque<Verdicts>,
    waiting: Waiting,
    frame: u64,
}

/// The judged words of a frame's faces on their way to the CPU.
struct Verdicts {
    buffer: PooledBuffer,
    faces: Vec<Judged>,
    /// The frame, and the pages that had been uploaded then.
    frame: u64,
    uploads: u64,
    ready: Arc<AtomicBool>,
    mapping: bool,
}

/// A layer of a face that was drawn.
#[derive(Clone, Copy)]
struct Judged {
    layer: Layer,
    /// Whether it was drawn whatever its dirty bits said.
    rebuilt: bool,
}

/// A face, and which of its layers: the moving one or not.
type Layer = (u32, bool);

/// The layers whose last draw lacked detail.
#[derive(Default)]
struct Waiting(Vec<WaitingLayer>);

struct WaitingLayer {
    layer: Layer,
    /// The frame it was last drawn, or asked to be, and the frames until it is asked again.
    since: u64,
    wait: u64,
    /// The pages that had been uploaded then.
    uploads: u64,
}

impl Waiting {
    /// A layer was drawn on `frame`, when `uploads` pages had been: `lacking` is whether something
    /// of it was missing, `held` whether it held anything (a clean layer draws nothing, and says
    /// nothing of what it keeps).
    fn judge(&mut self, of: Judged, lacking: bool, held: bool, frame: u64, uploads: u64) {
        let at = self.0.iter().position(|w| w.layer == of.layer);
        match (lacking, at) {
            (true, None) => {
                self.0.push(WaitingLayer {
                    layer: of.layer,
                    since: frame,
                    wait: RETRY_FRAMES,
                    uploads,
                });
            }
            (false, Some(at)) if held || of.rebuilt => {
                self.0.swap_remove(at);
            }
            _ => {}
        }
    }

    /// Calls `stale` with every face whose time has come, if any page landed since.
    fn due(&mut self, frame: u64, uploads: u64, stale: &mut dyn FnMut(usize)) {
        for waiting in &mut self.0 {
            if frame < waiting.since + waiting.wait || uploads == waiting.uploads {
                continue;
            }
            stale(waiting.layer.0 as usize);
            waiting.since = frame;
            waiting.wait = (waiting.wait * 2).min(RETRY_FRAMES_MOST);
            waiting.uploads = uploads;
        }
    }
}

impl VgShadowCasters {
    /// Shares the cull's pipelines with the runs of `share`.
    pub fn new(device: &wgpu::Device, runtime: VgRuntime, share: &VgCullShare) -> Self {
        let module =
            helio_core::shader::module(device, "VG Shadow Faces", shader_source().as_str());
        let entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    0 => wgpu::BufferBindingType::Uniform,
                    _ => wgpu::BufferBindingType::Storage {
                        read_only: binding < 4 || binding > 6,
                    },
                },
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VG Shadow Faces BGL"),
            entries: &std::array::from_fn::<_, 9, _>(|b| entry(b as u32)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VG Shadow Faces PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let [face, seed, seed_published] = ["cs_face", "cs_seed", "cs_published"].map(|entry| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("VG Shadow Faces"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let config = VgCullConfig {
            mode: VgMode::ForceHwRaster,
            two_phase_occlusion: false,
            history: false,
            history_bits: 1024,
            tile_density_limit: 0.0,
            min_instance_px: 0.0,
            prefetch_factor: 1.0,
            // The seeds of a face are few, and its traversal waits for nothing.
            max_groups: 128,
            max_bin_capacity: MAX_BIN_CLUSTERS,
            ..Default::default()
        };
        Self {
            runtime,
            raster: VgDepthRaster::new(device),
            layout,
            face,
            seed,
            seed_published,
            no_published: buffer(
                "VG Shadow No Published",
                INSTANCE_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            jobs: buffer(
                "VG Shadow Face Jobs",
                MAX_FACES as u64 * JOB_STRIDE,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            // The cull declares a pair of cameras and reads the first.
            camera: buffer(
                "VG Shadow Face Camera",
                2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            counts: buffer(
                "VG Shadow Seed Count",
                u64::from(INSTANCE_COUNT_WORDS) * 4,
                wgpu::BufferUsages::STORAGE,
            ),
            judged: buffer(
                "VG Shadow Verdicts",
                MAX_FACES as u64 * JUDGED_BYTES,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            ),
            held: Mutex::new(Held {
                cull: VgCullCore::new_sharing(device, config, share),
                seeds: None,
                groups: Vec::new(),
                readbacks: ReadbackPool::new("VG shadow verdicts"),
                verdicts: VecDeque::new(),
                waiting: Waiting::default(),
                frame: 0,
            }),
        }
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn uploads(&self) -> u64 {
        self.runtime
            .with_store(|store| store.stats().uploads)
            .unwrap_or(0)
    }
}

impl Held {
    /// Takes the verdicts of earlier frames that arrived. Never waits.
    fn collect(&mut self) {
        for verdicts in self
            .verdicts
            .iter_mut()
            .filter(|verdicts| !verdicts.mapping)
        {
            verdicts.buffer.map_read(Arc::clone(&verdicts.ready));
            verdicts.mapping = true;
        }
        while self
            .verdicts
            .front()
            .is_some_and(|verdicts| verdicts.ready.load(Ordering::Acquire))
        {
            let verdicts = self.verdicts.pop_front().expect("one arrived");
            let bytes = verdicts.faces.len() as u64 * JUDGED_BYTES;
            if let Ok(view) = verdicts.buffer.slice(..bytes).get_mapped_range() {
                let words: Vec<u32> = bytemuck::pod_collect_to_vec(&view[..]);
                for (&of, &[coarser, bins, jobs, walked]) in verdicts
                    .faces
                    .iter()
                    .zip(words.as_chunks::<{ JUDGED.len() }>().0)
                {
                    self.waiting.judge(
                        of,
                        coarser + bins + jobs > 0,
                        walked > 0,
                        verdicts.frame,
                        verdicts.uploads,
                    );
                }
            }
            verdicts.buffer.unmap();
        }
    }
}

impl ClusterCasterDrawer for VgShadowCasters {
    fn ready(&self) -> bool {
        self.runtime.settings().mode != VgMode::Off
            && self.runtime.any_ready()
            && self.raster.is_ready()
            && self.face.is_ready()
            && self.seed.is_ready()
            && self.seed_published.is_ready()
    }

    fn revision(&self) -> u64 {
        let tau = self.runtime.settings().tau_px.to_bits();
        self.runtime.asset_ready_version().rotate_left(32)
            ^ u64::from(tau)
            ^ u64::from(self.ready())
    }

    fn stale_faces(&self, stale: &mut dyn FnMut(usize)) {
        let uploads = self.uploads();
        let mut held = self.held();
        held.frame += 1;
        held.collect();
        let frame = held.frame;
        held.waiting.due(frame, uploads, stale);
    }

    fn draw(
        &self,
        frame: &ClusterCasterFrame<'_>,
        cmds: &mut CommandRecorder<'_>,
        faces: &[ClusterCasterFace<'_>],
    ) {
        let faces = &faces[..faces.len().min(MAX_FACES)];
        let rows = (frame.instances.size() / INSTANCE_BYTES) as u32;
        let published_rows = frame
            .published
            .map_or(0, |p| (p.instances.size() / INSTANCE_BYTES) as u32);
        // The seeds: the chosen rows and every published one.
        let seeded_rows = rows + published_rows;
        if faces.is_empty() || seeded_rows == 0 {
            return;
        }
        let Some((stream, largest)) = self.runtime.with_store(|store| {
            (
                store.stream_buffers().as_array().map(wgpu::Buffer::clone),
                store.largest_asset(),
            )
        }) else {
            return;
        };
        let mut jobs = vec![0u8; faces.len() * JOB_STRIDE as usize];
        for (face, job) in faces.iter().zip(jobs.chunks_exact_mut(JOB_STRIDE as usize)) {
            job[..std::mem::size_of::<FaceJob>()].copy_from_slice(bytemuck::bytes_of(&FaceJob {
                face: face.face,
                bit: face.bit,
                texels: face.tile[2] as f32 / VIEW_PX as f32,
                tile: face.tile[2],
                gate: face.gate,
                _pad: [0; 3],
            }));
        }
        frame.queue.write_buffer(&self.jobs, 0, &jobs);

        let uploads = self.uploads();
        let held = &mut *self.held();
        if held
            .seeds
            .as_ref()
            .is_none_or(|seeds| seeds.size() < u64::from(seeded_rows) * INSTANCE_BYTES)
        {
            held.seeds = Some(frame.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG Shadow Seeds"),
                size: u64::from(seeded_rows.next_power_of_two()) * INSTANCE_BYTES,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
        }
        let seeds = held.seeds.clone().expect("made above");
        let [page_pool, residency, nodes, group_refs, asset_headers, asset_bases, asset_quant, feedback] =
            &stream;
        let inputs = VgCullInputs {
            instances: &seeds,
            objects: frame.objects,
            stream: helio_vg_stream::VgStreamBuffers {
                page_pool,
                residency,
                nodes,
                group_refs,
                asset_headers,
                asset_bases,
                asset_quant,
                feedback,
            },
            tree: None,
            materials: Some(frame.materials),
            instance_count: seeded_rows,
            first_seeded: 0,
            demand: VgCullDemand::for_instances(seeded_rows, largest),
            remaps: None,
            published_objects: frame.published.map(|p| &p.objects),
            composed_parts: frame.published.map(|p| &p.composed_parts),
            poses: frame.poses,
            classic_while_compiling: false,
            instance_count_words: Some(&self.counts),
        };
        let settings = self.runtime.settings();
        held.cull.config.tau_px = self.runtime.drawn_tau_px();
        held.cull.config.crowded_error = settings.crowded_error;
        held.cull.begin_frame(
            frame.device,
            frame.queue,
            &VgCullFrame {
                width: VIEW_PX,
                height: VIEW_PX,
            },
            &inputs,
        );
        let bins = Arc::clone(held.cull.buffers());
        let groups = self.raster.groups(
            frame.device,
            &VgDepthInputs {
                camera: &self.camera,
                pages: page_pool,
                asset_quant,
                visible: &bins.visible,
                vg_instances: &seeds,
                objects: frame.objects,
                contexts: &bins.contexts,
                poses: frame.poses,
                published_objects: frame.published.map(|p| &p.objects),
                composed_parts: frame.published.map(|p| &p.composed_parts),
                materials: frame.materials,
                textures: frame.textures,
            },
        );

        let mut judged = Vec::new();
        for (index, face) in faces.iter().enumerate() {
            let slot = match held
                .groups
                .iter()
                .position(|(list, _)| list == face.casters)
            {
                Some(slot) => slot,
                None => {
                    // A list that was replaced (the scene grew) is let go.
                    if held.groups.len() == MAX_LISTS {
                        held.groups.remove(0);
                    }
                    held.groups
                        .push((face.casters.clone(), BindGroupSlot::default()));
                    held.groups.len() - 1
                }
            };
            let whole = |binding, buffer: &wgpu::Buffer| (binding, buffer.clone());
            let buffers = [
                whole(1, face.matrices),
                whole(2, frame.instances),
                whole(3, face.casters),
                whole(4, &self.camera),
                whole(5, &seeds),
                whole(6, &self.counts),
                whole(
                    7,
                    frame
                        .published
                        .map_or(&self.no_published, |p| &p.instances),
                ),
                whole(8, frame.face_dirty),
            ];
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.jobs,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<FaceJob>() as u64),
                }),
            }];
            entries.extend(
                buffers
                    .iter()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: buffer.as_entire_binding(),
                    }),
            );
            let group = held.groups[slot].1.get(
                frame.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("VG Shadow Faces"),
                    layout: &self.layout,
                    entries: &entries,
                },
            );
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("VG Shadow: seed face"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &group, &[(index as u64 * JOB_STRIDE) as u32]);
                pass.set_pipeline(&self.face);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.seed);
                pass.dispatch_workgroups(rows.div_ceil(64), 1, 1);
                // The published casters do not move: they belong to the static layer.
                if published_rows > 0 && !face.moving {
                    pass.set_pipeline(&self.seed_published);
                    pass.dispatch_workgroups(published_rows.div_ceil(64), 1, 1);
                }
            }
            held.cull.record_phase(
                cmds,
                frame.device,
                frame.queue,
                &self.camera,
                &inputs,
                None,
                0,
            );
            {
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("VG Shadow: clusters"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: face.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let [x, y, size] = face.tile.map(|v| v as f32);
                pass.set_viewport(x, y, size, size, 0.0, 1.0);
                self.raster.draw(&mut pass, &groups, &bins.state);
            }
            let of = Judged {
                layer: (face.face, face.moving),
                rebuilt: face.rebuilt,
            };
            if held.verdicts.len() < VERDICTS_IN_FLIGHT {
                for (at, word) in JUDGED.iter().enumerate() {
                    let to = judged.len() as u64 * JUDGED_BYTES + at as u64 * 4;
                    cmds.copy_buffer_to_buffer(
                        &bins.state,
                        u64::from(*word) * 4,
                        &self.judged,
                        to,
                        4,
                    );
                }
                judged.push(of);
            } else {
                // Not known: as if it lacked something.
                held.waiting.judge(of, true, false, held.frame, uploads);
            }
        }
        if !judged.is_empty() {
            let bytes = judged.len() as u64 * JUDGED_BYTES;
            let buffer = held.readbacks.get(frame.device, bytes);
            cmds.copy_buffer_to_buffer(&self.judged, 0, &buffer, 0, bytes);
            held.verdicts.push_back(Verdicts {
                buffer,
                faces: judged,
                frame: held.frame,
                uploads,
                ready: Default::default(),
                mapping: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_face_that_lacked_detail_is_asked_for_again_while_pages_land() {
        let mut waiting = Waiting::default();
        let mut due = |waiting: &mut Waiting, frame, uploads| {
            let mut faces = Vec::new();
            waiting.due(frame, uploads, &mut |face| faces.push(face));
            faces
        };
        let of = |face, rebuilt| Judged {
            layer: (face, false),
            rebuilt,
        };
        waiting.judge(of(3, true), true, true, 10, 100);
        waiting.judge(of(4, true), false, true, 10, 100);
        assert_eq!(
            due(&mut waiting, 10 + RETRY_FRAMES - 1, 101),
            [0usize; 0],
            "not yet"
        );
        assert_eq!(
            due(&mut waiting, 10 + RETRY_FRAMES, 100),
            [0usize; 0],
            "no page landed"
        );
        assert_eq!(due(&mut waiting, 10 + RETRY_FRAMES, 101), [3]);
        // Still lacking: twice as long.
        waiting.judge(of(3, true), true, true, 20, 101);
        assert_eq!(
            due(&mut waiting, 18 + 2 * RETRY_FRAMES - 1, 102),
            [0usize; 0]
        );
        assert_eq!(due(&mut waiting, 18 + 2 * RETRY_FRAMES, 102), [3]);
        // A clean layer that drew nothing says nothing, nor does the face's other one; a complete one is done.
        waiting.judge(of(3, false), false, false, 40, 102);
        waiting.judge(
            Judged {
                layer: (3, true),
                rebuilt: true,
            },
            false,
            true,
            40,
            102,
        );
        assert_eq!(waiting.0.len(), 1);
        waiting.judge(of(3, false), false, true, 41, 102);
        assert!(waiting.0.is_empty());
        // Nothing left in it when it was rebuilt: done as well.
        waiting.judge(of(5, true), true, true, 50, 102);
        waiting.judge(of(5, true), false, false, 60, 103);
        assert!(waiting.0.is_empty());
    }

    #[test]
    fn the_face_shader_validates() {
        let source = helio_core::shader::resolve(&shader_source()).into_owned();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
