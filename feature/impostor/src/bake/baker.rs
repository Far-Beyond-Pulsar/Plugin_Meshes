//! The GPU resources of a renderer's bakes and what records them. Held only
//! while a bake is in progress.
//!
//! A frame stages a few batches ([`Baker::prepare`]) and records them one
//! after another over the same working buffers ([`Baker::record`]); each
//! copies what it found into a read-back slot of its own, answered when the
//! slot maps. Nothing waits for the GPU.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::CommandRecorder;
use helio_mats::compute::{MaterialDispatch, MaterialKernels, MaterialPoints};
use helio_mats::{MaterialTextureBindings, SharedTemplateRegistry};

use super::{BakeAnswer, BakeBatch, BakeDemand, BakeJob, BakePoint, BakeResult, BAKE_KERNEL};
use crate::runtime::Queued;
use crate::ImpostorRuntime;

/// The primary rays (sub-samples) of a batch at most.
pub(super) const PRIMARY_RAYS: u32 = 1 << 18;
/// The rays of a batch at most, and the hits a layer: what bounds the video
/// memory a bake takes (about 250 MiB).
pub(super) const RAYS: u32 = 1 << 20;
/// Batches given to the GPU in one submission unless the project says
/// otherwise (`ImpostorRuntime::bake_batches`).
pub const BATCHES_PER_SUBMISSION: usize = 4;
/// The most batches one submission takes: bounds the GPU time it holds the
/// queue and the read-back slots a bake holds.
pub const MAX_BATCHES_PER_SUBMISSION: usize = 12;
/// The most read-back slots: submissions on their way back while another is
/// recorded. A slot is made when first needed.
const SLOTS: usize = 3 * MAX_BATCHES_PER_SUBMISSION;

pub(super) const SAMPLE_BYTES: u64 = 112;
pub(super) const QUEUE_BYTES: u64 = 12;
const TEXEL_BYTES: u64 = std::mem::size_of::<helio_impostor_bake::Texel>() as u64;
const STATE_BYTES: u64 = 32;
/// `state[3]` of the shader: rays whose layers ran out.
const LEFT_OFFSET: usize = 3;
/// `state[5]`: the most layers that had a ray.
const DEEPEST_OFFSET: usize = 5;

/// `BakeParams` of the shader.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    center: [f32; 3],
    radius: f32,
    frame: [u32; 2],
    square: u32,
    supersample: u32,
    grid: u32,
    occlusion_rays: u32,
    first_texel: u32,
    texel_count: u32,
    occlusion_range: f32,
    spacing: f32,
    triangles: u32,
    vertices: u32,
    faces: u32,
    node_count: u32,
    slot_count: u32,
    visibility_rays: u32,
}

pub(super) const PARAMS_BYTES: usize = std::mem::size_of::<Params>();

fn params(batch: &BakeBatch) -> Params {
    let job = &batch.job;
    let desc = &job.plan.desc;
    let options = &job.plan.options;
    let supersample = options.supersample.max(1);
    Params {
        center: desc.center.to_array(),
        radius: desc.radius,
        frame: desc.frame,
        square: desc.square,
        supersample,
        grid: desc.grid,
        occlusion_rays: options.occlusion_rays,
        first_texel: batch.first_texel,
        texel_count: batch.texel_count,
        occlusion_range: options.occlusion_range,
        spacing: 2.0 * desc.radius / (desc.square * supersample) as f32,
        triangles: job.triangles,
        vertices: job.vertices,
        faces: job.faces,
        node_count: job.node_count,
        slot_count: batch.slots.len() as u32,
        visibility_rays: options.visibility_rays,
    }
}

/// The tracing shader's entry points, each with the bindings it uses.
#[derive(Clone, Copy)]
enum Kernel {
    Begin,
    Primary,
    Advance,
    Trace,
    TraceOcclusion,
    ShadeArgs,
    Resolve,
    ResolveOcclusion,
    Finish,
    Occlusion,
    Texels,
}

const KERNELS: [(Kernel, &str, bool, &[u32]); 11] = [
    (Kernel::Begin, "bake_begin", false, &[0, 4]),
    (Kernel::Primary, "bake_primary", false, &[0, 6, 9, 10]),
    (Kernel::Advance, "bake_advance", false, &[4, 12]),
    (
        Kernel::Trace,
        "bake_trace",
        false,
        &[0, 1, 2, 3, 4, 5, 7, 9, 10],
    ),
    (
        Kernel::TraceOcclusion,
        "bake_trace",
        true,
        &[0, 1, 2, 3, 4, 5, 7, 9, 10],
    ),
    (Kernel::ShadeArgs, "bake_shade_args", false, &[4, 13, 14]),
    (
        Kernel::Resolve,
        "bake_resolve",
        false,
        &[0, 2, 4, 6, 7, 8, 9, 10],
    ),
    (
        Kernel::ResolveOcclusion,
        "bake_resolve",
        true,
        &[0, 2, 4, 6, 7, 8, 9, 10],
    ),
    (Kernel::Finish, "bake_finish", false, &[4]),
    (Kernel::Occlusion, "bake_occlusion", false, &[0, 4, 6, 9]),
    (Kernel::Texels, "bake_texels", false, &[0, 2, 9, 10, 11]),
];

/// The pipelines and layouts, made when a renderer first bakes and kept.
struct Programs {
    kernels: Arc<MaterialKernels>,
    kernel_layout: wgpu::BindGroupLayout,
    binning_layout: wgpu::BindGroupLayout,
    tracing: Vec<wgpu::ComputePipeline>,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Programs {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: Option<SharedTemplateRegistry>,
    ) -> Self {
        let kernel_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor bake points"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let binning_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor bake binning"),
            entries: &[storage_entry(0, true), storage_entry(1, true)],
        });
        let kernels = Arc::new(MaterialKernels::new(
            device,
            queue,
            templates,
            BAKE_KERNEL,
            &kernel_layout,
            &binning_layout,
        ));
        let module = helio_core::shader::module_with(
            device,
            "Impostor bake tracing",
            helio_core::include_wgsl!("../../shaders/bake_trace.wgsl"),
            &super::TRACE_SNIPPETS,
        );
        let tracing = KERNELS
            .iter()
            .map(|&(_, entry, occlusion, _)| {
                let constants: &[(&str, f64)] = if occlusion {
                    &[("OCCLUSION", 1.0)]
                } else {
                    &[]
                };
                helio_core::shader::create_compute_pipeline(
                    device,
                    wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: None,
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants,
                            ..Default::default()
                        },
                        cache: None,
                    },
                )
            })
            .collect();
        Self {
            kernels,
            kernel_layout,
            binning_layout,
            tracing,
        }
    }
}

const IDLE: u8 = 0;
const STAGED: u8 = 1;
const RECORDED: u8 = 2;
const MAPPING: u8 = 3;
const MAPPED: u8 = 4;
const FAILED: u8 = 5;

/// A batch on its way through the GPU, and where it is read back.
struct Slot {
    params: wgpu::Buffer,
    texels: wgpu::Buffer,
    state_words: wgpu::Buffer,
    /// Of the size of the scene's demand table, and the words of tile request
    /// bitmap at its end.
    demand: Option<(wgpu::Buffer, usize)>,
    queued: Option<Queued>,
    state: Arc<AtomicU8>,
}

/// The buffers every batch works in, one batch after another.
struct Work {
    dispatch: MaterialDispatch,
    slots_table: Option<wgpu::Buffer>,
    state: wgpu::Buffer,
    queues: [wgpu::Buffer; 2],
    points: wgpu::Buffer,
    results: wgpu::Buffer,
    samples: wgpu::Buffer,
    blocked: wgpu::Buffer,
    texels: wgpu::Buffer,
    trace_args: wgpu::Buffer,
    shade_args: wgpu::Buffer,
    shade_header: wgpu::Buffer,
    kernel_group: wgpu::BindGroup,
    binning_group: wgpu::BindGroup,
    /// The bake's own demand buffer, of the size of the scene table's, and
    /// what resets it (all ones: unread).
    demand: Option<(wgpu::Buffer, wgpu::Buffer)>,
    /// The mesh uploaded, and its job.
    geometry: Option<(Arc<BakeJob>, wgpu::Buffer, wgpu::Buffer)>,
    readback: Vec<Slot>,
    /// The read-back slots staged for this frame, in order.
    staged: Vec<usize>,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

impl Slot {
    fn new(device: &wgpu::Device, texel_bytes: u64) -> Self {
        use wgpu::BufferUsages as Use;
        Self {
            params: buffer(
                device,
                "Impostor bake batch",
                PARAMS_BYTES as u64,
                Use::UNIFORM | Use::COPY_DST,
            ),
            texels: texel_readback(device, texel_bytes),
            state_words: buffer(
                device,
                "Impostor bake state read-back",
                STATE_BYTES,
                Use::MAP_READ | Use::COPY_DST,
            ),
            demand: None,
            queued: None,
            state: Arc::new(AtomicU8::new(IDLE)),
        }
    }

    /// Room for a batch of `texel_bytes`. Only for a slot nothing is mapping.
    fn fit(&mut self, device: &wgpu::Device, texel_bytes: u64) {
        if self.texels.size() < texel_bytes {
            self.texels = texel_readback(device, texel_bytes);
        }
    }
}

fn texel_readback(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    use wgpu::BufferUsages as Use;
    buffer(
        device,
        "Impostor bake texel read-back",
        size,
        Use::MAP_READ | Use::COPY_DST,
    )
}

impl Work {
    fn new(device: &wgpu::Device, programs: &Programs) -> Self {
        use wgpu::BufferUsages as Use;
        let rays = u64::from(RAYS);
        let samples = u64::from(PRIMARY_RAYS);
        let storage = |label, size| buffer(device, label, size, Use::STORAGE);
        let points = storage(
            "Impostor bake points",
            rays * std::mem::size_of::<BakePoint>() as u64,
        );
        let results = storage(
            "Impostor bake results",
            rays * std::mem::size_of::<BakeResult>() as u64,
        );
        let shade_header = storage("Impostor bake shade header", 16);
        let group = |label, layout, buffers: &[&wgpu::Buffer]| {
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let kernel_group = group(
            "Impostor bake points",
            &programs.kernel_layout,
            &[&shade_header, &points, &results],
        );
        let binning_group = group(
            "Impostor bake binning",
            &programs.binning_layout,
            &[&shade_header, &points],
        );
        let mut dispatch = MaterialDispatch::new(device, programs.kernels.clone(), 0);
        dispatch.bin_every_program();
        let readback = Vec::new();
        Self {
            dispatch,
            slots_table: None,
            state: buffer(
                device,
                "Impostor bake counters",
                STATE_BYTES,
                Use::STORAGE | Use::COPY_SRC,
            ),
            queues: [
                storage("Impostor bake rays", rays * QUEUE_BYTES),
                storage("Impostor bake rays", rays * QUEUE_BYTES),
            ],
            samples: storage("Impostor bake samples", samples * SAMPLE_BYTES),
            blocked: storage("Impostor bake occlusion", samples * 4),
            texels: buffer(
                device,
                "Impostor bake texels",
                samples * TEXEL_BYTES,
                Use::STORAGE | Use::COPY_SRC,
            ),
            trace_args: buffer(
                device,
                "Impostor bake trace dispatch",
                12,
                Use::STORAGE | Use::INDIRECT,
            ),
            shade_args: buffer(
                device,
                "Impostor bake shade dispatch",
                12,
                Use::STORAGE | Use::INDIRECT,
            ),
            shade_header,
            points,
            results,
            kernel_group,
            binning_group,
            demand: None,
            geometry: None,
            readback,
            staged: Vec::new(),
        }
    }

    fn in_flight(&self) -> bool {
        self.readback.iter().any(|s| s.queued.is_some())
    }

    /// Answers the slots whose read-back landed, and asks for the mapping of
    /// those recorded last frame (submitted by now).
    fn collect(&mut self) -> bool {
        let mut broken = false;
        for slot in &mut self.readback {
            match slot.state.load(Ordering::Acquire) {
                RECORDED => {
                    slot.state.store(MAPPING, Ordering::Release);
                    let buffers = [&slot.texels, &slot.state_words]
                        .into_iter()
                        .chain(slot.demand.as_ref().map(|d| &d.0));
                    let count = 2 + usize::from(slot.demand.is_some());
                    let pending = Arc::new(AtomicU8::new(count as u8));
                    for buffer in buffers {
                        let (state, pending) = (slot.state.clone(), pending.clone());
                        buffer
                            .slice(..)
                            .map_async(wgpu::MapMode::Read, move |result| {
                                if result.is_err() {
                                    state.store(FAILED, Ordering::Release);
                                } else if pending.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    let _ = state.compare_exchange(
                                        MAPPING,
                                        MAPPED,
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    );
                                }
                            });
                    }
                }
                MAPPED => {
                    let Some(queued) = slot.queued.take() else {
                        continue;
                    };
                    let answer = read(slot, queued.batch.texel_count as usize);
                    slot.texels.unmap();
                    slot.state_words.unmap();
                    if let Some((demand, _)) = &slot.demand {
                        demand.unmap();
                    }
                    slot.state.store(IDLE, Ordering::Release);
                    queued.answer(
                        answer.ok_or_else(|| "the bake's results could not be read".to_owned()),
                    );
                }
                FAILED => {
                    if let Some(queued) = slot.queued.take() {
                        queued.answer(Err("the bake's results could not be read".to_owned()));
                    }
                    broken = true;
                }
                _ => {}
            }
        }
        broken
    }
}

/// What a mapped slot found.
fn read(slot: &Slot, texels: usize) -> Option<BakeAnswer> {
    let texels = {
        let view = slot.texels.slice(..).get_mapped_range().ok()?;
        let all: &[helio_impostor_bake::Texel] = bytemuck::cast_slice(&view);
        all[..texels].to_vec()
    };
    let (unfinished, deepest) = {
        let view = slot.state_words.slice(..).get_mapped_range().ok()?;
        let words: &[u32] = bytemuck::cast_slice(&view);
        (words[LEFT_OFFSET], words[DEEPEST_OFFSET])
    };
    let (demand, tiles) = match &slot.demand {
        Some((buffer, tile_words)) => {
            let view = buffer.slice(..).get_mapped_range().ok()?;
            demand_of(bytemuck::cast_slice(&view), *tile_words)
        }
        None => Default::default(),
    };
    Some(BakeAnswer {
        texels,
        demand,
        tiles,
        unfinished,
        deepest,
    })
}

/// The textures a demand buffer's words name, and the tiles the tile request
/// bitmap of its last `tile_words` words names tiles (their page-table words).
fn demand_of(words: &[u32], tile_words: usize) -> (Vec<BakeDemand>, Vec<u32>) {
    let (words, tiles) = words.split_at(words.len().saturating_sub(tile_words));
    // A wanted tile clears its bit of the all-ones bitmap.
    let mut wanted = Vec::new();
    pulsar_scenedb::gpu::tile_pool::requested_words(tiles, &mut wanted);
    let demand = words
        .iter()
        .enumerate()
        .filter(|(_, &word)| word != helio_mats::TEXTURE_DEMAND_UNSEEN)
        .map(|(id, &word)| BakeDemand {
            id: id as u32,
            level: (word != helio_mats::TEXTURE_DEMAND_VACANT_NAMED).then(|| {
                (i64::from(word) - i64::from(helio_mats::TEXTURE_DEMAND_BIAS)).clamp(0, 255) as u8
            }),
        })
        .collect();
    (demand, wanted)
}

/// Traces the batches of an [`ImpostorRuntime`]: [`Self::prepare`] once a
/// frame, then [`Self::record`] if anything is [`Self::staged`].
pub struct Baker {
    templates: Option<SharedTemplateRegistry>,
    programs: Option<Programs>,
    work: Option<Work>,
}

impl Baker {
    /// `templates`: the materials' opaque registry (the built-ins without).
    pub fn new(templates: Option<SharedTemplateRegistry>) -> Self {
        Self {
            templates,
            programs: None,
            work: None,
        }
    }

    /// Whether batches wait to be recorded this frame.
    pub fn staged(&self) -> bool {
        self.work.as_ref().is_some_and(|w| !w.staged.is_empty())
    }

    /// Returns the staged batches to the front of `runtime`'s queue.
    pub fn unstage(&mut self, runtime: &ImpostorRuntime) {
        let Some(work) = &mut self.work else { return };
        for index in work.staged.drain(..).rev() {
            let slot = &mut work.readback[index];
            if let Some(queued) = slot.queued.take() {
                runtime.put_back(queued);
            }
            slot.state.store(IDLE, Ordering::Release);
        }
    }

    /// Answers the batches that came back and stages the next ones, writing
    /// their inputs through `write`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        write: impl Fn(&wgpu::Buffer, u64, &[u8]),
        runtime: &ImpostorRuntime,
    ) {
        // Nothing records between frames.
        self.unstage(runtime);
        if let Some(work) = &mut self.work {
            if work.collect() {
                // A slot's mapping state is unknown: start afresh.
                self.work = None;
            }
        }
        if !runtime.baking() {
            // A bake's buffers are not held between bakes.
            if self.work.as_ref().is_some_and(|w| !w.in_flight()) {
                self.work = None;
            }
            return;
        }
        let Some(first) = runtime.front_batch() else {
            return;
        };
        if let Some(reason) = first.refusal() {
            if let Some(queued) = runtime.take_batch(|_| true) {
                queued.answer(Err(reason));
            }
            return;
        }
        let templates = &self.templates;
        let programs = self
            .programs
            .get_or_insert_with(|| Programs::new(device, queue, templates.clone()));
        match programs.kernels.outstanding(device, &first.programs) {
            Ok(0) => {}
            // Compiling: a bake never takes the table-driven program in a
            // program's place.
            Ok(_) => return,
            Err(error) => {
                if let Some(queued) = runtime.take_batch(|_| true) {
                    queued.answer(Err(error));
                }
                return;
            }
        }
        let work = self.work.get_or_insert_with(|| Work::new(device, programs));
        // The batches of a submission share the mesh, the slots and the programs.
        let alike = |batch: &BakeBatch| {
            Arc::ptr_eq(&batch.job, &first.job)
                && batch.slots == first.slots
                && batch.programs == first.programs
                && batch.refusal().is_none()
        };
        let per_submission = runtime.bake_batches();
        let texel_bytes = u64::from(first.job.batch_texels()) * TEXEL_BYTES;
        while work.staged.len() < per_submission {
            let free = work.readback.iter().position(|s| s.queued.is_none());
            if free.is_none() && work.readback.len() >= SLOTS {
                break;
            }
            let Some(queued) = runtime.take_batch(alike) else {
                break;
            };
            let index = free.unwrap_or_else(|| {
                work.readback.push(Slot::new(device, texel_bytes));
                work.readback.len() - 1
            });
            let slot = &mut work.readback[index];
            slot.fit(device, texel_bytes);
            write(&slot.params, 0, bytemuck::bytes_of(&params(&queued.batch)));
            slot.queued = Some(queued);
            slot.state.store(STAGED, Ordering::Release);
            work.staged.push(index);
        }
        if work.staged.is_empty() {
            return;
        }
        use wgpu::BufferUsages as Use;
        if work
            .geometry
            .as_ref()
            .is_none_or(|(job, _, _)| !Arc::ptr_eq(job, &first.job))
        {
            let upload = |label, words: &[u32]| {
                let made = buffer(
                    device,
                    label,
                    (words.len().max(4) * 4) as u64,
                    Use::STORAGE | Use::COPY_DST,
                );
                write(&made, 0, bytemuck::cast_slice(words));
                made
            };
            let bvh = upload("Impostor bake BVH", &first.job.bvh);
            let mesh = upload("Impostor bake mesh", &first.job.mesh);
            work.geometry = Some((first.job.clone(), bvh, mesh));
        }
        let rows: Vec<[u32; 4]> = first
            .slots
            .iter()
            .map(|s| {
                let flags = u32::from(s.two_sided) | (u32::from(s.solid) << 1);
                [s.row, s.program, flags, 0]
            })
            .collect();
        let size = (rows.len() * 16) as u64;
        if work.slots_table.as_ref().is_none_or(|b| b.size() < size) {
            work.slots_table = Some(buffer(
                device,
                "Impostor bake slots",
                size,
                Use::STORAGE | Use::COPY_DST,
            ));
        }
        let table = work.slots_table.as_ref().expect("made above");
        write(table, 0, bytemuck::cast_slice(&rows));
        work.dispatch
            .set_programs(device, Some(&first.programs), |buffer, offset, bytes| {
                write(buffer, offset, bytes)
            });
    }

    /// Records the staged batches against the scene's material rows and
    /// textures.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        materials: (&wgpu::Buffer, MaterialTextureBindings<'_>),
    ) {
        let (Some(programs), Some(work)) = (&self.programs, &mut self.work) else {
            return;
        };
        let (rows, textures) = materials;
        let size = textures.demand.size();
        if work.demand.as_ref().is_none_or(|(d, _)| d.size() != size) {
            use wgpu::BufferUsages as Use;
            let unread = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor bake demand reset"),
                size,
                usage: Use::COPY_SRC,
                mapped_at_creation: true,
            });
            unread
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped at creation")
                .slice(..)
                .fill(u8::MAX);
            unread.unmap();
            let words = buffer(
                device,
                "Impostor bake demand",
                size,
                Use::STORAGE | Use::COPY_SRC | Use::COPY_DST,
            );
            work.demand = Some((words, unread));
        }
        let tile_words = helio_mats::demand_tile_words(device) as usize;
        for index in std::mem::take(&mut work.staged) {
            let slot = &mut work.readback[index];
            if slot.demand.as_ref().is_none_or(|(d, _)| d.size() != size) {
                let made = buffer(
                    device,
                    "Impostor bake demand read-back",
                    size,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                );
                slot.demand = Some((made, tile_words));
            }
            record_batch(device, cmds, programs, work, index, (rows, textures));
            work.readback[index]
                .state
                .store(RECORDED, Ordering::Release);
        }
    }
}

/// The bind group of `kernel` over the buffers of `bound` it uses.
fn bind(
    device: &wgpu::Device,
    programs: &Programs,
    kernel: Kernel,
    bound: &[&wgpu::Buffer; 15],
) -> wgpu::BindGroup {
    let pipeline = &programs.tracing[kernel as usize];
    let entries: Vec<_> = KERNELS[kernel as usize]
        .3
        .iter()
        .map(|&binding| wgpu::BindGroupEntry {
            binding,
            resource: bound[binding as usize].as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(KERNELS[kernel as usize].1),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn record_batch(
    device: &wgpu::Device,
    cmds: &mut CommandRecorder<'_>,
    programs: &Programs,
    work: &mut Work,
    index: usize,
    (rows, textures): (&wgpu::Buffer, MaterialTextureBindings<'_>),
) {
    let Work {
        dispatch,
        slots_table,
        state,
        queues,
        points,
        results,
        samples,
        blocked,
        texels,
        trace_args,
        shade_args,
        shade_header,
        kernel_group,
        binning_group,
        demand,
        geometry,
        readback,
        ..
    } = work;
    let slot = &readback[index];
    let (Some(queued), Some(table), Some((_, bvh, mesh)), Some((demand, unread))) =
        (&slot.queued, slots_table, geometry, demand)
    else {
        return;
    };
    let batch = &queued.batch;
    let per = batch.job.per_texel();
    let sample_count = batch.texel_count * per;
    let options = &batch.job.plan.options;
    // Occlusion and sky-visibility rays of a sample, traced together.
    let sample_rays = options.occlusion_rays + options.visibility_rays;
    let solid = batch.slots.iter().all(|s| s.solid);
    let layers = batch.layers.clamp(1, super::MAX_LAYERS);

    // The bind groups, reading queue `parity` and writing the other.
    let bound = |parity: usize| -> [&wgpu::Buffer; 15] {
        [
            &slot.params,
            bvh,
            mesh,
            table,
            state,
            &queues[parity],
            &queues[1 - parity],
            points,
            results,
            samples,
            blocked,
            texels,
            trace_args,
            shade_args,
            shade_header,
        ]
    };
    let one = |kernel, parity| bind(device, programs, kernel, &bound(parity));
    // What starts a phase writes queue 0, which its first layer reads.
    let begin = one(Kernel::Begin, 1);
    let primary = one(Kernel::Primary, 1);
    let advance = one(Kernel::Advance, 0);
    let shade = one(Kernel::ShadeArgs, 0);
    let finish = one(Kernel::Finish, 0);
    let pipeline = |kernel: Kernel| &programs.tracing[kernel as usize];

    cmds.copy_buffer_to_buffer(unread, 0, demand, 0, demand.size());
    let textures = MaterialTextureBindings { demand, ..textures };
    {
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Impostor bake rays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline(Kernel::Begin));
        pass.set_bind_group(0, Some(&begin), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(pipeline(Kernel::Primary));
        pass.set_bind_group(0, Some(&primary), &[]);
        pass.dispatch_workgroups(sample_count.div_ceil(64), 1, 1);
    }

    let mut trace_layers = |cmds: &mut CommandRecorder<'_>, occlusion: bool| {
        let (trace, resolve) = if occlusion {
            (Kernel::TraceOcclusion, Kernel::ResolveOcclusion)
        } else {
            (Kernel::Trace, Kernel::Resolve)
        };
        // Solid faces block light in the trace itself: nothing to evaluate,
        // and no ray goes on.
        let evaluate = !(occlusion && solid);
        let layers = if solid { 1 } else { layers };
        let traces = [one(trace, 0), one(trace, 1)];
        let resolves = [one(resolve, 0), one(resolve, 1)];
        for layer in 0..layers as usize {
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Impostor bake trace"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline(Kernel::Advance));
                pass.set_bind_group(0, Some(&advance), &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(pipeline(trace));
                pass.set_bind_group(0, Some(&traces[layer % 2]), &[]);
                pass.dispatch_workgroups_indirect(trace_args, 0);
                pass.set_pipeline(pipeline(Kernel::ShadeArgs));
                pass.set_bind_group(0, Some(&shade), &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            if !evaluate {
                continue;
            }
            dispatch.record(
                device,
                cmds,
                MaterialPoints {
                    capacity: u64::from(RAYS),
                    kernel: kernel_group,
                    binning: binning_group,
                    dispatch: shade_args,
                },
                Some((rows, textures)),
            );
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor bake resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline(resolve));
            pass.set_bind_group(0, Some(&resolves[layer % 2]), &[]);
            pass.dispatch_workgroups_indirect(shade_args, 0);
        }
    };

    trace_layers(cmds, false);
    if sample_rays > 0 {
        let occlusion = one(Kernel::Occlusion, 1);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor bake occlusion rays"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline(Kernel::Finish));
            pass.set_bind_group(0, Some(&finish), &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(pipeline(Kernel::Occlusion));
            pass.set_bind_group(0, Some(&occlusion), &[]);
            pass.dispatch_workgroups(sample_count.div_ceil(64), 1, 1);
        }
        trace_layers(cmds, true);
    }
    let resolve_texels = one(Kernel::Texels, 0);
    {
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Impostor bake texels"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline(Kernel::Finish));
        pass.set_bind_group(0, Some(&finish), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(pipeline(Kernel::Texels));
        pass.set_bind_group(0, Some(&resolve_texels), &[]);
        pass.dispatch_workgroups(batch.texel_count.div_ceil(64), 1, 1);
    }
    cmds.copy_buffer_to_buffer(
        texels,
        0,
        &slot.texels,
        0,
        u64::from(batch.texel_count) * TEXEL_BYTES,
    );
    cmds.copy_buffer_to_buffer(state, 0, &slot.state_words, 0, STATE_BYTES);
    if let Some((into, _)) = &slot.demand {
        cmds.copy_buffer_to_buffer(demand, 0, into, 0, into.size());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demand_words_decode_to_levels() {
        let bias = helio_mats::TEXTURE_DEMAND_BIAS as u32;
        let words = [
            helio_mats::TEXTURE_DEMAND_UNSEEN,
            bias + 3,
            helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
            bias - 2,
            u32::MAX,
            u32::MAX - 4,
        ];
        assert!(demand_of(&words[..5], 1).1.is_empty());
        let (demand, tiles) = demand_of(&words, 2);
        // The clear bit of the last word, as a table word.
        assert_eq!(tiles, [34]);
        assert_eq!(
            demand,
            [
                BakeDemand {
                    id: 1,
                    level: Some(3)
                },
                BakeDemand { id: 2, level: None },
                BakeDemand {
                    id: 3,
                    level: Some(0)
                },
            ]
        );
    }

    #[test]
    fn the_kernels_are_in_their_order() {
        for (index, (kernel, ..)) in KERNELS.iter().enumerate() {
            assert_eq!(*kernel as usize, index);
        }
    }
}
