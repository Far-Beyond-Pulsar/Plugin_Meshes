//! The casters of a layer each serviced face can see (`caster_cull.wgsl`): up to
//! [`CULL_REGIONS`] faces a frame get their own compacted indirect list, so a
//! face runs only the vertices of casters its frustum reaches. A face without a
//! region (more faces than regions, or no indirect count on the
//! device) draws the whole list, which gives the same depth.
//!
//! The same pass chooses, per face, the casters drawn from a proxy instead
//! (`helio_mesh_api::ShadowProxies`: a mesh's impostor) and lists them by
//! proxy slot, and the ones cast from their clusters
//! (`helio_mesh_api::ClusterCasterDrawer`), which it marks by object row.

use bytemuck::{Pod, Zeroable};
use helio_mesh_api::DRAW_INDEXED_INDIRECT_STRIDE as RECORD_BYTES;
use helio_mesh_api::{ShadowProxyDrawer, ShadowProxyFace, ShadowProxyState};

/// Faces culled in one frame: the sun's cascades and as many rebuilds again.
pub(crate) const CULL_REGIONS: usize = 8;
const WORKGROUP: u64 = 64;
/// Bytes of one slot's `DrawIndirectArgs`.
const ARGS_BYTES: u64 = 16;
const BINDINGS: u32 = 17;
/// Storage buffers a shader stage must allow for the cull.
pub(crate) const STORAGE_BUFFERS: u32 = BINDINGS - 1;
const UNIFORM: u32 = 0;
const FIRST_WRITTEN: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Jobs {
    capacity: u32,
    count: u32,
    slots: u32,
    vertices: u32,
    view_height: f32,
    switch_pixels: f32,
    min_texels: f32,
    live: u32,
    clusters: u32,
    _pad: [u32; 3],
    faces: [[u32; 4]; CULL_REGIONS],
}

/// A face asking for a list.
#[derive(Clone, Copy)]
pub(crate) struct CullFace {
    pub face: usize,
    /// The face-dirty bit its list is gated on; 0: rebuilt regardless.
    pub gate: u32,
    /// The slice of the casters to list and how many there are (`spread`);
    /// `(0, 1)`: all of them.
    pub slice: (u32, u32),
}

/// Triangles of one unit of a region's triangle count (`TRIANGLE_UNIT`).
const TRIANGLE_UNIT: u64 = 64;
/// The draw counts of every region, then their triangle counts, then the
/// instances listed as proxies.
const COUNT_WORDS: u64 = 3 * CULL_REGIONS as u64;

/// A copy of the counts on its way to the CPU, with the faces of its regions
/// and whether each list was built regardless of the dirty bits.
struct Measure {
    buffer: helio_core::gpu_cache::PooledBuffer,
    faces: Vec<(usize, bool)>,
    ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    mapping: bool,
}

/// What a frame's cull reads; a change of any buffer rebuilds the group.
pub(crate) struct CullInputs<'a> {
    pub shadow_matrices: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub coordinate_spaces: &'a wgpu::Buffer,
    pub casters: &'a wgpu::Buffer,
    pub batch_counts: &'a wgpu::Buffer,
    pub face_dirty: &'a wgpu::Buffer,
    pub face_pages: &'a wgpu::Buffer,
    pub camera: &'a wgpu::Buffer,
    /// The representation rows; `None`: no caster has a proxy.
    pub representation: Option<&'a wgpu::Buffer>,
    pub display_height: u32,
    /// `ShadowBudget::min_caster_texels`.
    pub min_texels: f32,
    /// The word of `batch_counts` with how many of `casters` are live.
    pub live: u32,
    /// Object rows whose virtualised instances cast from their clusters
    /// instead; 0: none do.
    pub cluster_rows: u32,
}

const KEY: usize = 12;

struct Lists {
    culled: wgpu::Buffer,
    proxy_args: wgpu::Buffer,
    proxy_visible: wgpu::Buffer,
    group: wgpu::BindGroup,
    key: [wgpu::Buffer; KEY],
    capacity: u32,
    regions: u32,
    slots: u32,
}

pub(crate) struct CasterCull {
    pipeline: helio_core::shader::DeferredCompute,
    proxy_layout: helio_core::shader::DeferredCompute,
    proxy_list: helio_core::shader::DeferredCompute,
    layout: wgpu::BindGroupLayout,
    jobs: wgpu::Buffer,
    counts: wgpu::Buffer,
    proxy_texels: wgpu::Buffer,
    /// A word an object row, `cluster_casters`; cleared each frame it is used.
    cluster_casters: wgpu::Buffer,
    cluster_rows: u32,
    /// Stands in for the representation rows when the scene has none.
    no_representation: wgpu::Buffer,
    texels: Vec<u32>,
    written_texels: Vec<u32>,
    state: ShadowProxyState,
    /// The traced casters' sun, or a zero stand-in (nothing traced).
    traced_sun: Option<wgpu::Buffer>,
    no_traced_sun: wgpu::Buffer,
    lists: Option<Lists>,
    /// The faces with a region this frame, in region order.
    faces: Vec<usize>,
    /// Which of them were culled whatever the dirty bits say.
    ungated: Vec<bool>,
    /// Regions this cull is ever asked for.
    wanted: u32,
    /// Whether its triangle counts are read back ([`Self::measured`]).
    measures: bool,
    readbacks: helio_core::gpu_cache::ReadbackPool,
    measure: Option<Measure>,
    /// Instances drawn from a proxy into the faces of the last measured cull.
    pub proxy_casters: u64,
}

/// One face's compacted list.
pub(crate) struct CulledList<'a> {
    pub indirect: &'a wgpu::Buffer,
    /// First record of the face's region.
    pub first: u32,
    pub capacity: u32,
    pub count: helio_mesh_api::GpuDrawCount<'a>,
}

/// The proxy lists of this frame's regions.
pub(crate) struct ProxyLists<'a> {
    pub visible: &'a wgpu::Buffer,
    pub args: &'a wgpu::Buffer,
    pub slots: u32,
}

impl CasterCull {
    /// A cull of at most `wanted` faces a frame (up to [`CULL_REGIONS`]).
    /// `measures`: its faces' triangles are read back for [`Self::measured`].
    pub fn new(device: &wgpu::Device, wanted: usize, measures: bool) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Shadow/CasterCull",
            helio_core::include_wgsl!("../shaders/caster_cull.wgsl"),
            &[
                helio_light_api::SHADOW_ATLAS_SNIPPET,
                helio_light_api::SHADOW_LOOKUP_SNIPPET,
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::FRUSTUM_SNIPPET,
                helio_mesh_api::REPRESENTATION_ROWS_SNIPPET,
                helio_mesh_api::REPRESENTATION_SNIPPET,
                helio_mesh_api::SHADOW_PROXY_RULE_SNIPPET,
                helio_mesh_api::TRACED_SHADOWS_SNIPPET,
                helio_mesh_api::SHADOW_PAGES_SNIPPET,
            ],
        );
        let entries: Vec<_> = (0..BINDINGS)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match binding {
                        UNIFORM => wgpu::BufferBindingType::Uniform,
                        b => wgpu::BufferBindingType::Storage {
                            read_only: b < FIRST_WRITTEN,
                        },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow/CasterCull BGL"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow/CasterCull PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let [pipeline, proxy_layout, proxy_list] =
            ["cull", "proxy_lay_out", "proxy_list"].map(|entry| {
                helio_core::shader::create_compute_pipeline_deferred(
                    device,
                    wgpu::ComputePipelineDescriptor {
                        label: Some("Shadow/CasterCull Pipeline"),
                        layout: Some(&pipeline_layout),
                        module: &shader,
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
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        Self {
            pipeline,
            proxy_layout,
            proxy_list,
            layout,
            jobs: buffer(
                "Shadow/CasterCull jobs",
                std::mem::size_of::<Jobs>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            counts: buffer(
                "Shadow/CasterCull counts",
                COUNT_WORDS * 4,
                storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
            ),
            proxy_texels: buffer("Shadow/CasterCull proxy texels", 4, storage),
            cluster_casters: buffer("Shadow/CasterCull cluster casters", 4, storage),
            cluster_rows: 0,
            no_representation: buffer("Shadow/CasterCull no representation", 4, storage),
            texels: Vec::new(),
            written_texels: Vec::new(),
            state: Default::default(),
            traced_sun: None,
            no_traced_sun: buffer("Shadow/CasterCull no traced sun", 32, storage),
            lists: None,
            faces: Vec::with_capacity(CULL_REGIONS),
            ungated: Vec::with_capacity(CULL_REGIONS),
            wanted: wanted.min(CULL_REGIONS) as u32,
            measures,
            readbacks: helio_core::gpu_cache::ReadbackPool::new("Shadow caster triangles"),
            measure: None,
            proxy_casters: 0,
        }
    }

    /// Takes what a finished readback measured: per face, the triangles of the
    /// casters its frustum reached. Never waits.
    pub fn measured(&mut self, triangles: &mut [u64]) {
        let Some(measure) = self.measure.as_mut() else {
            return;
        };
        if !measure.mapping {
            measure
                .buffer
                .map_read(std::sync::Arc::clone(&measure.ready));
            measure.mapping = true;
            return;
        }
        if !measure.ready.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        if let Ok(bytes) = measure.buffer.slice(..COUNT_WORDS * 4).get_mapped_range() {
            let word = |at: usize| {
                u32::from_le_bytes([
                    bytes[at * 4],
                    bytes[at * 4 + 1],
                    bytes[at * 4 + 2],
                    bytes[at * 4 + 3],
                ])
            };
            self.proxy_casters = (0..measure.faces.len())
                .map(|region| u64::from(word(2 * CULL_REGIONS + region)))
                .sum();
            for (region, &(face, ungated)) in measure.faces.iter().enumerate() {
                let units = word(CULL_REGIONS + region);
                // A gated list of a face that turned out clean measured nothing.
                if units > 0 || ungated {
                    if let Some(held) = triangles.get_mut(face) {
                        *held = u64::from(units) * TRIANGLE_UNIT;
                    }
                }
            }
        }
        measure.buffer.unmap();
        self.measure = None;
    }

    /// What the proxies are this frame ([`ShadowProxyDrawer::slots`]);
    /// the default when there are none. Called before [`Self::prepare`].
    pub fn proxies(&mut self, drawer: Option<&dyn ShadowProxyDrawer>) -> ShadowProxyState {
        self.texels.clear();
        self.state = drawer.map_or_else(Default::default, |d| d.slots(&mut self.texels));
        if (self.state.switch_size.0 <= 0.0 && !self.state.traced)
            || self.texels.iter().all(|&t| t == 0)
        {
            self.texels.clear();
        }
        self.traced_sun = drawer
            .filter(|_| self.state.traced && !self.texels.is_empty())
            .and_then(|d| d.traced_sun());
        self.state
    }

    /// Sizes the lists for this frame's casters and writes the jobs of
    /// `faces`, most important first. Faces past the regions get none.
    pub fn prepare(
        &mut self,
        ctx: &mut helio_core::PassContext,
        inputs: CullInputs<'_>,
        faces: impl Iterator<Item = CullFace>,
    ) {
        self.faces.clear();
        self.ungated.clear();
        let capacity = (inputs.casters.size() / RECORD_BYTES) as u32;
        let region_bytes = u64::from(capacity) * RECORD_BYTES;
        if region_bytes == 0 {
            return;
        }
        let limit = ctx.device.limits().max_storage_buffer_binding_size;
        let regions = (limit / region_bytes).min(u64::from(self.wanted)) as u32;
        let slots = if inputs.representation.is_some() {
            self.texels.len() as u32
        } else {
            0
        };
        let mut jobs = Jobs {
            capacity,
            slots,
            vertices: self.state.vertices,
            view_height: inputs.display_height as f32,
            switch_pixels: self.state.switch_size.0,
            min_texels: inputs.min_texels,
            live: inputs.live,
            clusters: inputs.cluster_rows,
            ..Default::default()
        };
        for face in faces.take(regions as usize) {
            jobs.faces[self.faces.len()] =
                [face.face as u32, face.gate, face.slice.0, face.slice.1];
            self.faces.push(face.face);
            self.ungated.push(face.gate == 0);
        }
        if self.faces.is_empty() {
            return;
        }
        jobs.count = self.faces.len() as u32;
        self.cluster_rows = inputs.cluster_rows;
        let marks = u64::from(inputs.cluster_rows) * 4;
        if self.cluster_casters.size() < marks {
            self.cluster_casters = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Shadow/CasterCull cluster casters"),
                size: marks.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        ctx.write_buffer(&self.jobs, 0, bytemuck::bytes_of(&jobs));
        if slots > 0 {
            let bytes = u64::from(slots) * 4;
            if self.proxy_texels.size() < bytes {
                self.proxy_texels = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Shadow/CasterCull proxy texels"),
                    size: bytes.next_power_of_two(),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.written_texels.clear();
            }
            if self.written_texels != self.texels {
                ctx.write_buffer(&self.proxy_texels, 0, bytemuck::cast_slice(&self.texels));
                self.written_texels.clone_from(&self.texels);
            }
        }
        let key = [
            inputs.shadow_matrices,
            inputs.instances,
            inputs.coordinate_spaces,
            inputs.casters,
            inputs.batch_counts,
            inputs.face_dirty,
            inputs.camera,
            inputs.representation.unwrap_or(&self.no_representation),
            &self.proxy_texels,
            self.traced_sun.as_ref().unwrap_or(&self.no_traced_sun),
            inputs.face_pages,
            // The one written input: bound last.
            &self.cluster_casters,
        ]
        .map(wgpu::Buffer::clone);
        if self.lists.as_ref().is_none_or(|l| {
            l.key != key || l.regions != regions || l.capacity != capacity || l.slots < slots
        }) {
            let buffer = |label, size, usage| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let indirect = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT;
            let held = slots.max(1);
            let culled = buffer(
                "Shadow/CasterCull lists",
                u64::from(regions) * region_bytes,
                indirect,
            );
            let proxy_args = buffer(
                "Shadow/CasterCull proxy draws",
                u64::from(regions) * u64::from(held) * ARGS_BYTES,
                indirect | wgpu::BufferUsages::COPY_DST,
            );
            // One word a record where proxies exist.
            let listed = if slots > 0 {
                u64::from(regions) * u64::from(capacity)
            } else {
                1
            };
            let proxy_visible = buffer(
                "Shadow/CasterCull proxy lists",
                listed * 4,
                wgpu::BufferUsages::STORAGE,
            );
            let entries: Vec<_> = std::iter::once(&self.jobs)
                .chain(&key[..KEY - 1])
                .chain([&culled, &self.counts, &proxy_args, &proxy_visible])
                .chain(&key[KEY - 1..])
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadow/CasterCull group"),
                layout: &self.layout,
                entries: &entries,
            });
            self.lists = Some(Lists {
                culled,
                proxy_args,
                proxy_visible,
                group,
                key,
                capacity,
                regions,
                slots: held,
            });
        }
    }

    /// Records the cull of the prepared faces.
    pub fn record(&mut self, device: &wgpu::Device, cmds: &mut helio_core::CommandRecorder) {
        let Some(lists) = self.lists.as_ref().filter(|_| !self.faces.is_empty()) else {
            return;
        };
        cmds.clear_buffer(&self.counts, 0, None);
        if self.cluster_rows > 0 {
            let marks = u64::from(self.cluster_rows) * 4;
            cmds.clear_buffer(&self.cluster_casters, 0, Some(marks));
        }
        let proxies = !self.written_texels.is_empty() && !self.texels.is_empty();
        if proxies {
            cmds.clear_buffer(&lists.proxy_args, 0, None);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Shadow/CasterCull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &lists.group, &[]);
            let groups = u64::from(lists.capacity).div_ceil(WORKGROUP) as u32;
            let faces = self.faces.len() as u32;
            pass.dispatch_workgroups(groups, faces, 1);
            if proxies {
                pass.set_pipeline(&self.proxy_layout);
                pass.dispatch_workgroups(1, faces, 1);
                pass.set_pipeline(&self.proxy_list);
                pass.dispatch_workgroups(groups, faces, 1);
            }
        }
        // One measurement in flight.
        if self.measures && self.measure.is_none() {
            let buffer = self.readbacks.get(device, COUNT_WORDS * 4);
            cmds.copy_buffer_to_buffer(&self.counts, 0, &buffer, 0, COUNT_WORDS * 4);
            self.measure = Some(Measure {
                buffer,
                faces: self
                    .faces
                    .iter()
                    .copied()
                    .zip(self.ungated.iter().copied())
                    .collect(),
                ready: Default::default(),
                mapping: false,
            });
        }
    }

    /// The faces given a region this frame, in region order, and the buffer of
    /// how many draws each region kept (one `u32` a region).
    pub fn regions(&self) -> (&[usize], &wgpu::Buffer) {
        (&self.faces, &self.counts)
    }

    /// This frame's proxy lists, if any caster may have a proxy.
    pub fn proxy_lists(&self) -> Option<ProxyLists<'_>> {
        let lists = self.lists.as_ref()?;
        (!self.faces.is_empty() && !self.texels.is_empty()).then_some(ProxyLists {
            visible: &lists.proxy_visible,
            args: &lists.proxy_args,
            slots: self.texels.len() as u32,
        })
    }

    /// Where `face`'s proxy draws start, if it was given a region this frame.
    pub fn proxy_face(&self, face: usize, face_offset: u32) -> Option<ShadowProxyFace> {
        let region = self.faces.iter().position(|&f| f == face)?;
        Some(ShadowProxyFace {
            face_offset,
            args_offset: region as u64 * self.texels.len() as u64 * ARGS_BYTES,
        })
    }

    /// The casters `face` draws from their clusters, as the words of the object
    /// rows and the face's bit in them; `None`: the face's list has them all.
    pub fn cluster_casters(&self, face: usize) -> Option<(&wgpu::Buffer, u32)> {
        let region = self.faces.iter().position(|&f| f == face)?;
        (self.cluster_rows > 0).then_some((&self.cluster_casters, 1 << region))
    }

    /// `face`'s list, if it was given a region this frame.
    pub fn list(&self, face: usize) -> Option<CulledList<'_>> {
        let lists = self.lists.as_ref()?;
        let region = self.faces.iter().position(|&f| f == face)?;
        Some(CulledList {
            indirect: &lists.culled,
            first: region as u32 * lists.capacity,
            capacity: lists.capacity,
            count: helio_mesh_api::GpuDrawCount {
                buffer: &self.counts,
                offset: region as u64 * 4,
            },
        })
    }
}
