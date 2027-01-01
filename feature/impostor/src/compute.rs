//! The compute march (`impostors.march_path`): the drawer's other way to draw
//! the same impostor lists. Instances are binned into 8 x 8 pixel tiles, each
//! pixel marches its tile's list nearest first and stops at the first that can
//! no longer be in front (`impostor_compute.wgsl`), and a fullscreen draw
//! shades each covered pixel once into the G-buffer
//! (`impostor_resolve.wgsl`). Every resident atlas is bound at once, through
//! texture binding arrays: without them, or with more atlases than an array
//! holds, the raster drawer draws.

use std::num::NonZeroU32;
use std::sync::Arc;

use helio_core::PassContext;

use crate::lazy::Lazy;
use crate::pass::{buffer_entry, Draws, ARGS_BYTES};
use crate::settings::ImpostorCompute;
use crate::{AtlasGpu, GpuImpostorDesc, ImpostorMarch, MAX_SLOTS};

/// The most atlases bound at once.
const MOST_ATLASES: u32 = 128;
/// Pixels of a screen tile's side (`TILE`).
const TILE: u32 = 8;
/// The most instances a tile lists (`MOST_SORTED`).
pub(crate) const MOST_PER_TILE: u32 = 1024;
/// Words of `state` before the running counts (`STATE_DRAWS`).
const STATE_DRAWS: u64 = 4;
/// Storage buffers the march stage binds.
const STORAGE_BUFFERS: u32 = 11;

const ITEM_BYTES: u64 = 32;
const DESC_BYTES: u64 = std::mem::size_of::<GpuImpostorDesc>() as u64;
const ROW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::GpuInstanceData>() as u64;

/// What the march counts, each with the shader's override for its slot: the
/// instances binned, their tile references and what the bounds left out.
pub const COMPUTE_COUNTS: [(&str, &str); 3] = [
    ("STAT_COMPUTE_ITEMS", "meshes.impostor.compute_instances"),
    ("STAT_COMPUTE_REFS", "meshes.impostor.compute_tile_refs"),
    ("STAT_COMPUTE_DROPPED", "meshes.impostor.compute_dropped"),
];

/// The array length the compute march uses on `device`; `None` where it cannot
/// run.
pub fn array_length(device: &wgpu::Device) -> Option<u32> {
    if cfg!(target_arch = "wasm32")
        || !device
            .features()
            .contains(helio_core::TEXTURE_BINDING_ARRAYS)
    {
        return None;
    }
    let limits = device.limits();
    let length = MOST_ATLASES
        .min(limits.max_binding_array_elements_per_shader_stage / 4)
        .min(
            limits
                .max_sampled_textures_per_shader_stage
                .saturating_sub(1)
                / 4,
        );
    (length > 0 && limits.max_storage_buffers_per_shader_stage >= STORAGE_BUFFERS).then_some(length)
}

/// The march's source over arrays of `length` atlases.
fn march_stack(length: u32) -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        include_str!("../../../api/src/shaders/impostor_view_mapping.wgsl"),
        include_str!("../shaders/impostor_views.wgsl"),
        include_str!("../shaders/impostor_bindings_array.wgsl")
            .replace("IMPOSTOR_ARRAY_LENGTH", &length.to_string()),
        include_str!("../shaders/impostor_march.wgsl"),
        include_str!("../shaders/impostor_ray.wgsl"),
        include_str!("../shaders/impostor_proxy.wgsl"),
    )
}

/// The compute march's shader as given to the shader loader.
pub fn march_source(length: u32) -> String {
    format!(
        "enable wgpu_binding_array;\n{}\n{}",
        include_str!("../shaders/impostor_compute.wgsl"),
        march_stack(length)
    )
}

/// The resolve's shader as given to the shader loader.
pub fn resolve_source(length: u32) -> String {
    format!(
        "enable wgpu_binding_array;\n{}\n{}\n{}\n{}",
        include_str!("../shaders/impostor_draw.wgsl"),
        include_str!("../shaders/impostor_gbuffer.wgsl"),
        include_str!("../shaders/impostor_resolve.wgsl"),
        march_stack(length)
    )
}

/// One list of instances to draw.
pub(crate) struct Source<'a> {
    pub instances: &'a wgpu::Buffer,
    pub visible: &'a wgpu::Buffer,
    pub args: &'a wgpu::Buffer,
    /// Atlas slots and depth bands of `args`.
    pub slots: u32,
    pub bands: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    tiles: [u32; 2],
    slot_count: u32,
    bands: u32,
    max_instances: u32,
    max_refs: u32,
    max_per_tile: u32,
    _pad: u32,
}

/// The stages' pipelines and layouts.
struct ComputeKit {
    /// Of `cs_prepare`, `cs_gather`, `cs_layout`, `cs_fill`, `cs_march`.
    layouts: [wgpu::BindGroupLayout; 5],
    pipelines: [wgpu::ComputePipeline; 5],
    atlas_layout: wgpu::BindGroupLayout,
    march_atlas_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    resolve: wgpu::RenderPipeline,
}

fn atlas_array_layout(
    device: &wgpu::Device,
    visibility: wgpu::ShaderStages,
    length: u32,
) -> wgpu::BindGroupLayout {
    let entry = |binding, ty, count| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count,
    };
    let texture = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    // Map 0, the colour map, is layered (`crate::map_view`).
    let layered = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2Array,
        multisampled: false,
    };
    let mut entries: Vec<_> = (0..4)
        .map(|map| {
            let ty = if map == 0 { layered } else { texture };
            entry(map, ty, NonZeroU32::new(length))
        })
        .collect();
    entries.push(entry(
        4,
        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        None,
    ));
    entries.push(buffer_entry(5, visibility, read));
    entries.push(buffer_entry(6, visibility, read));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Impostor Atlases"),
        entries: &entries,
    })
}

impl ComputeKit {
    fn new(
        device: &wgpu::Device,
        length: u32,
        view: helio_core::view::ViewDescription,
        march: ImpostorMarch,
        stats: &helio_core::stats::FrameStats,
    ) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let uniform = wgpu::BufferBindingType::Uniform;
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let buffers = |list: &[(u32, wgpu::BufferBindingType)]| -> Vec<wgpu::BindGroupLayoutEntry> {
            list.iter()
                .map(|&(binding, ty)| buffer_entry(binding, cs, ty))
                .collect()
        };
        let depth = wgpu::BindGroupLayoutEntry {
            binding: 17,
            visibility: cs,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mut marching = buffers(&[
            (0, read),
            (1, uniform),
            (2, read),
            (4, read),
            (6, uniform),
            (10, read),
            (14, write),
            (15, write),
            (16, write),
            (20, read),
            (30, read),
        ]);
        marching.push(depth);
        let layouts = [
            layout(
                "Impostor Compute Prepare",
                &buffers(&[
                    (6, uniform),
                    (9, read),
                    (10, read),
                    (13, write),
                    (19, write),
                ]),
            ),
            layout(
                "Impostor Compute Gather",
                &buffers(&[
                    (0, read),
                    (1, uniform),
                    (4, read),
                    (6, uniform),
                    (7, read),
                    (8, read),
                    (9, read),
                    (10, read),
                    (11, write),
                    (12, write),
                    (13, write),
                    (14, write),
                    (20, read),
                ]),
            ),
            layout(
                "Impostor Compute Layout",
                &buffers(&[
                    (6, uniform),
                    (13, write),
                    (14, write),
                    (19, write),
                    (32, write),
                ]),
            ),
            layout(
                "Impostor Compute Fill",
                &buffers(&[
                    (6, uniform),
                    (12, write),
                    (13, write),
                    (14, write),
                    (15, write),
                ]),
            ),
            layout("Impostor Compute March", &marching),
        ];
        let atlas_layout = atlas_array_layout(device, cs, length);

        let mut constants = stats.slot_constants(&COMPUTE_COUNTS);
        constants.push((
            helio_frame_api::view::CLIP_CONSTANT,
            f64::from(u8::from(view.clipped)),
        ));
        constants.extend(march.constants());
        let module = helio_core::shader::module_with(
            device,
            "Impostor Compute March",
            march_source(length).as_str(),
            crate::pass::snippets(),
        );
        let entries = [
            "cs_prepare",
            "cs_gather",
            "cs_layout",
            "cs_fill",
            "cs_march",
        ];
        let pipelines = std::array::from_fn(|stage| {
            let groups = [Some(&layouts[stage]), Some(&atlas_layout)];
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entries[stage]),
                // Only the march samples the atlases.
                bind_group_layouts: &groups[..if stage == 4 { 2 } else { 1 }],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entries[stage]),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entries[stage]),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        // The sort writes what it reads of the workgroup's memory.
                        zero_initialize_workgroup_memory: false,
                    },
                    cache: None,
                },
            )
        });

        let resolve_layout = layout(
            "Impostor Resolve",
            &[
                (0, read),
                (1, uniform),
                (2, read),
                (4, read),
                (5, read),
                (10, read),
                (20, read),
                (30, read),
                (31, read),
            ]
            .map(|(binding, ty)| buffer_entry(binding, fs, ty)),
        );
        let march_atlas_layout = atlas_array_layout(device, fs, length);
        let mut constants = vec![(
            helio_frame_api::view::CLIP_CONSTANT,
            f64::from(u8::from(view.clipped)),
        )];
        constants.extend(march.constants());
        let module = helio_core::shader::module_with(
            device,
            "Impostor Resolve",
            resolve_source(length).as_str(),
            crate::pass::snippets(),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Resolve"),
            bind_group_layouts: &[Some(&resolve_layout), Some(&march_atlas_layout)],
            immediate_size: 0,
        });
        let targets = helio_frame_api::gbuffer::color_targets();
        let resolve = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Impostor Resolve"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_resolve"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_resolve"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            layouts,
            pipelines,
            atlas_layout,
            march_atlas_layout,
            resolve_layout,
            resolve,
        }
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

/// The frame's working buffers, for a screen size.
struct Frame {
    screen: [u32; 2],
    max_instances: u32,
    rows: wgpu::Buffer,
    items: wgpu::Buffer,
    state: wgpu::Buffer,
    tile_data: wgpu::Buffer,
    refs: wgpu::Buffer,
    visibility: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    /// Bound for the counts where the graph has none.
    no_stats: wgpu::Buffer,
}

impl Frame {
    fn new(device: &wgpu::Device, screen: [u32; 2], settings: ImpostorCompute) -> Self {
        let storage = wgpu::BufferUsages::STORAGE;
        let cleared = storage | wgpu::BufferUsages::COPY_DST;
        let limits = device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let max_instances = u64::from(settings.max_instances).min(most / ROW_BYTES) as u32;
        let tiles = u64::from(screen[0].div_ceil(TILE)) * u64::from(screen[1].div_ceil(TILE));
        Self {
            screen,
            max_instances,
            rows: buffer(
                device,
                "Impostor Compute Rows",
                u64::from(max_instances) * ROW_BYTES,
                storage,
            ),
            items: buffer(
                device,
                "Impostor Compute Items",
                u64::from(max_instances) * ITEM_BYTES,
                storage,
            ),
            state: buffer(
                device,
                "Impostor Compute State",
                (STATE_DRAWS
                    + u64::from(MAX_SLOTS) * u64::from(helio_mesh_api::IMPOSTOR_MAX_BANDS)
                    + 1)
                    * 4,
                cleared,
            ),
            tile_data: buffer(device, "Impostor Compute Tiles", 3 * tiles * 4, cleared),
            refs: buffer(
                device,
                "Impostor Compute Refs",
                u64::from(settings.max_refs) * 4,
                storage,
            ),
            visibility: buffer(
                device,
                "Impostor Compute Visibility",
                u64::from(screen[0]) * u64::from(screen[1]) * 8,
                storage,
            ),
            dispatch: buffer(
                device,
                "Impostor Compute Dispatch",
                12,
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            no_stats: buffer(
                device,
                "Impostor Compute No Stats",
                u64::from(helio_core::stats::CAPACITY) * 4,
                storage,
            ),
        }
    }
}

/// The resident atlases as the march binds them.
struct Atlases {
    /// Per bound atlas: its slot, which textures, and whether its occupancy was
    /// recorded when it was copied.
    key: Vec<(u32, usize, bool)>,
    table: wgpu::Buffer,
    descs: wgpu::Buffer,
    march: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
}

pub(crate) struct ComputeMarch {
    settings: ImpostorCompute,
    length: u32,
    kit: Lazy<ComputeKit>,
    frame: Option<Frame>,
    atlases: Option<Atlases>,
    params: Vec<wgpu::Buffer>,
    /// Bound in the slots of an array past the atlases.
    /// The view of each map bound where a slot has no atlas.
    empty: Option<[wgpu::TextureView; 4]>,
}

impl ComputeMarch {
    /// `None` where the device cannot run it.
    pub(crate) fn new(device: &wgpu::Device, settings: ImpostorCompute) -> Option<Self> {
        let Some(length) = array_length(device) else {
            log::warn!(
                "impostors: this device cannot run the compute march; the raster path draws"
            );
            return None;
        };
        Some(Self {
            settings,
            length,
            kit: Lazy::new(),
            frame: None,
            atlases: None,
            params: Vec::new(),
            empty: None,
        })
    }

    /// Whether the march can draw this frame, with `resident` atlases: its
    /// programs are made (asked for the first time) and the atlases fit.
    pub(crate) fn ready(
        &mut self,
        device: &wgpu::Device,
        resident: usize,
        view: helio_core::view::ViewDescription,
        march: ImpostorMarch,
        stats: &helio_core::stats::FrameStats,
    ) -> bool {
        let (length, stats) = (self.length, stats.clone());
        let made = self
            .kit
            .poll(
                device,
                "Compile impostor compute march",
                "impostors are drawn by the raster path",
                move |device| ComputeKit::new(device, length, view, march, &stats),
            )
            .is_some();
        made && resident <= self.length as usize
    }

    /// Whether its programs are being made ([`Lazy::compiling`]).
    pub(crate) fn compiling(&self) -> bool {
        self.kit.compiling()
    }

    /// Records the march over `sources` and its resolve into `targets`.
    pub(crate) fn record(
        &mut self,
        ctx: &mut PassContext,
        draws: &Draws,
        globals: &wgpu::Buffer,
        coords: [&wgpu::Buffer; 2],
        sources: &[Source<'_>],
        targets: [&wgpu::TextureView; 8],
        depth: &wgpu::TextureView,
    ) {
        let device = ctx.device;
        let Some(kit) = self.kit.get() else {
            return;
        };
        let atlases: Vec<(u32, Arc<AtlasGpu>)> = (0..draws.slots)
            .filter_map(|slot| draws.atlas(slot).map(|atlas| (slot, atlas.gpu().clone())))
            .take(self.length as usize)
            .collect();
        if atlases.is_empty() || sources.is_empty() {
            return;
        }
        let screen = [ctx.width, ctx.height];
        if self
            .frame
            .as_ref()
            .is_none_or(|frame| frame.screen != screen)
        {
            self.frame = Some(Frame::new(device, screen, self.settings));
        }
        let Some(frame) = self.frame.as_ref() else {
            return;
        };
        let empty: &[wgpu::TextureView; 4] = self.empty.get_or_insert_with(|| {
            let none = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Impostor No Atlas"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            std::array::from_fn(|map| crate::map_view(&none, map))
        });

        let mut cmds = ctx.graphics_cmds();
        let key: Vec<(u32, usize, bool)> = atlases
            .iter()
            .map(|(slot, gpu)| (*slot, Arc::as_ptr(gpu) as usize, gpu.tiles_recorded()))
            .collect();
        if self.atlases.as_ref().is_none_or(|held| held.key != key) {
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let table = buffer(
                device,
                "Impostor Atlas Table",
                u64::from(MAX_SLOTS) * 16,
                storage,
            );
            let descs = buffer(
                device,
                "Impostor Atlas Descs",
                u64::from(self.length) * DESC_BYTES,
                storage,
            );
            let bounds_bytes: u64 = atlases.iter().map(|(_, gpu)| gpu.bounds().size()).sum();
            let tiles_bytes: u64 = atlases.iter().map(|(_, gpu)| gpu.tiles.size()).sum();
            let bounds = buffer(device, "Impostor Atlas Bounds", bounds_bytes, storage);
            let tiles = buffer(device, "Impostor Atlas Occupancy", tiles_bytes, storage);
            let mut rows = vec![[u32::MAX, 0, 0, 0]; MAX_SLOTS as usize];
            let (mut bound, mut word) = (0u64, 0u64);
            for (index, (slot, gpu)) in atlases.iter().enumerate() {
                rows[*slot as usize][0] = index as u32;
                rows[index][1] = (bound / 16) as u32;
                rows[index][2] = (word / 4) as u32;
                cmds.copy_buffer_to_buffer(
                    gpu.uniform(),
                    0,
                    &descs,
                    index as u64 * DESC_BYTES,
                    DESC_BYTES,
                );
                cmds.copy_buffer_to_buffer(gpu.bounds(), 0, &bounds, bound, gpu.bounds().size());
                cmds.copy_buffer_to_buffer(&gpu.tiles, 0, &tiles, word, gpu.tiles.size());
                bound += gpu.bounds().size();
                word += gpu.tiles.size();
            }
            ctx.queue
                .write_buffer(&table, 0, bytemuck::cast_slice(&rows));
            let views: Vec<Vec<wgpu::TextureView>> = (0..4)
                .map(|map| {
                    atlases
                        .iter()
                        .map(|(_, gpu)| crate::map_view(&gpu.textures()[map], map))
                        .collect()
                })
                .collect();
            let arrays: Vec<Vec<&wgpu::TextureView>> = views
                .iter()
                .enumerate()
                .map(|(map, views)| {
                    (0..self.length as usize)
                        .map(|i| views.get(i).unwrap_or(&empty[map]))
                        .collect()
                })
                .collect();
            let sampler = &atlases[0].1.sampler;
            let group = |layout: &wgpu::BindGroupLayout| {
                let mut entries: Vec<_> = arrays
                    .iter()
                    .enumerate()
                    .map(|(map, views)| wgpu::BindGroupEntry {
                        binding: map as u32,
                        resource: wgpu::BindingResource::TextureViewArray(views),
                    })
                    .collect();
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bounds.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 6,
                    resource: tiles.as_entire_binding(),
                });
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Impostor Atlases"),
                    layout,
                    entries: &entries,
                })
            };
            let march = group(&kit.atlas_layout);
            let resolve = group(&kit.march_atlas_layout);
            self.atlases = Some(Atlases {
                key,
                table,
                descs,
                march,
                resolve,
            });
        }
        let Some(held) = self.atlases.as_ref() else {
            return;
        };

        let tiles = [screen[0].div_ceil(TILE), screen[1].div_ceil(TILE)];
        while self.params.len() < sources.len() {
            self.params.push(buffer(
                device,
                "Impostor Compute Params",
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ));
        }
        for (source, params) in sources.iter().zip(&self.params) {
            let values = Params {
                tiles,
                slot_count: source.slots.clamp(1, draws.slots),
                bands: source.bands.clamp(1, helio_mesh_api::IMPOSTOR_MAX_BANDS),
                max_instances: frame.max_instances,
                max_refs: self.settings.max_refs,
                max_per_tile: self.settings.max_per_tile,
                _pad: 0,
            };
            ctx.queue
                .write_buffer(params, 0, bytemuck::bytes_of(&values));
        }
        debug_assert!(sources.iter().all(|s| s.args.size() >= ARGS_BYTES));

        let bind = |label: &str,
                    layout: &wgpu::BindGroupLayout,
                    list: &[(u32, wgpu::BindingResource<'_>)]| {
            let entries: Vec<_> = list
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let whole = wgpu::Buffer::as_entire_binding;
        let groups: Vec<[wgpu::BindGroup; 2]> = sources
            .iter()
            .zip(&self.params)
            .map(|(source, params)| {
                [
                    bind(
                        "Impostor Compute Prepare",
                        &kit.layouts[0],
                        &[
                            (6, whole(params)),
                            (9, whole(source.args)),
                            (10, whole(&held.table)),
                            (13, whole(&frame.state)),
                            (19, whole(&frame.dispatch)),
                        ],
                    ),
                    bind(
                        "Impostor Compute Gather",
                        &kit.layouts[1],
                        &[
                            (0, whole(ctx.camera)),
                            (1, whole(globals)),
                            (4, whole(coords[0])),
                            (6, whole(params)),
                            (7, whole(source.instances)),
                            (8, whole(source.visible)),
                            (9, whole(source.args)),
                            (10, whole(&held.table)),
                            (11, whole(&frame.rows)),
                            (12, whole(&frame.items)),
                            (13, whole(&frame.state)),
                            (14, whole(&frame.tile_data)),
                            (20, whole(&held.descs)),
                        ],
                    ),
                ]
            })
            .collect();
        let params = &self.params[0];
        let layout_group = bind(
            "Impostor Compute Layout",
            &kit.layouts[2],
            &[
                (6, whole(params)),
                (13, whole(&frame.state)),
                (14, whole(&frame.tile_data)),
                (19, whole(&frame.dispatch)),
                (
                    32,
                    whole(ctx.stats().map_or(&frame.no_stats, |s| s.buffer())),
                ),
            ],
        );
        let fill_group = bind(
            "Impostor Compute Fill",
            &kit.layouts[3],
            &[
                (6, whole(params)),
                (12, whole(&frame.items)),
                (13, whole(&frame.state)),
                (14, whole(&frame.tile_data)),
                (15, whole(&frame.refs)),
            ],
        );
        let march_group = bind(
            "Impostor Compute March",
            &kit.layouts[4],
            &[
                (0, whole(ctx.camera)),
                (1, whole(globals)),
                (2, whole(&frame.rows)),
                (4, whole(coords[0])),
                (6, whole(params)),
                (10, whole(&held.table)),
                (14, whole(&frame.tile_data)),
                (15, whole(&frame.refs)),
                (16, whole(&frame.visibility)),
                (17, wgpu::BindingResource::TextureView(depth)),
                (20, whole(&held.descs)),
                (30, whole(&frame.items)),
            ],
        );
        let resolve_group = bind(
            "Impostor Resolve",
            &kit.resolve_layout,
            &[
                (0, whole(ctx.camera)),
                (1, whole(globals)),
                (2, whole(&frame.rows)),
                (4, whole(coords[0])),
                (5, whole(coords[1])),
                (10, whole(&held.table)),
                (20, whole(&held.descs)),
                (30, whole(&frame.items)),
                (31, whole(&frame.visibility)),
            ],
        );

        cmds.clear_buffer(&frame.state, 0, Some(STATE_DRAWS * 4));
        cmds.clear_buffer(&frame.tile_data, 0, None);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor Compute March"),
                timestamp_writes: None,
            });
            for [prepare, gather] in &groups {
                pass.set_pipeline(&kit.pipelines[0]);
                pass.set_bind_group(0, prepare, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&kit.pipelines[1]);
                pass.set_bind_group(0, gather, &[]);
                pass.dispatch_workgroups_indirect(&frame.dispatch, 0);
            }
            pass.set_pipeline(&kit.pipelines[2]);
            pass.set_bind_group(0, &layout_group, &[]);
            pass.dispatch_workgroups((tiles[0] * tiles[1]).div_ceil(64), 1, 1);
            pass.set_pipeline(&kit.pipelines[3]);
            pass.set_bind_group(0, &fill_group, &[]);
            pass.dispatch_workgroups_indirect(&frame.dispatch, 0);
            pass.set_pipeline(&kit.pipelines[4]);
            pass.set_bind_group(0, &march_group, &[]);
            pass.set_bind_group(1, &held.march, &[]);
            pass.dispatch_workgroups(tiles[0], tiles[1], 1);
        }
        let attachments = targets.map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Impostor Resolve"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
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
        pass.set_pipeline(&kit.resolve);
        pass.set_bind_group(0, &resolve_group, &[]);
        pass.set_bind_group(1, &held.resolve, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_params_and_items_match_the_shaders() {
        assert_eq!(std::mem::size_of::<super::Params>(), 32);
        assert!(include_str!("../shaders/impostor_compute.wgsl").contains("const TILE: u32 = 8u;"));
        assert!(include_str!("../shaders/impostor_compute.wgsl")
            .contains("const MAX_SLOTS: u32 = 1024u;"));
        assert!(
            include_str!("../shaders/impostor_compute.wgsl").contains(&format!(
                "const MOST_SORTED: u32 = {}u;",
                super::MOST_PER_TILE
            ))
        );
    }
}
