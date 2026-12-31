//! Mesh impostors on the GPU (`docs/public/docs/engine-dev/geometry/mesh-impostors.md`): a baked
//! atlas as textures ([`ImpostorAtlas`]) and the march of one ray against it
//! ([`MARCH_WGSL`]).
//!
//! In a frame, [`ImpostorFeature`] culls the instances that switch to their
//! impostor and marches them into the G-buffer, or lit into the scene colour in a
//! forward frame ([`forward`]), from the atlases a host put
//! in an [`ImpostorRuntime`] ([`with_impostors`]). The same runtime takes the
//! batches of an atlas bake, traced and evaluated in compute ([`bake`]).

pub mod bake;
mod batch;
pub mod compute;
mod demand;
mod draw;
mod feature;
pub mod forward;
mod hull;
mod lazy;
pub mod pass;
mod runtime;
mod settings;
mod shadow;
mod texels;
mod tiles;
pub mod traced;
pub mod views;

pub use bake::{
    cutout_layers, BakeAnswer, BakeBatch, BakeDemand, BakeJob, BakePoint, BakeResult, BakeSlot,
    Baker, MAX_LAYERS,
};
pub use batch::{BatchHit, BatchRay, BatchTracer, MAX_RAYS};
pub use feature::{with_impostors, ImpostorFeature};
pub use hull::{hull_bytes, hull_layout, HullBuilder};
pub use runtime::{AtlasSource, BakeReply, BakeSession, ImpostorRuntime, SlotView, MAX_SLOTS};
pub use settings::{
    ImpostorBakeSettings, ImpostorCompute, ImpostorMarch, ImpostorSettings, IMPOSTORS,
};
pub use shadow::{shadow_snippets, shadow_source};
pub use texels::{
    coarsest_base, compressed_first_level, AtlasMap, AtlasTexels, TexelFormat, COARSE_SQUARE,
};
pub use tiles::TileBuilder;

use std::sync::{Arc, Mutex, Weak};

use helio_impostor_format::{FrameBounds, Impostor, ImpostorDesc, ViewMapping, MAPS};

/// What every march of an atlas shares (`impostor_views.wgsl`), behind the atlas's view mapping, which the
/// meshes api owns (`helio_mesh_api::IMPOSTOR_VIEW_MAPPING_SNIPPET` is the same file).
pub const VIEWS_WGSL: &str = concat!(
    include_str!("../../../api/src/shaders/impostor_view_mapping.wgsl"),
    include_str!("../shaders/impostor_views.wgsl")
);

/// `impostor_trace` and its bindings (bind group 1, [`ImpostorAtlas::layout`]).
pub const MARCH_WGSL: &str = concat!(
    include_str!("../../../api/src/shaders/impostor_view_mapping.wgsl"),
    include_str!("../shaders/impostor_views.wgsl"),
    include_str!("../shaders/impostor_bindings.wgsl"),
    include_str!("../shaders/impostor_march.wgsl")
);

/// A pixel's ray and draws against an impostor, for the passes that shade
/// pixels (`impostor_ray.wgsl`), after a march.
const RAY_WGSL: &str = include_str!("../shaders/impostor_ray.wgsl");

/// The near proxy from the atlas's near hulls (`impostor_hull_proxy.wgsl`),
/// part of the drawer's program.
const HULL_PROXY_WGSL: &str = include_str!("../shaders/impostor_hull_proxy.wgsl");

/// The proxy box the drawers march from, appended after [`MARCH_WGSL`].
const PROXY_WGSL: &str = include_str!("../shaders/impostor_proxy.wgsl");

/// `ImpostorDesc` of the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuImpostorDesc {
    pub center: [f32; 3],
    pub radius: f32,
    pub bounds_min: [f32; 3],
    pub mapping: u32,
    pub bounds_max: [f32; 3],
    pub grid: u32,
    pub frame: [u32; 2],
    pub square: u32,
    pub mips: u32,
    /// The atlas level the material map's first level is.
    pub surface_level: u32,
    /// [`ImpostorDesc::emissive`]: 0, no emission layer.
    pub emissive: f32,
    /// [`ImpostorDesc::light_through`], packed.
    pub light_through: u32,
    pub _pad: u32,
}

impl GpuImpostorDesc {
    /// `desc` with the material map from `surface_level`.
    pub fn with_surface_level(desc: &ImpostorDesc, surface_level: u32) -> Self {
        Self {
            surface_level,
            ..Self::from(desc)
        }
    }
}

impl From<&ImpostorDesc> for GpuImpostorDesc {
    fn from(d: &ImpostorDesc) -> Self {
        Self {
            center: d.center.to_array(),
            radius: d.radius,
            bounds_min: d.bounds_min.to_array(),
            mapping: match d.mapping {
                ViewMapping::Hemisphere => 0,
                ViewMapping::Sphere => 1,
            },
            bounds_max: d.bounds_max.to_array(),
            grid: d.grid,
            frame: d.frame,
            square: d.square,
            mips: d.mips,
            surface_level: 0,
            emissive: d.emissive,
            light_through: d.light_through.bits(),
            _pad: 0,
        }
    }
}

/// The labels of the textures of the atlas named `name`, by map: what the
/// video memory tools list them under.
pub fn atlas_texture_labels(name: &str) -> [String; MAPS] {
    ["Colour", "Depth", "Normal", "Surface"].map(|map| {
        if name.is_empty() {
            format!("Impostor {map}")
        } else {
            format!("Impostor {map}: {name}")
        }
    })
}

/// Which atlas a [`AtlasGpu`] holds: the mesh content it is of, and the
/// version of the load or bake it came from (the same content baked again
/// after a material changed is another version).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AtlasKey {
    pub content: u128,
    pub version: u64,
}

/// The frame time the upload budget is set for: a 60 Hz frame.
const BUDGET_FRAME_SECONDS: f32 = 1.0 / 60.0;
/// The most a slow frame multiplies the budget by.
const MAX_BUDGET_SCALE: f32 = 4096.0;

/// The texel bytes a frame may upload when the setting is `base` bytes a
/// 60 Hz frame and the last frame took `frame_seconds`: `base` for a frame
/// as fast as that, more in proportion for a slower one. The upload is then
/// bounded in time, not in frames: a frame that takes seconds (a level
/// drawing its far meshes as geometry until the atlases are up) carries as
/// much as the frames it stands for, and the copy stays a small part of it.
/// 0 (all at once) stays 0; a frame time that is not known or not a number
/// counts as a fast frame.
pub fn frame_upload_budget(base: u64, frame_seconds: f32) -> u64 {
    if base == 0 {
        return 0;
    }
    let scale = if frame_seconds.is_finite() {
        (frame_seconds / BUDGET_FRAME_SECONDS).clamp(1.0, MAX_BUDGET_SCALE)
    } else {
        1.0
    };
    (base as f64 * f64::from(scale)) as u64
}

/// How an atlas's maps are stored: what an upload is sliced by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtlasLayout {
    pub desc: ImpostorDesc,
    /// Levels every map has (from its first level).
    pub levels: u32,
    pub maps: [(TexelFormat, u32); MAPS],
}

impl AtlasLayout {
    /// Every map RGBA8 from level 0.
    pub fn raw(desc: ImpostorDesc, levels: u32) -> Self {
        Self {
            desc,
            levels,
            maps: [(TexelFormat::Rgba8, 0); MAPS],
        }
    }

    pub fn of(texels: &AtlasTexels) -> Self {
        Self {
            desc: texels.desc,
            levels: texels.levels(),
            maps: texels.maps.each_ref().map(|m| (m.format, m.first_level)),
        }
    }

    /// Units (texels or blocks) across and up `map`'s `level`, its layers one
    /// above the other ([`ImpostorDesc::map_layers`]), and the bytes of a row
    /// of them; `None` below the map's first level.
    pub fn units(&self, level: u32, map: usize) -> Option<(u32, u32, u64)> {
        let (format, first) = self.maps[map];
        if level < first || level >= self.levels {
            return None;
        }
        let [w, h] = self.desc.level_size(level);
        let b = format.block();
        Some((
            w / b,
            h / b * self.desc.map_layers(map),
            u64::from(w / b) * u64::from(format.unit_bytes()),
        ))
    }
}

/// A slice of an atlas's levels: `rows` rows of units (texels, or 4 x 4
/// blocks) of `map`'s `level`, from unit row `y` of its layers one above the
/// other; all of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    pub level: u32,
    pub map: usize,
    pub y: u32,
    pub rows: u32,
}

/// How far a staged upload has come: the slices go level by level, map by
/// map, top to bottom.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    level: u32,
    map: usize,
    y: u32,
}

impl Cursor {
    /// The next slice of an atlas laid out as `layout`, of whole rows of
    /// units and at most `room` bytes (at least one row, so that a level
    /// wider than `room` still goes up); `None` once everything was handed
    /// out. Levels below a map's first are skipped.
    pub fn next(&mut self, layout: &AtlasLayout, room: u64) -> Option<Slice> {
        let (height, row) = loop {
            if self.level >= layout.levels {
                return None;
            }
            match layout.units(self.level, self.map) {
                Some((_, height, row)) => break (height, row),
                None => {
                    self.map += 1;
                    if self.map == MAPS {
                        self.map = 0;
                        self.level += 1;
                    }
                }
            }
        };
        // One write takes rows of one layer.
        let layer = height / layout.desc.map_layers(self.map);
        let left = layer - self.y % layer;
        let rows = (room / row.max(1)).clamp(1, u64::from(left)) as u32;
        let slice = Slice {
            level: self.level,
            map: self.map,
            y: self.y,
            rows,
        };
        self.y += rows;
        if self.y >= height {
            self.y = 0;
            self.map += 1;
            if self.map == MAPS {
                self.map = 0;
                self.level += 1;
            }
        }
        Some(slice)
    }

    /// Whether every slice was handed out.
    pub fn done(&self, levels: u32) -> bool {
        self.level >= levels
    }
}

struct Upload {
    /// The texels still to go up; dropped when the last one has.
    source: Option<Arc<AtlasTexels>>,
    cursor: Cursor,
}

/// One atlas's textures, its description and its sampler on one device,
/// shared by every renderer on that device that draws the atlas (through
/// [`Self::shared`]; each renderer binds them in its own
/// [`ImpostorAtlas`]). The texels go up in slices ([`Self::advance`]) and the
/// host's copy of them is released with the last slice: the textures are all
/// an atlas keeps.
pub struct AtlasGpu {
    device: wgpu::Device,
    textures: [wgpu::Texture; MAPS],
    uniform: wgpu::Buffer,
    /// The views' [`FrameBounds`] (`impostor_bounds` of the march).
    bounds: wgpu::Buffer,
    /// The views' occupancy (`impostor_tiles`), zero until built.
    tiles: wgpu::Buffer,
    /// A renderer recorded the occupancy's build.
    tiles_claimed: std::sync::atomic::AtomicBool,
    /// The near hulls ([`HullBuilder`]), made by the first renderer that asks
    /// for them (`impostors.near_hull`); zero until built.
    hull: std::sync::OnceLock<wgpu::Buffer>,
    sampler: wgpu::Sampler,
    desc: ImpostorDesc,
    layout: AtlasLayout,
    bytes: u64,
    name: String,
    upload: Mutex<Upload>,
}

type Shared = Vec<(AtlasKey, Weak<AtlasGpu>)>;

/// How long an atlas's textures are kept after the last renderer let go of
/// them. A renderer rebuilt for a graph setting makes its host part afresh
/// and wants the same atlases again within seconds; without this the
/// textures are freed and every atlas is read, compressed and uploaded
/// again (1.7 GB of uploads for 42 atlases, and driver memory that did not
/// come back). After it the textures go: an atlas nobody wants is not kept.
pub const RETAIN_IDLE: std::time::Duration = std::time::Duration::from_secs(60);

/// The most one `write_texture` carries. A call makes a staging buffer of
/// its size; a slow frame's budget is hundreds of MiB, which made staging
/// buffers of that size.
pub const MAX_WRITE_BYTES: u64 = 32 << 20;

/// The size of the next slice of an upload with `remaining` bytes of
/// budget left in the frame.
fn slice_limit(remaining: u64) -> u64 {
    remaining.min(MAX_WRITE_BYTES)
}

/// An atlas's textures held past their renderers (see [`RETAIN_IDLE`]).
struct Retained {
    gpu: Arc<AtlasGpu>,
    /// Since when nothing but this list holds it.
    idle_since: Option<std::time::Instant>,
}

fn retained() -> std::sync::MutexGuard<'static, Vec<Retained>> {
    static HELD: Mutex<Vec<Retained>> = Mutex::new(Vec::new());
    HELD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Lets go of the atlases nobody has used for [`RETAIN_IDLE`]. Cheap (one
/// short list); the renderers call it as they upload.
pub fn release_idle_atlases() {
    release_idle_atlases_at(RETAIN_IDLE, std::time::Instant::now());
}

#[doc(hidden)]
pub fn release_idle_atlases_at(idle: std::time::Duration, now: std::time::Instant) {
    // Dropped after the lock is let go: freeing textures is not quick.
    let mut gone = Vec::new();
    {
        let mut held = retained();
        let mut index = 0;
        while index < held.len() {
            let entry = &mut held[index];
            if Arc::strong_count(&entry.gpu) > 1 {
                entry.idle_since = None;
            } else if entry.idle_since.is_none() {
                entry.idle_since = Some(now);
            }
            let expired = entry
                .idle_since
                .is_some_and(|since| now.duration_since(since) >= idle);
            if expired {
                gone.push(held.swap_remove(index));
            } else {
                index += 1;
            }
        }
    }
    drop(gone);
}

/// Lets go of `gpu` at once instead of after [`RETAIN_IDLE`]: for textures
/// replaced by another resolution of their atlas, which the memory budget is
/// waiting for. A renderer still drawing them holds them.
pub(crate) fn unretain(gpu: &Arc<AtlasGpu>) {
    let held: Vec<Retained> = {
        let mut held = retained();
        let mut gone = Vec::new();
        let mut index = 0;
        while index < held.len() {
            if Arc::ptr_eq(&held[index].gpu, gpu) {
                gone.push(held.swap_remove(index));
            } else {
                index += 1;
            }
        }
        gone
    };
    drop(held);
}

/// The atlases that are on some device, by key: one upload a device.
fn registry() -> std::sync::MutexGuard<'static, Shared> {
    static SHARED: Mutex<Shared> = Mutex::new(Vec::new());
    SHARED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What the video memory tools list of a live atlas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveAtlas {
    pub key: AtlasKey,
    pub name: String,
    /// Texel bytes, allocated at once however much has gone up.
    pub bytes: u64,
}

/// Every atlas that is on some device now, one entry a device.
pub fn live_atlases() -> Vec<LiveAtlas> {
    let mut shared = registry();
    shared.retain(|(_, gpu)| gpu.strong_count() > 0);
    shared
        .iter()
        .filter_map(|(key, gpu)| {
            gpu.upgrade().map(|gpu| LiveAtlas {
                key: *key,
                name: gpu.name.clone(),
                bytes: gpu.bytes,
            })
        })
        .collect()
}

impl AtlasGpu {
    /// The textures of `texels` on `device`, nothing uploaded yet
    /// ([`Self::advance`]), labelled for `name` ([`atlas_texture_labels`]).
    /// With a `key`, other renderers on the device find it
    /// ([`Self::shared`]). Block-compressed texels need a device with
    /// `TEXTURE_COMPRESSION_BC` (see [`Self::can_take`]).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texels: Arc<AtlasTexels>,
        name: &str,
        key: Option<AtlasKey>,
    ) -> Arc<Self> {
        let desc = texels.desc;
        let layout = AtlasLayout::of(&texels);
        let labels = atlas_texture_labels(name);
        let textures: [wgpu::Texture; MAPS] = std::array::from_fn(|map| {
            let (format, first) = layout.maps[map];
            let [width, height] = desc.level_size(first);
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&labels[map]),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: desc.map_layers(map),
                },
                mip_level_count: layout.levels.saturating_sub(first).max(1),
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: format.wgpu(),
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Impostor Desc"),
            size: std::mem::size_of::<GpuImpostorDesc>() as u64,
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &uniform,
            0,
            bytemuck::bytes_of(&GpuImpostorDesc::with_surface_level(
                &desc,
                texels.surface_level(),
            )),
        );
        let views = (desc.grid * desc.grid) as usize;
        let mut boxes = texels.bounds.clone();
        // An atlas without bounds marches its whole box.
        boxes.resize(
            views.max(1),
            FrameBounds {
                uv_min: [0.0; 2],
                uv_max: [1.0; 2],
                depth_min: -1.0,
                depth_max: 1.0,
                _pad: [0.0; 2],
            },
        );
        let bounds = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Impostor Frame Bounds"),
            size: std::mem::size_of_val(boxes.as_slice()) as u64,
            // Copied out by the compute march, which reads every atlas at once.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&bounds, 0, bytemuck::cast_slice(&boxes));
        // Zeroed: the march skips nothing until the build has written word 0.
        let tiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Impostor Occupancy"),
            size: tiles::tile_bytes(desc.grid, desc.mips),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Impostor"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let gpu = Arc::new(Self {
            device: device.clone(),
            textures,
            uniform,
            bounds,
            tiles,
            tiles_claimed: Default::default(),
            hull: Default::default(),
            sampler,
            desc,
            layout,
            bytes: texels.bytes(),
            name: name.to_owned(),
            upload: Mutex::new(Upload {
                source: Some(texels),
                cursor: Cursor::default(),
            }),
        });
        if let Some(key) = key {
            registry().push((key, Arc::downgrade(&gpu)));
            retained().push(Retained {
                gpu: gpu.clone(),
                idle_since: None,
            });
        }
        gpu
    }

    /// Whether `device` can sample `texels`: block-compressed maps need BC.
    pub fn can_take(device: &wgpu::Device, texels: &AtlasTexels) -> bool {
        device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            || texels.maps.iter().all(|m| !m.format.is_block_compressed())
    }

    /// The atlas `key` on `device`, if a renderer on it has made it.
    pub fn shared(device: &wgpu::Device, key: AtlasKey) -> Option<Arc<Self>> {
        let mut shared = registry();
        shared.retain(|(_, gpu)| gpu.strong_count() > 0);
        shared
            .iter()
            .filter(|(held, _)| *held == key)
            .find_map(|(_, gpu)| gpu.upgrade().filter(|gpu| gpu.device == *device))
    }

    /// Uploads the next slices of the atlas, `budget` bytes at most (one
    /// row goes up whatever the budget; 0: all of it), and returns the bytes
    /// written. The last slice releases the texels. Any renderer sharing the
    /// atlas may call it: the slices go up once.
    pub fn advance(&self, queue: &wgpu::Queue, budget: u64) -> u64 {
        let mut upload = self
            .upload
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Upload { source, cursor } = &mut *upload;
        let Some(texels) = source.as_ref() else {
            return 0;
        };
        let budget = if budget == 0 { u64::MAX } else { budget };
        let mut written = 0u64;
        while written < budget {
            let Some(slice) = cursor.next(&self.layout, slice_limit(budget - written)) else {
                break;
            };
            let map = &texels.maps[slice.map];
            let Some((_, _, row)) = self.layout.units(slice.level, slice.map) else {
                break;
            };
            let block = map.format.block();
            let [width, height] = self.desc.level_size(slice.level);
            let layer_rows = height / block;
            let level = &map.levels[(slice.level - map.first_level) as usize];
            let first = slice.y as usize * row as usize;
            let rows = &level[first..first + slice.rows as usize * row as usize];
            helio_core::upload::write_texture(
                queue,
                wgpu::TexelCopyTextureInfo {
                    texture: &self.textures[slice.map],
                    mip_level: slice.level - map.first_level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: slice.y % layer_rows * block,
                        z: slice.y / layer_rows,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                rows,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width,
                    height: slice.rows * block,
                    depth_or_array_layers: 1,
                },
            );
            written += rows.len() as u64;
        }
        if cursor.done(self.layout.levels) {
            *source = None;
        }
        written
    }

    /// Whether every texel is on the GPU.
    pub fn is_complete(&self) -> bool {
        self.upload
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .source
            .is_none()
    }

    /// Texel bytes of the atlas.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn desc(&self) -> &ImpostorDesc {
        &self.desc
    }

    pub fn textures(&self) -> &[wgpu::Texture; MAPS] {
        &self.textures
    }

    /// The occupancy of the views ([`TileBuilder`] writes it).
    pub fn tiles(&self) -> &wgpu::Buffer {
        &self.tiles
    }

    pub(crate) fn uniform(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    /// The views' depth and coverage bounds.
    pub(crate) fn bounds(&self) -> &wgpu::Buffer {
        &self.bounds
    }

    /// The near hulls, once a renderer has made them.
    pub fn hull(&self) -> Option<&wgpu::Buffer> {
        self.hull.get()
    }

    /// Makes the near hulls' buffer of `bytes` for the caller to build into;
    /// none where another renderer did.
    pub(crate) fn claim_hull(&self, device: &wgpu::Device, bytes: u64) -> Option<&wgpu::Buffer> {
        if self.hull.get().is_some() {
            return None;
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Impostor Near Hull"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.hull.set(buffer).ok()?;
        self.hull.get()
    }

    /// Whether the occupancy's build has been recorded.
    pub(crate) fn tiles_recorded(&self) -> bool {
        self.tiles_claimed
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the caller is the one to record the occupancy's build.
    pub(crate) fn claim_tiles(&self) -> bool {
        !self
            .tiles_claimed
            .swap(true, std::sync::atomic::Ordering::Relaxed)
    }
}

/// The view of map `map`'s texture a march binds: the colour map's is an
/// array, of one layer unless the mesh glows.
pub(crate) fn map_view(texture: &wgpu::Texture, map: usize) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(if map == helio_impostor_format::MAP_COLOUR {
            wgpu::TextureViewDimension::D2Array
        } else {
            wgpu::TextureViewDimension::D2
        }),
        ..Default::default()
    })
}

/// One renderer's binding of an atlas.
pub struct ImpostorAtlas {
    gpu: Arc<AtlasGpu>,
    bind_group: wgpu::BindGroup,
    /// Group 2 of the drawer's hull pipeline, once the atlas has hulls.
    hull_group: std::sync::OnceLock<wgpu::BindGroup>,
}

impl ImpostorAtlas {
    /// The bind group layout of [`MARCH_WGSL`]'s group 1.
    pub fn layout(device: &wgpu::Device, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayout {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let dimensioned = |view_dimension| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension,
            multisampled: false,
        };
        let texture = dimensioned(wgpu::TextureViewDimension::D2);
        // The colour map is layered: a glowing mesh's emission is its second.
        let layered = dimensioned(wgpu::TextureViewDimension::D2Array);
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Atlas"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, layered),
                entry(2, texture),
                entry(3, texture),
                entry(4, texture),
                entry(
                    5,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(
                    6,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    7,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        })
    }

    /// Everything of `impostor` uploaded at once, its textures labelled for
    /// `name` ([`atlas_texture_labels`]). A frame uses [`AtlasGpu`] and
    /// [`Self::bind`] to send the texels up in slices instead.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        impostor: &Impostor,
        name: &str,
    ) -> Self {
        let gpu = AtlasGpu::new(
            device,
            queue,
            Arc::new(AtlasTexels::raw(impostor)),
            name,
            None,
        );
        gpu.advance(queue, 0);
        Self::bind(device, layout, gpu)
    }

    /// `gpu` bound for a renderer whose passes use `layout`.
    pub fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, gpu: Arc<AtlasGpu>) -> Self {
        let views: [wgpu::TextureView; MAPS] =
            std::array::from_fn(|map| map_view(&gpu.textures[map], map));
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: gpu.uniform.as_entire_binding(),
        }];
        entries.extend(
            views
                .iter()
                .enumerate()
                .map(|(i, view)| wgpu::BindGroupEntry {
                    binding: 1 + i as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        entries.push(wgpu::BindGroupEntry {
            binding: 1 + MAPS as u32,
            resource: wgpu::BindingResource::Sampler(&gpu.sampler),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2 + MAPS as u32,
            resource: gpu.bounds.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3 + MAPS as u32,
            resource: gpu.tiles.as_entire_binding(),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Impostor Atlas"),
            layout,
            entries: &entries,
        });
        Self {
            gpu,
            bind_group,
            hull_group: Default::default(),
        }
    }

    /// The atlas's near hulls bound to `layout` ([`hull_layout`]), once they
    /// are made.
    pub fn hull_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
    ) -> Option<&wgpu::BindGroup> {
        let hull = self.gpu.hull()?;
        Some(self.hull_group.get_or_init(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Impostor Near Hull"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hull.as_entire_binding(),
                }],
            })
        }))
    }

    pub fn gpu(&self) -> &Arc<AtlasGpu> {
        &self.gpu
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn textures(&self) -> &[wgpu::Texture; MAPS] {
        &self.gpu.textures
    }

    /// Texel bytes of the atlas.
    pub fn bytes(&self) -> u64 {
        self.gpu.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_impostor_format::MAP_SURFACE;

    fn desc() -> ImpostorDesc {
        ImpostorDesc {
            mapping: ViewMapping::Sphere,
            grid: 3,
            frame: [8, 8],
            square: 8,
            mips: 2,
            center: glam::Vec3::ZERO,
            radius: 1.0,
            bounds_min: -glam::Vec3::ONE,
            bounds_max: glam::Vec3::ONE,
            emissive: 0.0,
            light_through: Default::default(),
        }
    }

    /// A glowing mesh's colour map goes up layer by layer, no slice across
    /// the two.
    #[test]
    fn an_emission_layer_goes_up_after_the_colour_in_slices_of_one_layer() {
        let desc = ImpostorDesc {
            emissive: 2.0,
            ..desc()
        };
        let layout = AtlasLayout::raw(desc, desc.mips);
        let [_, height] = desc.level_size(0);
        assert_eq!(layout.units(0, 0).unwrap().1, 2 * height);
        assert_eq!(layout.units(0, 1).unwrap().1, height);
        for room in [1, 1000, 1 << 20] {
            let mut cursor = Cursor::default();
            let mut next = 0;
            while let Some(slice) = cursor.next(&layout, room) {
                if (slice.level, slice.map) != (0, 0) {
                    break;
                }
                assert_eq!(slice.y, next);
                assert_eq!(
                    slice.y / height,
                    (slice.y + slice.rows - 1) / height,
                    "one layer"
                );
                next += slice.rows;
            }
            assert_eq!(next, 2 * height);
        }
    }

    /// Every slice a budget hands out, in order.
    fn slices(room: u64) -> Vec<Slice> {
        let desc = desc();
        let layout = AtlasLayout::raw(desc, desc.mips);
        let mut cursor = Cursor::default();
        std::iter::from_fn(|| cursor.next(&layout, room)).collect()
    }

    #[test]
    fn a_compressed_layout_goes_in_block_rows_and_skips_the_material_map_s_first_level() {
        let desc = ImpostorDesc {
            frame: [16, 16],
            square: 16,
            mips: 2,
            ..desc()
        };
        let mut layout = AtlasLayout::raw(desc, 2);
        for map in 0..MAPS {
            layout.maps[map] = (TexelFormat::Bc7, compressed_first_level(map, 2));
        }
        let mut cursor = Cursor::default();
        let all: Vec<Slice> = std::iter::from_fn(|| cursor.next(&layout, 1 << 30)).collect();
        assert_eq!(all.len(), MAPS * 2 - 1);
        assert!(!all.iter().any(|s| s.level == 0 && s.map == MAP_SURFACE));
        for s in &all {
            let (_, height, row) = layout.units(s.level, s.map).unwrap();
            assert_eq!((s.y, s.rows), (0, height));
            // 48 texels across at level 0: 12 blocks of 16 bytes.
            assert_eq!(row, u64::from(desc.level_size(s.level)[0] / 4) * 16);
        }
    }

    #[test]
    fn slices_cover_every_row_of_every_map_and_level_once() {
        let desc = desc();
        for room in [1, 100, 24 * 4, 1000, 1 << 20] {
            let mut rows = std::collections::HashMap::<(u32, usize), Vec<(u32, u32)>>::new();
            for slice in slices(room) {
                rows.entry((slice.level, slice.map))
                    .or_default()
                    .push((slice.y, slice.rows));
            }
            assert_eq!(rows.len(), desc.mips as usize * MAPS);
            for ((level, _), spans) in rows {
                let mut next = 0;
                for (y, count) in spans {
                    assert_eq!(y, next, "slices follow each other");
                    next += count;
                }
                assert_eq!(next, desc.level_size(level)[1]);
            }
        }
    }

    #[test]
    fn a_slice_stays_within_the_room_but_is_never_less_than_a_row() {
        let desc = desc();
        for room in [1u64, 95, 96, 97, 500, 100_000] {
            for slice in slices(room) {
                let row = u64::from(desc.level_size(slice.level)[0]) * 4;
                let bytes = u64::from(slice.rows) * row;
                assert!(bytes <= room.max(row), "{slice:?} in {room}");
                if slice.rows > 1 {
                    assert!(bytes <= room);
                }
            }
        }
    }

    #[test]
    fn the_upload_budget_grows_with_the_frame_time_and_zero_stays_zero() {
        let base = 4 << 20;
        assert_eq!(frame_upload_budget(0, 5.0), 0, "all at once stays so");
        assert_eq!(
            frame_upload_budget(base, 0.0),
            base,
            "an unknown frame time"
        );
        assert_eq!(frame_upload_budget(base, f32::NAN), base);
        assert_eq!(
            frame_upload_budget(base, 1.0 / 144.0),
            base,
            "never below it"
        );
        assert_eq!(frame_upload_budget(base, 1.0 / 60.0), base);
        let slow = frame_upload_budget(base, 1.0 / 30.0);
        assert!((slow as f64 / base as f64 - 2.0).abs() < 0.01, "{slow}");
        // A frame of three seconds carries what 180 frames would: an atlas of
        // 192 MiB goes up in the one frame.
        assert!(frame_upload_budget(base, 3.0) >= 192 << 20);
        assert_eq!(frame_upload_budget(base, 1.0e9), base * 4096, "bounded");
    }

    #[test]
    fn a_slow_frame_finishes_an_atlas_in_bounded_wall_time() {
        // Frames of the given length until 192 MiB are up at 4 MiB a 60 Hz
        // frame: the wall time is at most about a second whatever the pace.
        let atlas = 192u64 << 20;
        for frame in [1.0 / 144.0, 1.0 / 60.0, 1.0 / 20.0, 0.5, 3.0, 30.0] {
            let (mut sent, mut wall) = (0u64, 0.0f32);
            while sent < atlas {
                sent += frame_upload_budget(4 << 20, frame);
                wall += frame;
            }
            assert!(wall < 1.0 + frame, "{frame}: {wall} s");
        }
    }

    #[test]
    fn one_write_never_carries_more_than_the_cap_whatever_the_frame_budget() {
        assert_eq!(slice_limit(100), 100);
        assert_eq!(slice_limit(MAX_WRITE_BYTES), MAX_WRITE_BYTES);
        assert_eq!(
            slice_limit(u64::MAX),
            MAX_WRITE_BYTES,
            "all at once is many writes"
        );
    }

    #[test]
    fn textures_nobody_uses_are_released_after_the_idle_time_and_used_ones_are_kept() {
        use std::time::{Duration, Instant};
        let Some(gpu) = test_atlas() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let idle = Duration::from_secs(60);
        let start = Instant::now();
        // A renderer holds it: never idle.
        release_idle_atlases_at(idle, start + idle * 3);
        assert!(retained().iter().any(|r| Arc::ptr_eq(&r.gpu, &gpu)));
        let weak = Arc::downgrade(&gpu);
        drop(gpu);
        // Idle starts when first seen idle, and expires `idle` after that.
        release_idle_atlases_at(idle, start);
        assert!(weak.upgrade().is_some(), "kept for a rebuilt renderer");
        release_idle_atlases_at(idle, start + idle / 2);
        assert!(weak.upgrade().is_some());
        // Taken again by a rebuilt renderer: the clock restarts.
        let again = weak.upgrade().unwrap();
        release_idle_atlases_at(idle, start + idle * 2);
        assert!(weak.upgrade().is_some());
        drop(again);
        release_idle_atlases_at(idle, start + idle * 3);
        release_idle_atlases_at(idle, start + idle * 5);
        assert!(weak.upgrade().is_none(), "released");
    }

    /// A tiny atlas on a device, if there is one.
    fn test_atlas() -> Option<Arc<AtlasGpu>> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        let desc = desc();
        let impostor = Impostor {
            desc,
            levels: (0..desc.mips)
                .map(|level| {
                    std::array::from_fn(|_| vec![[0u8; 4]; desc.level_texels(level) as usize])
                })
                .collect(),
        };
        let texels = Arc::new(AtlasTexels::raw(&impostor));
        let key = AtlasKey {
            content: 0x7e57,
            version: 1,
        };
        Some(AtlasGpu::new(
            &device,
            &queue,
            texels,
            "retained test",
            Some(key),
        ))
    }

    #[test]
    fn a_big_budget_goes_a_level_of_a_map_at_a_time_and_a_small_one_takes_longer() {
        let desc = desc();
        assert_eq!(slices(1 << 30).len(), desc.mips as usize * MAPS);
        assert!(slices(100).len() > slices(10_000).len());
        let layout = AtlasLayout::raw(desc, desc.mips);
        let mut cursor = Cursor::default();
        assert!(!cursor.done(desc.mips));
        while cursor.next(&layout, 1 << 30).is_some() {}
        assert!(cursor.done(desc.mips));
    }
}
