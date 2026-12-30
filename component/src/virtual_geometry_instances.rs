//! The virtual-geometry scene derivation (plan:
//! `docs/public/docs/engine-dev/geometry/virtual-geometry.md` section 3 items 1, 3 and 7).
//!
//! # Why it lives here
//!
//! A [`SceneDerivation`] is the sanctioned way to add derived scene data
//! without touching `helio-core` or the scene join. This one has to know the
//! row layout of [`VirtualGeometryComponent`](crate::components::VirtualGeometryComponent)
//! (`vg_instance_overrides`) and the scene join's `static_objects` rows;
//! `helio-presets` does not depend on this crate, and the passes
//! (`helio-pass-vg-*`) must never depend on it. Keeping the derivation next to
//! its component means the component's GPU ABI has exactly one reader. The
//! passes see only the output buffers below, by [`BufferKey`].
//!
//! # What it does
//!
//! Each frame any input changed (and never otherwise) it joins, on the GPU,
//!
//! * every static-mesh instance the scene join placed (`static_objects`, whose
//!   flags say whether the instance asked for virtual geometry,
//!   `static_mesh_draw_sections::handles`, and each instance's asset identity,
//!   `static_mesh_draw_vg_asset`),
//! * the optional [`VirtualGeometryComponent`](crate::components::VirtualGeometryComponent)
//!   of the instance's owner object (`vg_instance_overrides` rows, linked to
//!   owners through `component_owners`), and
//! * asset readiness from [`VG_ASSET_READY_KEY`],
//!
//! and publishes:
//!
//! | key | rows | content |
//! |---|---|---|
//! | [`VG_INSTANCES_KEY`] `"vg_instances"` | 16 B [`GpuVgInstance`](helio_vg_format::GpuVgInstance) | one row per **VG-active** instance, compacted in static-mesh-instance order. Unused tail rows are zero: read [`VG_INSTANCE_COUNT_KEY`] |
//! | [`VG_INSTANCE_COUNT_KEY`] `"vg_instance_count"` | one 16 B row | word 0 = number of rows in `vg_instances` |
//! | [`LOD_SUPPRESSED_KEY`] `"lod_suppressed"` | `u32` per object entity index | non-zero = the authored-LOD selection must skip this object |
//!
//! # VG-active
//!
//! An instance is VG-active iff virtual geometry is globally on
//! ([`VgInstanceControl::set_enabled`]), the scene join placed it, its
//! `static_objects` row carries `INSTANCE_FLAG_VIRTUAL_GEOMETRY` (the static
//! mesh's own `virtual_geometry` property, seeded from its mesh asset), and its
//! mesh's asset is ready. Active rows carry `INST_ENABLED | INST_LOD_SUPPRESS`,
//! the tuning bits of the owner's `VirtualGeometryComponent` if it has one
//! (shadow caster, force root only, tier lock), `INST_CONE_CULL` (asked for
//! on every instance; the cull pass applies it only under a transform that
//! preserves angles and orientation, `vg_cull.wgsl`, `cone_cull_allowed`),
//! the override's `lod_error_scale` (1 when absent) and
//! `object_row`: the row in the scene join's `static_objects` of the
//! instance's **first section**; its `section_handles[i].count` sections
//! occupy `object_row .. object_row + count`.
//!
//! # `lod_suppressed`
//!
//! Plan item 7: the authored LOD and virtual geometry are alternatives. The
//! derivation neither knows nor names the authored-LOD types: it publishes a
//! generic per-object flag buffer and the authored-LOD selection honours the
//! key. The buffer is indexed by the **object entity index** (the
//! `owner_index` of `component_owners` rows), the same index space as
//! `object_transforms`. An object with several mesh instances is suppressed
//! if any of them is VG-active. It is published every frame (all zero when
//! nothing is VG-active), so a consumer never sees stale data.
//!
//! Install this derivation after the scene join and before the authored-LOD
//! selection.
//!
//! # `vg_asset_ready` (published by `helio-vg-stream`)
//!
//! Sorted ascending by content id, 32-byte [`VgAssetReadyRow`] rows, keyed
//! by the **content id of the mesh's full geometry** (`StaticMeshDraw::vg_asset`,
//! `static_mesh_draw_vg_asset`): the identity a static-mesh instance carries
//! on the GPU for its virtual geometry, the same whether it shows its full
//! geometry or its fallback. Rows past the last asset are
//! [`VgAssetReadyRow::PADDING`]
//! (an all-ones content, so they sort last). `asset_slot` is the
//! slot in the stream's asset table that [`GpuVgInstance::asset_slot`]
//! indexes; [`VG_ASSET_READY_FLAG_READY`] is set once the asset's `.vgeo` root
//! pages and hierarchy are resident.
//!
//! [`GpuVgInstance::asset_slot`]: helio_vg_format::GpuVgInstance

use helio_core::{
    BufferHandle, BufferKey, SceneDerivation, SceneDerivationContext, SceneDerivationOutput,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use helio_vg_format::{
    GpuVgInstance, INST_LOD_SUPPRESS, VG_ASSET_READY_FLAG_READY, VgAssetReadyRow,
};

/// The VG instance rows (`GpuVgInstance`, 16 B each), one per VG-active
/// instance. See the module doc.
pub const VG_INSTANCES_KEY: BufferKey = helio_mesh_api::VG_INSTANCE_ROWS.key();
/// One 16-byte row; word 0 is the number of valid rows in [`VG_INSTANCES_KEY`].
pub const VG_INSTANCE_COUNT_KEY: BufferKey = BufferKey::of("vg_instance_count");
/// Generic authored-LOD suppression flags, one `u32` per object entity index.
pub const LOD_SUPPRESSED_KEY: BufferKey = BufferKey::of("lod_suppressed");
/// One `u32` per `static_objects` row: non-zero = the row belongs to a VG-active
/// instance, so the classic main view must not draw it (the object batch honours
/// the key generically; shadows keep using the classic geometry as the proxy).
pub const CLASSIC_SUPPRESSED_KEY: BufferKey = helio_mesh_api::CLASSIC_SUPPRESSED.key();
/// Asset readiness rows published by `helio-vg-stream`. See the module doc.
pub const VG_ASSET_READY_KEY: BufferKey = BufferKey::of("vg_asset_ready");

/// Resident impostor atlases (`helio_mesh_api::ImpostorReadyRow`).
pub const IMPOSTOR_READY_KEY: BufferKey = helio_mesh_api::IMPOSTOR_READY.key();

pub use helio_mesh_api::IMPOSTOR_READY_ROW_BYTES;
pub const VG_INSTANCE_ROW_BYTES: u64 = 16;
pub const VG_INSTANCE_COUNT_ROW_BYTES: u64 = 16;
pub const LOD_SUPPRESSED_ROW_BYTES: u64 = 4;
pub const CLASSIC_SUPPRESSED_ROW_BYTES: u64 = 4;
pub const VG_ASSET_READY_ROW_BYTES: u64 = 32;
const OWNER_ROW_BYTES: u64 = 12;
const GENERATION_ROW_BYTES: u64 = 4;
const HANDLE_ROW_BYTES: u64 = 8;
/// A `static_mesh_draw_vg_asset` row: a content id as four `u32` words.
const VG_ASSET_ROW_BYTES: u64 = 16;
const OVERRIDE_ROW_BYTES: u64 = 8;
/// A scene-join `static_objects` row (`StaticObjectComponent`).
const OBJECT_ROW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::StaticObjectRow>() as u64;
const WORKGROUP: u32 = 64;

const _: () = assert!(std::mem::size_of::<VgAssetReadyRow>() as u64 == VG_ASSET_READY_ROW_BYTES);
const _: () = assert!(std::mem::size_of::<GpuVgInstance>() as u64 == VG_INSTANCE_ROW_BYTES);
const _: () =
    assert!(std::mem::size_of::<crate::components::VgOverrideGpu>() as u64 == OVERRIDE_ROW_BYTES);

/// Where the frontend's authored rows live.
#[derive(Clone, Copy, Debug)]
pub struct VgInstanceKeys {
    /// Component -> owner links, keyed by the component entity.
    pub owners: BufferKey,
    /// Entity generations.
    pub generations: BufferKey,
    /// `VirtualGeometryComponent` handle table (`vg_instance_overrides::handles`).
    pub override_handles: BufferKey,
    /// `VirtualGeometryComponent` row pool (`vg_instance_overrides`).
    pub overrides: BufferKey,
    /// Static-mesh instances' section ranges (`static_mesh_draw_sections::handles`).
    pub section_handles: BufferKey,
    /// Static-mesh instances' asset identities (`static_mesh_draw_vg_asset`:
    /// the content id of each one's full geometry, four `u32` words).
    pub vg_assets: BufferKey,
    /// Static-mesh instances' impostor keys (`static_mesh_draw_impostor`,
    /// four `u32` words).
    pub impostor_keys: BufferKey,
}

impl VgInstanceKeys {
    /// The keys the editor's SceneDB publishes (the same names
    /// `engine_backend::scene::helio_bridge` hands the scene join).
    pub const fn standard() -> Self {
        Self {
            owners: helio_scene_join::COMPONENT_OWNERS_KEY,
            generations: helio_core::ENTITY_GENERATIONS_KEY,
            override_handles: BufferKey::of("vg_instance_overrides::handles"),
            overrides: BufferKey::of("vg_instance_overrides"),
            section_handles: BufferKey::of("static_mesh_draw_sections::handles"),
            vg_assets: BufferKey::of(crate::components::MESH_VG_ASSET_BUFFER),
            impostor_keys: BufferKey::of(crate::components::MESH_IMPOSTOR_BUFFER),
        }
    }
}

/// The scene join's published object rows (`StaticObjectComponent`).
const OBJECTS_KEY: BufferKey = helio_mesh_api::STATIC_OBJECTS.key();
/// The join's marker that moves only when the object rows' structure does
/// (objects added, removed, or their mesh, material or flags changed), not
/// when objects merely move.
const OBJECTS_STRUCTURE_KEY: BufferKey = helio_mesh_api::OBJECTS_STRUCTURE.key();

/// Runtime switch for the derivation, from `VirtualGeometrySettings`: when
/// off, no instance is VG-active and nothing is suppressed. Cloneable; hold
/// one outside the renderer and flip it as the setting changes.
#[derive(Clone, Debug)]
pub struct VgInstanceControl(Arc<AtomicBool>);

impl VgInstanceControl {
    pub fn set_enabled(&self, enabled: bool) {
        self.0.store(enabled, Ordering::Relaxed);
    }

    pub fn enabled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// The shader as compiled: the shared VG declarations, the meshes' object
/// row and instance flags, the scene join's rows (owner links, pool handles),
/// then the derivation.
pub fn shader_source() -> String {
    helio_scene_join::join_source(&format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        helio_vg_format::WGSL,
        helio_mesh_api::OBJECT_ROW_SNIPPET.source,
        helio_mesh_api::DRAW_ROWS_SNIPPET.source,
        helio_mesh_api::REPRESENTATION_ROWS_SNIPPET.source,
        helio_mesh_api::IMPOSTOR_READY_SNIPPET.source,
        include_str!("virtual_geometry_instances.wgsl")
    ))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    instance_rows: u32,
    override_rows: u32,
    flags: u32,
    _pad: u32,
}

/// Bytes of a `PlantAuthored` row (key, content).
const PLANT_TABLE_ROW_BYTES: u64 = 32;
const PLANT_ROW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::MeshPlantRow>() as u64;

/// The static-mesh instances drawn as composed plants, by instance row: what the
/// host names and the derivation reads. Cloneable; the clones share it.
#[derive(Clone, Debug, Default)]
pub struct PlantTable(Arc<std::sync::Mutex<PlantRows>>);

#[derive(Debug, Default)]
struct PlantRows {
    /// `[key, content]` a row; zeros: not a plant.
    rows: Vec<[[u32; 4]; 2]>,
    named: usize,
    /// Rows changed since the last upload.
    dirty: Option<(usize, usize)>,
    generation: u64,
}

impl PlantTable {
    /// Names the instance at `row` as a plant (its owned-geometry key and the content of
    /// its mesh), or with `None` as none.
    pub fn set(&self, row: u32, plant: Option<([u32; 4], [u32; 4])>) {
        let mut table = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let row = row as usize;
        let value = plant.map_or([[0; 4]; 2], |(key, content)| [key, content]);
        if row >= table.rows.len() {
            if plant.is_none() {
                return;
            }
            table.rows.resize(row + 1, [[0; 4]; 2]);
        }
        let old = table.rows[row];
        if old == value {
            return;
        }
        table.rows[row] = value;
        table.named =
            table.named + usize::from(value != [[0; 4]; 2]) - usize::from(old != [[0; 4]; 2]);
        table.dirty = Some(table.dirty.map_or((row, row + 1), |(from, to)| {
            (from.min(row), to.max(row + 1))
        }));
        table.generation += 1;
    }

    /// How many instances are named.
    pub fn named(&self) -> usize {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).named
    }
}

/// A buffer the derivation owns and publishes.
pub(crate) struct Output {
    pub(crate) label: &'static str,
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) rows: u32,
    pub(crate) row_bytes: u64,
    pub(crate) epoch: u64,
    pub(crate) content_generation: u64,
}

impl Output {
    pub(crate) fn new(device: &wgpu::Device, label: &'static str, row_bytes: u64) -> Self {
        Self {
            label,
            buffer: Self::allocate(device, label, row_bytes, 1),
            rows: 1,
            row_bytes,
            epoch: 1,
            content_generation: 1,
        }
    }

    pub(crate) fn allocate(
        device: &wgpu::Device,
        label: &str,
        row_bytes: u64,
        rows: u32,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: row_bytes * u64::from(rows.max(1)),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Hold at least `rows` rows (power-of-two growth), returning whether the
    /// buffer was replaced.
    pub(crate) fn ensure(&mut self, device: &wgpu::Device, rows: u32) -> bool {
        if rows <= self.rows {
            return false;
        }
        let rows = rows.next_power_of_two();
        self.buffer = Self::allocate(device, self.label, self.row_bytes, rows);
        self.rows = rows;
        self.epoch += 1;
        true
    }

    pub(crate) fn handle(&self) -> BufferHandle {
        BufferHandle {
            buffer: self.buffer.clone(),
            epoch: self.epoch,
            row_bytes: self.row_bytes,
            content_generation: self.content_generation,
        }
    }
}

/// The virtual-geometry scene derivation. See the module doc.
pub struct VirtualGeometryInstances {
    keys: VgInstanceKeys,
    control: VgInstanceControl,
    scatter: wgpu::ComputePipeline,
    classify: wgpu::ComputePipeline,
    compact: wgpu::ComputePipeline,
    impostors: wgpu::ComputePipeline,
    plants: wgpu::ComputePipeline,
    /// What the host names as plants ([`Self::set_plants`]).
    plant_table: PlantTable,
    /// The table on the GPU, and the listed plants and their count.
    plant_rows: Output,
    plant_list: Output,
    plant_count: Output,
    uniforms: wgpu::Buffer,
    /// Bound in place of an input that is not registered (yet).
    empty: wgpu::Buffer,
    /// Per object entity: its `VirtualGeometryComponent` row (flags | present bit, scale bits).
    by_owner: Output,
    /// Per static-mesh instance: the candidate row (flags 0 = inactive).
    candidates: Output,
    instances: Output,
    count: Output,
    suppressed: Output,
    classic: Output,
    last_signature: Option<u64>,
    reported: Vec<BufferKey>,
}

impl VirtualGeometryInstances {
    pub fn new(device: &wgpu::Device, keys: VgInstanceKeys) -> Self {
        let module = helio_core::shader::module(device, "VG Instances", &shader_source());
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            keys,
            control: VgInstanceControl(Arc::new(AtomicBool::new(true))),
            scatter: pipeline("cs_scatter_overrides"),
            classify: pipeline("cs_classify"),
            compact: pipeline("cs_compact"),
            impostors: pipeline("cs_impostors"),
            plants: pipeline("cs_plants"),
            plant_table: PlantTable::default(),
            plant_rows: Output::new(device, "VG Plant Table", PLANT_TABLE_ROW_BYTES),
            plant_list: Output::new(device, "Mesh Plant List", PLANT_ROW_BYTES),
            plant_count: Output::new(device, "Mesh Plant Count", 16),
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG Instances Uniforms"),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            empty: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG Instances Empty Input"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            by_owner: Output::new(device, "VG Overrides By Owner", 8),
            candidates: Output::new(device, "VG Instance Candidates", VG_INSTANCE_ROW_BYTES),
            instances: Output::new(device, "VG Instances", VG_INSTANCE_ROW_BYTES),
            count: Output::new(device, "VG Instance Count", VG_INSTANCE_COUNT_ROW_BYTES),
            suppressed: Output::new(device, "LOD Suppressed", LOD_SUPPRESSED_ROW_BYTES),
            classic: Output::new(device, "Classic Suppressed", CLASSIC_SUPPRESSED_ROW_BYTES),
            last_signature: None,
            reported: Vec::new(),
        }
    }

    /// Reads the plants from `table`.
    pub fn set_plants(&mut self, table: PlantTable) {
        self.plant_table = table;
    }

    /// Brings the GPU table up to the host's: whether a plant is named, and the
    /// table's generation.
    fn upload_plants(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> (bool, u64) {
        let table = Arc::clone(&self.plant_table.0);
        let mut table = table.lock().unwrap_or_else(|p| p.into_inner());
        let rows = u32::try_from(table.rows.len()).unwrap_or(u32::MAX);
        if self.plant_rows.ensure(device, rows) {
            table.dirty = Some((0, table.rows.len()));
        }
        if let Some((from, to)) = table.dirty.take() {
            queue.write_buffer(
                &self.plant_rows.buffer,
                from as u64 * PLANT_TABLE_ROW_BYTES,
                bytemuck::cast_slice(&table.rows[from..to]),
            );
        }
        (table.named != 0, table.generation)
    }

    /// The runtime enable switch (on by default).
    pub fn control(&self) -> VgInstanceControl {
        self.control.clone()
    }

    /// `key`'s buffer when registered with the expected row size. A size
    /// mismatch is reported once and treated as missing.
    fn input<'a>(
        &mut self,
        inputs: &'a helio_core::SceneBufferProjection,
        key: BufferKey,
        row_bytes: u64,
    ) -> Option<&'a BufferHandle> {
        let handle = inputs.get(key)?;
        if handle.row_bytes != 0 && handle.row_bytes != row_bytes {
            if !self.reported.contains(&key) {
                self.reported.push(key);
                tracing::error!(
                    "virtual geometry: buffer {key:?} has {}-byte rows, expected {row_bytes}; \
                     nothing is virtual-geometry active",
                    handle.row_bytes
                );
            }
            return None;
        }
        Some(handle)
    }

    fn outputs(&self) -> Vec<(BufferKey, BufferHandle)> {
        vec![
            (VG_INSTANCES_KEY, self.instances.handle()),
            (VG_INSTANCE_COUNT_KEY, self.count.handle()),
            (LOD_SUPPRESSED_KEY, self.suppressed.handle()),
            (CLASSIC_SUPPRESSED_KEY, self.classic.handle()),
            (
                helio_mesh_api::MESH_PLANT_LIST.key(),
                self.plant_list.handle(),
            ),
            (
                helio_mesh_api::MESH_PLANT_COUNT.key(),
                self.plant_count.handle(),
            ),
        ]
    }
}

fn rows_of(handle: &BufferHandle, row_bytes: u64) -> u32 {
    (handle.buffer.size() / row_bytes).min(u64::from(u32::MAX)) as u32
}

fn signature(handles: &[Option<&BufferHandle>], extra: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    };
    for handle in handles {
        match handle {
            Some(handle) => {
                mix(handle.epoch);
                mix(handle.content_generation);
                mix(handle.buffer.size());
            }
            None => mix(u64::MAX),
        }
    }
    for value in extra {
        mix(*value);
    }
    hash
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("VG Instances"),
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    })
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl SceneDerivation for VirtualGeometryInstances {
    fn name(&self) -> &'static str {
        "VirtualGeometryInstances"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let keys = self.keys;
        let inputs = ctx.inputs;
        let owners = self.input(inputs, keys.owners, OWNER_ROW_BYTES);
        let generations = self.input(inputs, keys.generations, GENERATION_ROW_BYTES);
        let override_handles = self.input(inputs, keys.override_handles, HANDLE_ROW_BYTES);
        let overrides = self.input(inputs, keys.overrides, OVERRIDE_ROW_BYTES);
        let section_handles = self.input(inputs, keys.section_handles, HANDLE_ROW_BYTES);
        let vg_assets = self.input(inputs, keys.vg_assets, VG_ASSET_ROW_BYTES);
        let objects = self.input(inputs, OBJECTS_KEY, OBJECT_ROW_BYTES);
        let asset_ready = self.input(inputs, VG_ASSET_READY_KEY, VG_ASSET_READY_ROW_BYTES);
        let impostor_keys = self.input(inputs, keys.impostor_keys, VG_ASSET_ROW_BYTES);
        let impostor_ready = self.input(inputs, IMPOSTOR_READY_KEY, IMPOSTOR_READY_ROW_BYTES);
        let enabled = self.control.enabled();

        let instance_rows = section_handles.map_or(0, |h| rows_of(h, HANDLE_ROW_BYTES));
        let entity_rows = generations.map_or(0, |h| rows_of(h, GENERATION_ROW_BYTES));
        let override_rows = override_handles.map_or(0, |h| rows_of(h, HANDLE_ROW_BYTES));

        let grew = self.candidates.ensure(ctx.device, instance_rows)
            | self.instances.ensure(ctx.device, instance_rows);
        let grew = grew
            | self.by_owner.ensure(ctx.device, entity_rows)
            | self.suppressed.ensure(ctx.device, entity_rows);
        let (plants, plants_generation) = self.upload_plants(ctx.device, ctx.queue);
        let grew = grew | (plants && self.plant_list.ensure(ctx.device, instance_rows));
        let object_rows = objects.map_or(0, |h| rows_of(h, OBJECT_ROW_BYTES));
        let grew = grew | self.classic.ensure(ctx.device, object_rows);

        // What is read of an object row is its structure (mesh slot and
        // generation, flags): a frame that only moved objects changes none of
        // the outputs, so it must not rerun this or move their generations
        // (the object batch would re-sort and the VG BVH rebuild every frame
        // anything moves). The join's structure marker says when the rows
        // changed in a way read here; without one every change counts.
        let structure = inputs.get(OBJECTS_STRUCTURE_KEY);
        let (objects_input, objects_layout) = match (structure, objects) {
            (Some(structure), Some(objects)) => {
                (Some(structure), [objects.epoch, objects.buffer.size()])
            }
            _ => (objects, [0, 0]),
        };
        let signature = signature(
            &[
                owners,
                generations,
                override_handles,
                overrides,
                section_handles,
                vg_assets,
                objects_input,
                asset_ready,
                impostor_keys,
                impostor_ready,
            ],
            &[
                objects_layout[0],
                objects_layout[1],
                u64::from(enabled),
                self.candidates.epoch,
                self.instances.epoch,
                self.by_owner.epoch,
                self.suppressed.epoch,
                self.classic.epoch,
                plants_generation,
                self.plant_list.epoch,
            ],
        );
        let mut recorded = false;
        if grew || self.last_signature != Some(signature) {
            helio_core::cpu_scope!("VirtualGeometryInstances");
            self.last_signature = Some(signature);
            recorded = true;
            encoder.clear_buffer(&self.by_owner.buffer, 0, None);
            encoder.clear_buffer(&self.candidates.buffer, 0, None);
            encoder.clear_buffer(&self.instances.buffer, 0, None);
            encoder.clear_buffer(&self.count.buffer, 0, None);
            encoder.clear_buffer(&self.suppressed.buffer, 0, None);
            encoder.clear_buffer(&self.classic.buffer, 0, None);
            encoder.clear_buffer(&self.plant_count.buffer, 0, None);
            if let (
                Some(owners),
                Some(generations),
                Some(section_handles),
                Some(vg_assets),
                Some(objects),
            ) = (owners, generations, section_handles, vg_assets, objects)
            {
                let empty = &self.empty;
                let override_handles = override_handles.map_or(empty, |h| &h.buffer);
                let overrides = overrides.map_or(empty, |h| &h.buffer);
                let asset_ready = asset_ready.map_or(empty, |h| &h.buffer);
                ctx.queue.write_buffer(
                    &self.uniforms,
                    0,
                    bytemuck::bytes_of(&Uniforms {
                        instance_rows: instance_rows.min(self.candidates.rows),
                        override_rows,
                        flags: u32::from(enabled),
                        _pad: 0,
                    }),
                );
                let device: &wgpu::Device = ctx.device;
                let scatter = bind(
                    device,
                    &self.scatter,
                    &[
                        entry(0, &self.uniforms),
                        entry(1, &owners.buffer),
                        entry(2, &generations.buffer),
                        entry(3, override_handles),
                        entry(4, overrides),
                        entry(9, &self.by_owner.buffer),
                    ],
                );
                let classify = bind(
                    device,
                    &self.classify,
                    &[
                        entry(0, &self.uniforms),
                        entry(1, &owners.buffer),
                        entry(5, &section_handles.buffer),
                        entry(6, &vg_assets.buffer),
                        entry(7, &objects.buffer),
                        entry(8, asset_ready),
                        entry(9, &self.by_owner.buffer),
                        entry(10, &self.candidates.buffer),
                        entry(11, &self.suppressed.buffer),
                        entry(14, &self.classic.buffer),
                    ],
                );
                let compact = bind(
                    device,
                    &self.compact,
                    &[
                        entry(0, &self.uniforms),
                        entry(10, &self.candidates.buffer),
                        entry(12, &self.instances.buffer),
                        entry(13, &self.count.buffer),
                    ],
                );
                let mut run = |label: &'static str,
                               pipeline: &wgpu::ComputePipeline,
                               bind_group: &wgpu::BindGroup,
                               workgroups: u32| {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(workgroups, 1, 1);
                };
                run(
                    "VG Scatter Overrides",
                    &self.scatter,
                    &scatter,
                    override_rows.div_ceil(WORKGROUP).max(1),
                );
                run(
                    "VG Classify Instances",
                    &self.classify,
                    &classify,
                    instance_rows.div_ceil(WORKGROUP).max(1),
                );
                if let (Some(keys), Some(ready)) = (impostor_keys, impostor_ready) {
                    let impostors = bind(
                        device,
                        &self.impostors,
                        &[
                            entry(0, &self.uniforms),
                            entry(5, &section_handles.buffer),
                            entry(7, &objects.buffer),
                            entry(10, &self.candidates.buffer),
                            entry(14, &self.classic.buffer),
                            entry(15, &keys.buffer),
                            entry(16, &ready.buffer),
                        ],
                    );
                    run(
                        "Impostor Instances",
                        &self.impostors,
                        &impostors,
                        instance_rows.div_ceil(WORKGROUP).max(1),
                    );
                }
                if plants {
                    let listed = bind(
                        device,
                        &self.plants,
                        &[
                            entry(0, &self.uniforms),
                            entry(1, &owners.buffer),
                            entry(5, &section_handles.buffer),
                            entry(6, &vg_assets.buffer),
                            entry(7, &objects.buffer),
                            entry(10, &self.candidates.buffer),
                            entry(11, &self.suppressed.buffer),
                            entry(14, &self.classic.buffer),
                            entry(17, &self.plant_rows.buffer),
                            entry(18, &self.plant_list.buffer),
                            entry(19, &self.plant_count.buffer),
                        ],
                    );
                    run(
                        "Mesh Plants",
                        &self.plants,
                        &listed,
                        instance_rows.div_ceil(WORKGROUP).max(1),
                    );
                }
                run("VG Compact Instances", &self.compact, &compact, 1);
            }
            self.instances.content_generation += 1;
            self.count.content_generation += 1;
            self.suppressed.content_generation += 1;
            self.classic.content_generation += 1;
            self.plant_list.content_generation += 1;
            self.plant_count.content_generation += 1;
        }
        SceneDerivationOutput {
            buffers: self.outputs(),
            flushed: Vec::new(),
            recorded,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader parses and validates (no device needed), and its structs
    /// have the sizes of the Rust rows.
    #[test]
    fn shader_validates_and_layouts_match() {
        let source = shader_source();
        let module = naga::front::wgsl::parse_str(&source).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let size_of_struct = |name: &str| {
            let (handle, _) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing {name}"));
            layouter[handle].size as usize
        };
        assert_eq!(
            size_of_struct("AssetReady"),
            std::mem::size_of::<VgAssetReadyRow>()
        );
        assert_eq!(
            size_of_struct("Override"),
            std::mem::size_of::<crate::components::VgOverrideGpu>()
        );
        assert_eq!(
            size_of_struct("VgInstance"),
            std::mem::size_of::<GpuVgInstance>()
        );
        assert_eq!(size_of_struct("Owner") as u64, OWNER_ROW_BYTES);
        assert_eq!(size_of_struct("Uniforms"), std::mem::size_of::<Uniforms>());
    }

    #[test]
    fn padding_rows_sort_last_and_never_match() {
        let pad = VgAssetReadyRow::PADDING;
        assert_eq!(pad.flags & VG_ASSET_READY_FLAG_READY, 0, "never ready");
        let real = VgAssetReadyRow {
            content: VgAssetReadyRow::content_words([u64::MAX - 1, u64::MAX]),
            ..VgAssetReadyRow::PADDING
        };
        assert!(pad.sort_key() > real.sort_key());
    }

    #[test]
    fn standard_keys_name_the_published_buffers() {
        let keys = VgInstanceKeys::standard();
        assert_eq!(keys.overrides, BufferKey::of("vg_instance_overrides"));
        assert_eq!(
            keys.override_handles,
            BufferKey::of("vg_instance_overrides::handles")
        );
    }
}
