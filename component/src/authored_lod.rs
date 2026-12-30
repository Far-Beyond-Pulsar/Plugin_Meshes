//! Per-view selection for authored mesh LOD.
//!
//! This only resolves policy. The selected asset id is kept as data, not as a
//! strong SceneDB asset reference; render demand and geometry residency are
//! handled by the view's LOD asset bridge.
//!
//! The selection reruns whenever the camera moves, so its GPU objects are
//! persistent ([`crate::gpu`]): bind groups are rebuilt only when a bound
//! buffer is replaced, demand is read back through a ring of reused
//! buffers, and uniforms and tables go through the shared upload pool only
//! when their bytes change.
//!
//! A selected level is written into the scene join's own object rows: there is
//! one list of them, so whatever the join says of a row between two joins (its
//! previous transform once it stands still) holds for every reader. While no
//! level is resident, nothing is written and the rows' generation is the
//! join's step for step.

use engine_backend::gpu::{ReadbackRing, Uploads};
use helio_core::gpu_cache::BindGroupSlot;
use helio_core::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
    SceneDerivationOutput,
};
use helio_pass_object_batch::scene_join::{
    OBJECTS_KEY, OBJECTS_MOVED_KEY, OBJECTS_STRUCTURE_KEY, SceneJoinKeys,
};
use pulsar_scenedb::AssetId;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::mesh_cache::{MeshMaterialSlot, MeshSection};

const OWNER_ROW_BYTES: u64 = 12;
const TRANSFORM_ROW_BYTES: u64 = 48;
const HANDLE_ROW_BYTES: u64 = 8;
const BOUNDS_ROW_BYTES: u64 = 16;
const LEVEL_ROW_BYTES: u64 = 24;
const SELECTION_ROW_BYTES: u64 = 28;
const OBJECT_ROW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::StaticObjectRow>() as u64;
const ASSET_ROW_BYTES: u64 = 64;
const SECTION_ROW_BYTES: u64 = 12;
const BASE_SECTION_ROW_BYTES: u64 =
    std::mem::size_of::<crate::components::MeshSectionDraw>() as u64;
const WORKGROUP: u32 = 64;

pub const LOD_SELECTIONS_KEY: BufferKey = BufferKey::of("authored_lod_selections");
/// Generic per-object-entity "skip authored LOD" flags published by whatever
/// system draws those objects' detail itself (virtual geometry). Optional.
const LOD_SUPPRESSED_KEY: BufferKey = BufferKey::of("lod_suppressed");
const LOD_ASSETS_KEY: BufferKey = BufferKey::of("authored_lod_assets");
const LOD_SECTIONS_KEY: BufferKey = BufferKey::of("authored_lod_sections");
const VERTEX_POOL_KEY: BufferKey = helio_mesh_api::MESH_VERTICES.key();
const INDEX_POOL_KEY: BufferKey = helio_mesh_api::MESH_INDICES.key();

/// Source buffers emitted by SceneDB and the transform derivation.
#[derive(Clone, Copy, Debug)]
pub struct AuthoredLodKeys {
    /// What the scene join makes the object rows of.
    pub meshes: SceneJoinKeys,
    pub level_handles: BufferKey,
    pub levels: BufferKey,
    pub camera: BufferKey,
}

impl AuthoredLodKeys {
    /// The engine's object rows and this crate's components.
    pub fn standard() -> Self {
        let context = engine_backend::scene::object_join_context(false);
        Self {
            meshes: crate::drawing::scene_join_keys(&context),
            level_handles: BufferKey::of("lod_component_levels::handles"),
            levels: BufferKey::of("lod_component_levels"),
            camera: helio_core::CAMERA_BUFFER_KEY,
        }
    }
}

/// GPU output for one authored LOD component entity. Rows are keyed by the
/// component entity index so the delayed residency bridge can consume them
/// without scanning `World`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LodSelectionRow {
    pub level_index: u32,
    pub valid: u32,
    pub mesh_asset: [u32; 4],
    pub camera_distance: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct AssetGeometryRow {
    mesh_asset: [u32; 4],
    vertex_offset: u32,
    index_offset: u32,
    section_offset: u32,
    section_count: u32,
    group_offset: u32,
    group_count: u32,
    _pad: [u32; 2],
    bounds_local: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct AssetSectionRow {
    first_index: u32,
    index_count: u32,
    material_key: u32,
}

/// How a level's sections are drawn in a base mesh's object rows, one row a
/// base section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LodDraw {
    /// Every material of the level is one of the base mesh's: each draws in
    /// the first base section of it, and the others draw nothing.
    Material,
    /// Not so, but both have as many sections: the i-th draws as the i-th.
    Position,
    /// Neither: the base mesh is drawn.
    Base,
}

/// A level mesh's sections, as the apply kernel reads them.
#[derive(Debug, Default)]
pub(crate) struct LevelSections {
    sections: Vec<AssetSectionRow>,
    /// One row a material, over all its sections; empty when a section has no
    /// name, or a material's sections are not one index range.
    groups: Vec<AssetSectionRow>,
    /// The names of the level's materials, as its sections draw them.
    pub(crate) materials: Vec<String>,
}

impl LevelSections {
    /// A mesh without sections is one, of all `index_count` indices.
    pub(crate) fn new(
        sections: &[MeshSection],
        slots: &[MeshMaterialSlot],
        index_count: u32,
    ) -> Self {
        let whole = [MeshSection {
            first_index: 0,
            index_count,
            material_slot: 0,
        }];
        let sections = match sections {
            [] if index_count > 0 => &whole[..],
            sections => sections,
        };
        let mut level = Self::default();
        // Per group: the end of its index range.
        let mut ends: Vec<u32> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        let mut unnamed = false;
        for section in sections {
            let name = slots
                .get(section.material_slot as usize)
                .map_or("", |slot| slot.name.as_str());
            let key = crate::components::material_key(name);
            level.sections.push(AssetSectionRow {
                first_index: section.first_index,
                index_count: section.index_count,
                material_key: key,
            });
            unnamed |= key == 0;
            let end = section.first_index + section.index_count;
            match level.groups.iter().position(|g| g.material_key == key) {
                Some(at) => {
                    let group = &mut level.groups[at];
                    group.first_index = group.first_index.min(section.first_index);
                    ends[at] = ends[at].max(end);
                    counts[at] += section.index_count;
                }
                None => {
                    level.materials.push(name.to_owned());
                    level.groups.push(AssetSectionRow {
                        first_index: section.first_index,
                        index_count: 0,
                        material_key: key,
                    });
                    ends.push(end);
                    counts.push(section.index_count);
                }
            }
        }
        let mut split = false;
        for ((group, end), count) in level.groups.iter_mut().zip(ends).zip(counts) {
            group.index_count = count;
            split |= end - group.first_index != count;
        }
        if unnamed || split {
            level.groups.clear();
        }
        level
    }

    /// How the level draws over a base mesh whose sections have `base_keys`
    /// (the same rule as `authored_lod_apply.wgsl`).
    pub(crate) fn draw(&self, base_keys: &[u32]) -> LodDraw {
        if !self.groups.is_empty()
            && self
                .groups
                .iter()
                .all(|group| base_keys.contains(&group.material_key))
        {
            LodDraw::Material
        } else if self.sections.len() == base_keys.len() {
            LodDraw::Position
        } else {
            LodDraw::Base
        }
    }
}

/// The sections of the level meshes this view has drawn, for what reports the
/// levels that cannot be drawn ([`crate::lod_findings`]).
#[derive(Default)]
pub(crate) struct LodLevels {
    /// Moves when a level is added or changes.
    generation: AtomicU64,
    levels: Mutex<HashMap<AssetId, Arc<LevelSections>>>,
}

impl LodLevels {
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(crate) fn get(&self) -> HashMap<AssetId, Arc<LevelSections>> {
        self.levels
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    fn insert(&self, asset: AssetId, level: Arc<LevelSections>) {
        self.levels
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(asset, level);
        self.generation.fetch_add(1, Ordering::Release);
    }
}

pub struct AuthoredLodSelection {
    keys: AuthoredLodKeys,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniforms: wgpu::Buffer,
    apply_uniforms: wgpu::Buffer,
    output: Option<wgpu::Buffer>,
    output_rows: u32,
    output_epoch: u64,
    output_generation: u64,
    last_signature: Option<u64>,
    /// The selection rows read back for asset demand.
    demand: ReadbackRing,
    select_group: BindGroupSlot,
    apply_group: BindGroupSlot,
    uploads: Uploads,
    /// The uniform bytes last uploaded (rewritten only when they change).
    written_uniforms: Option<SelectionUniforms>,
    written_apply_uniforms: Option<ApplyUniforms>,
    requested_assets: HashSet<AssetId>,
    levels: Arc<LodLevels>,
    active_assets: HashMap<AssetId, ActiveLodAsset>,
    mirror: Option<pulsar_scenedb::gpu::GpuMirrorHandle>,
    apply_pipeline: wgpu::ComputePipeline,
    apply_layout: wgpu::BindGroupLayout,
    rows: LevelledRows,
    asset_table: Option<wgpu::Buffer>,
    asset_table_rows: u32,
    asset_table_epoch: u64,
    asset_table_generation: u64,
    section_table: Option<wgpu::Buffer>,
    section_table_rows: u32,
    section_table_epoch: u64,
    section_table_generation: u64,
    last_asset_table_signature: Option<u64>,
    lod_selection_signature: Option<u64>,
    lod_selection_generation: u64,
    last_structure_signature: Option<u64>,
    output_structure_generation: u64,
    /// Bound in place of `lod_suppressed` while nothing publishes it (zeroed).
    no_suppression: wgpu::Buffer,
}

/// What the scene join's object rows hold of the levels, and since when.
#[derive(Default)]
struct LevelledRows {
    /// The epoch and generation of the join's rows last seen.
    joined: Option<(u64, u64)>,
    /// The selection and tables last seen.
    levels_signature: Option<u64>,
    /// Some row may draw a level, not its base mesh.
    applied: bool,
    /// Moves when the join rewrote rows or a level did.
    generation: u64,
    /// The `generation` the join's list of moved rows says everything of, or 0.
    moved_generation: u64,
}

struct ActiveLodAsset {
    _mesh: Arc<crate::components::LoadedMesh>,
    sections: Arc<LevelSections>,
    _gpu: crate::components::LoadedMeshGpuLease,
}

/// Demand copies in flight at once: the frames the GPU may run behind, plus
/// the one being read.
const DEMAND_RING: usize = 3;

impl AuthoredLodSelection {
    /// `uploads`: the staging pool of the encoder scene derivations record
    /// into.
    pub fn new(
        device: &wgpu::Device,
        keys: AuthoredLodKeys,
        mirror: Option<pulsar_scenedb::gpu::GpuMirrorHandle>,
        uploads: Uploads,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Authored LOD Selection Layout"),
            entries: &[
                layout_entry(0, wgpu::BufferBindingType::Uniform),
                layout_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(6, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(7, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
                layout_entry(9, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        // The prelude brings the frame's camera.
        // The scene join's rows and frame-origin rebasing, and the prelude's
        // camera.
        let module = helio_core::shader::module(
            device,
            "Authored LOD Selection",
            helio_scene_join::join_source(include_str!("authored_lod.wgsl")).as_str(),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Authored LOD Selection Pipeline Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Authored LOD Selection"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_select_authored_lod"),
            compilation_options: Default::default(),
            cache: None,
        });
        let apply_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Authored LOD Apply Layout"),
            entries: &[
                layout_entry(0, wgpu::BufferBindingType::Uniform),
                layout_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                layout_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(6, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(7, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(8, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(9, wgpu::BufferBindingType::Storage { read_only: true }),
                layout_entry(10, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let apply_module = helio_core::shader::module(
            device,
            "Authored LOD Apply",
            helio_scene_join::join_source(&format!(
                "{}\n{}\n{}",
                helio_mesh_api::OBJECT_ROW_SNIPPET.source,
                helio_mesh_api::MESH_JOIN_ROWS_SNIPPET.source,
                include_str!("authored_lod_apply.wgsl")
            ))
            .as_str(),
        );
        let apply_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Authored LOD Apply Pipeline Layout"),
                bind_group_layouts: &[Some(&apply_layout)],
                immediate_size: 0,
            });
        let apply_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Authored LOD Apply"),
            layout: Some(&apply_pipeline_layout),
            module: &apply_module,
            entry_point: Some("cs_apply_authored_lod"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD Selection Uniforms"),
            size: std::mem::size_of::<SelectionUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let apply_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD Apply Uniforms"),
            size: std::mem::size_of::<ApplyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            keys,
            layout,
            pipeline,
            uniforms,
            apply_uniforms,
            output: None,
            output_rows: 0,
            output_epoch: 0,
            output_generation: 0,
            last_signature: None,
            demand: ReadbackRing::new("Authored LOD Demand Readback", DEMAND_RING),
            select_group: BindGroupSlot::default(),
            apply_group: BindGroupSlot::default(),
            uploads,
            written_uniforms: None,
            written_apply_uniforms: None,
            requested_assets: HashSet::new(),
            levels: Arc::default(),
            active_assets: HashMap::new(),
            mirror,
            apply_pipeline,
            apply_layout,
            rows: LevelledRows::default(),
            asset_table: None,
            asset_table_rows: 0,
            asset_table_epoch: 0,
            asset_table_generation: 0,
            section_table: None,
            section_table_rows: 0,
            section_table_epoch: 0,
            section_table_generation: 0,
            last_asset_table_signature: None,
            lod_selection_signature: None,
            lod_selection_generation: 0,
            last_structure_signature: None,
            output_structure_generation: 0,
            no_suppression: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Authored LOD No Suppression"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// The sections of the levels drawn, shared with what reports on them.
    pub(crate) fn levels(&self) -> Arc<LodLevels> {
        self.levels.clone()
    }

    fn ensure_output(&mut self, device: &wgpu::Device, rows: u32) -> bool {
        if self.output.is_some() && rows <= self.output_rows {
            return false;
        }
        self.output_rows = rows.max(1).next_power_of_two();
        self.output = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD Selections"),
            size: u64::from(self.output_rows) * SELECTION_ROW_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        self.output_epoch = self.output_epoch.wrapping_add(1).max(1);
        true
    }

    fn refresh_asset_tables(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        let mut ids = self.active_assets.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable_by_key(|id| id.0);
        let mut assets = Vec::with_capacity(ids.len());
        let mut sections: Vec<AssetSectionRow> = Vec::new();
        for id in ids {
            let Some(active) = self.active_assets.get(&id) else {
                continue;
            };
            let vertex = active._gpu.vertex_range();
            let index = active._gpu.index_range();
            let section_offset = sections.len() as u32;
            sections.extend_from_slice(&active.sections.sections);
            let section_count = sections.len() as u32 - section_offset;
            let group_offset = sections.len() as u32;
            sections.extend_from_slice(&active.sections.groups);
            let group_count = sections.len() as u32 - group_offset;
            assets.push(AssetGeometryRow {
                mesh_asset: asset_words(id),
                vertex_offset: vertex.offset,
                index_offset: index.offset,
                section_offset,
                section_count,
                group_offset,
                group_count,
                _pad: [0; 2],
                bounds_local: active._mesh.bounds_local,
            });
        }
        let asset_bytes = bytemuck::cast_slice(&assets);
        let section_bytes = bytemuck::cast_slice(&sections);
        let mut sig = signature(&[]);
        for bytes in [asset_bytes, section_bytes] {
            for byte in bytes {
                sig ^= u64::from(*byte);
                sig = sig.wrapping_mul(0x0100_0000_01b3);
            }
        }
        sig ^= assets.len() as u64;
        sig = sig.wrapping_mul(0x0100_0000_01b3);
        sig ^= sections.len() as u64;
        if self.last_asset_table_signature == Some(sig) {
            return false;
        }
        self.last_asset_table_signature = Some(sig);
        self.asset_table_rows = assets.len().max(1) as u32;
        self.section_table_rows = sections.len().max(1) as u32;
        self.asset_table = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD Asset Geometry"),
            size: u64::from(self.asset_table_rows) * ASSET_ROW_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.section_table = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD Asset Sections"),
            size: u64::from(self.section_table_rows) * SECTION_ROW_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        // The tables change only with the set of resident LOD assets.
        if let Some(buffer) = &self.asset_table {
            let default = AssetGeometryRow::default();
            let bytes = if assets.is_empty() {
                bytemuck::bytes_of(&default)
            } else {
                asset_bytes
            };
            self.uploads.write(encoder, buffer, 0, bytes);
        }
        if let Some(buffer) = &self.section_table {
            let default = AssetSectionRow::default();
            let bytes = if sections.is_empty() {
                bytemuck::bytes_of(&default)
            } else {
                section_bytes
            };
            self.uploads.write(encoder, buffer, 0, bytes);
        }
        self.asset_table_epoch = self.asset_table_epoch.wrapping_add(1).max(1);
        self.section_table_epoch = self.section_table_epoch.wrapping_add(1).max(1);
        self.asset_table_generation = self.asset_table_generation.wrapping_add(1).max(1);
        self.section_table_generation = self.section_table_generation.wrapping_add(1).max(1);
        true
    }

    fn append_geometry_pool_outputs(&self, buffers: &mut Vec<(BufferKey, BufferHandle)>) {
        let Some(mirror) = self.mirror.as_ref() else {
            return;
        };
        for key in [VERTEX_POOL_KEY, INDEX_POOL_KEY] {
            let Some(handle) = mirror.store().resolve_buffer_handle(key) else {
                continue;
            };
            buffers.push((
                key,
                BufferHandle {
                    buffer: handle.buffer,
                    epoch: handle.epoch,
                    row_bytes: handle.row_bytes,
                    content_generation: handle.content_generation,
                },
            ));
        }
    }

    /// Writes the selected levels into the join's object rows (`resident`:
    /// some level is), or puts the base meshes back, when the rows or the
    /// levels changed. Returns whether it recorded anything, or `None` for
    /// rows it cannot read, which stay the join's.
    fn apply_levels(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
        [selections, assets, sections]: [&BufferHandle; 3],
        resident: bool,
    ) -> Option<bool> {
        let keys = self.keys.meshes;
        let input = |key, row_bytes| {
            ctx.inputs
                .get(key)
                .filter(|handle: &&BufferHandle| valid_row_size(handle, row_bytes))
        };
        let objects = input(OBJECTS_KEY, OBJECT_ROW_BYTES)?;
        let owners = input(keys.owners, OWNER_ROW_BYTES)?;
        let section_handles = input(keys.section_handles, HANDLE_ROW_BYTES)?;
        let base_sections = input(keys.mesh_sections, BASE_SECTION_ROW_BYTES)?;
        let vertex_handles = input(keys.vertex_handles, HANDLE_ROW_BYTES)?;
        let index_handles = input(keys.index_handles, HANDLE_ROW_BYTES)?;
        let mesh_bounds = input(keys.mesh_bounds, BOUNDS_ROW_BYTES)?;

        let joined = (objects.epoch, objects.content_generation);
        let last_joined = self.rows.joined.replace(joined);
        let rows_changed = last_joined != Some(joined);
        let levels = signature(&[selections, assets, sections]);
        let levels_changed = self.rows.levels_signature.replace(levels) != Some(levels);
        let run = (resident || self.rows.applied) && (rows_changed || levels_changed);
        if !rows_changed && !run {
            return Some(false);
        }
        self.rows.generation += 1;
        // The join's list of moved rows says all that changed when only the
        // join changed anything, one step of it since the last time here.
        let listed = ctx
            .inputs
            .get(OBJECTS_MOVED_KEY)
            .is_some_and(|moved| moved.content_generation == objects.content_generation)
            && last_joined == Some((joined.0, joined.1.wrapping_sub(1)))
            && !(run && levels_changed);
        self.rows.moved_generation = if listed { self.rows.generation } else { 0 };
        if !run {
            return Some(false);
        }
        self.rows.applied = resident;
        let rows = (objects.buffer.size() / OBJECT_ROW_BYTES).min(u64::from(u32::MAX)) as u32;
        let uniforms = ApplyUniforms {
            object_rows: rows,
            _pad: [0; 3],
        };
        if self.written_apply_uniforms != Some(uniforms) {
            self.uploads.write(
                encoder,
                &self.apply_uniforms,
                0,
                bytemuck::bytes_of(&uniforms),
            );
            self.written_apply_uniforms = Some(uniforms);
        }
        let bind_group = self.apply_group.buffers(
            ctx.device,
            &self.apply_layout,
            "Authored LOD Apply Bind Group",
            &[
                &self.apply_uniforms,
                &objects.buffer,
                &owners.buffer,
                &section_handles.buffer,
                &selections.buffer,
                &assets.buffer,
                &sections.buffer,
                &base_sections.buffer,
                &vertex_handles.buffer,
                &index_handles.buffer,
                &mesh_bounds.buffer,
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Authored LOD Apply"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.apply_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(rows.div_ceil(WORKGROUP), 1, 1);
        Some(true)
    }

    /// The object rows, the join's list of the moved ones and its structure
    /// marker, with the generations they have once the levels are applied.
    fn levelled_outputs(
        &mut self,
        inputs: &SceneBufferProjection,
        tables: [&BufferHandle; 2],
        buffers: &mut Vec<(BufferKey, BufferHandle)>,
    ) {
        let structure = inputs.get(OBJECTS_STRUCTURE_KEY).map(|source| {
            let structure_signature = signature(&[source, tables[0], tables[1]])
                ^ self.lod_selection_generation.rotate_left(37);
            if self.last_structure_signature != Some(structure_signature) {
                self.last_structure_signature = Some(structure_signature);
                self.output_structure_generation =
                    self.output_structure_generation.wrapping_add(1).max(1);
            }
            self.output_structure_generation
        });
        for (key, generation) in [
            (OBJECTS_KEY, Some(self.rows.generation)),
            (OBJECTS_MOVED_KEY, Some(self.rows.moved_generation)),
            (OBJECTS_STRUCTURE_KEY, structure),
        ] {
            if let (Some(source), Some(content_generation)) = (inputs.get(key), generation) {
                let handle = BufferHandle {
                    content_generation,
                    ..source.clone()
                };
                buffers.push((key, handle));
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SelectionUniforms {
    component_rows: u32,
    _pad: [u32; 3],
    /// The frame's world origin (`helio_scene_join::origin_pair`).
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ApplyUniforms {
    object_rows: u32,
    _pad: [u32; 3],
}

impl SceneDerivation for AuthoredLodSelection {
    fn name(&self) -> &'static str {
        "AuthoredLodSelection"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        self.poll_asset_demand();
        self.refresh_resident_assets();
        let projection = ctx.inputs;
        let owners = projection.get(self.keys.meshes.owners);
        let generations = projection.get(self.keys.meshes.generations);
        let hidden = projection.get(self.keys.meshes.hidden);
        let transforms = projection.get(self.keys.meshes.transforms);
        let handles = projection.get(self.keys.level_handles);
        let levels = projection.get(self.keys.levels);
        let camera = projection.get(self.keys.camera);
        let component_rows = handles.map_or(0, |h| (h.buffer.size() / HANDLE_ROW_BYTES) as u32);
        let owner_rows = owners.map_or(0, |h| (h.buffer.size() / OWNER_ROW_BYTES) as u32);
        let grew = self.ensure_output(ctx.device, owner_rows);
        let output = self.output.as_ref().expect("LOD output allocated").clone();
        if grew {
            encoder.clear_buffer(&output, 0, None);
            self.output_generation = self.output_generation.wrapping_add(1).max(1);
        }
        let mut recorded = grew;
        let input_rows = (
            owners,
            generations,
            hidden,
            transforms,
            handles,
            levels,
            camera,
        );
        if let (
            Some(owners),
            Some(generations),
            Some(hidden),
            Some(transforms),
            Some(handles),
            Some(levels),
            Some(camera),
        ) = input_rows
        {
            let valid = valid_row_size(owners, OWNER_ROW_BYTES)
                && valid_row_size(generations, 4)
                && valid_row_size(hidden, 4)
                && valid_row_size(transforms, TRANSFORM_ROW_BYTES)
                && valid_row_size(handles, HANDLE_ROW_BYTES)
                && valid_row_size(levels, LEVEL_ROW_BYTES)
                && valid_row_size(
                    camera,
                    std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
                );
            if valid {
                let mut input_signature = signature(&[
                    owners,
                    generations,
                    hidden,
                    transforms,
                    handles,
                    levels,
                    camera,
                ]);
                // Another system taking over objects' detail changes which
                // owners may select a level.
                let suppressed = projection.get(LOD_SUPPRESSED_KEY);
                if let Some(suppressed) = suppressed {
                    input_signature ^= signature(&[suppressed]).rotate_left(21);
                    input_signature = input_signature.wrapping_mul(0x0100_0000_01b3);
                }
                // A moved frame origin moves the eye in the camera rows.
                let origin = ctx.world_origin;
                for bits in [origin.x.to_bits(), origin.y.to_bits(), origin.z.to_bits()] {
                    input_signature ^= bits;
                    input_signature = input_signature.wrapping_mul(0x0100_0000_01b3);
                }
                let should_run =
                    component_rows > 0 && (grew || self.last_signature != Some(input_signature));
                if should_run {
                    self.last_signature = Some(input_signature);
                    self.output_generation = self.output_generation.wrapping_add(1).max(1);
                    encoder.clear_buffer(&output, 0, None);
                    // The camera rows are relative to the frame's world
                    // origin; the transform rows are world positions, which
                    // the selection takes the origin off.
                    let (origin_hi, origin_lo) = helio_scene_join::origin_pair(ctx.world_origin);
                    let uniforms = SelectionUniforms {
                        component_rows,
                        _pad: [0; 3],
                        origin_hi,
                        origin_lo,
                    };
                    // The rows and the origin change rarely; a moving
                    // camera changes only the camera rows.
                    if self.written_uniforms != Some(uniforms) {
                        self.uploads.write(
                            encoder,
                            &self.uniforms,
                            0,
                            bytemuck::bytes_of(&uniforms),
                        );
                        self.written_uniforms = Some(uniforms);
                    }
                    let bind_group = self.select_group.buffers(
                        ctx.device,
                        &self.layout,
                        "Authored LOD Selection Bind Group",
                        &[
                            &self.uniforms,
                            &owners.buffer,
                            &generations.buffer,
                            &hidden.buffer,
                            &transforms.buffer,
                            &handles.buffer,
                            &levels.buffer,
                            &camera.buffer,
                            &output,
                            suppressed.map_or(&self.no_suppression, |handle| &handle.buffer),
                        ],
                    );
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Authored LOD Selection"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(component_rows.div_ceil(WORKGROUP), 1, 1);
                    drop(pass);
                    recorded = true;

                    // Skipped while every ring slot is in flight: demand
                    // follows the selection a few frames behind.
                    let bytes = u64::from(self.output_rows) * SELECTION_ROW_BYTES;
                    self.demand.copy(ctx.device, encoder, &output, bytes);
                }
            }
        }

        recorded |= self.refresh_asset_tables(ctx, encoder);
        let selection = BufferHandle {
            buffer: output,
            epoch: self.output_epoch,
            row_bytes: SELECTION_ROW_BYTES,
            content_generation: self.output_generation,
        };
        let asset_table = table_handle(
            self.asset_table.as_ref().expect("asset table allocated"),
            self.asset_table_epoch,
            ASSET_ROW_BYTES,
            self.asset_table_generation,
        );
        let section_table = table_handle(
            self.section_table
                .as_ref()
                .expect("section table allocated"),
            self.section_table_epoch,
            SECTION_ROW_BYTES,
            self.section_table_generation,
        );
        let mut buffers = vec![
            (LOD_SELECTIONS_KEY, selection.clone()),
            (LOD_ASSETS_KEY, asset_table.clone()),
            (LOD_SECTIONS_KEY, section_table.clone()),
        ];
        self.append_geometry_pool_outputs(&mut buffers);
        let resident = !self.active_assets.is_empty();
        let levels = [&selection, &asset_table, &section_table];
        if let Some(applied) = self.apply_levels(ctx, encoder, levels, resident) {
            recorded |= applied;
            self.levelled_outputs(projection, [&asset_table, &section_table], &mut buffers);
        }
        // Before the derivations' encoder is submitted.
        self.uploads.finish();
        SceneDerivationOutput {
            buffers,
            flushed: Vec::new(),
            recorded,
        }
    }

    fn after_submit(&mut self) {
        self.demand.after_submit();
        self.uploads.recall();
    }
}

impl AuthoredLodSelection {
    fn refresh_resident_assets(&mut self) {
        let Some(mirror) = self.mirror.as_ref() else {
            return;
        };
        self.active_assets.retain(|asset, active| {
            self.requested_assets.contains(asset)
                && crate::components::mesh_asset_content_version(*asset)
                    == Some(active._mesh.content_id)
        });
        for asset in self.requested_assets.iter().copied() {
            if self.active_assets.contains_key(&asset) {
                continue;
            }
            let Some(residency) = crate::components::mesh_asset_residency(asset) else {
                continue;
            };
            if !residency.is_resident() {
                continue;
            }
            let Ok(mesh) = residency.get() else {
                continue;
            };
            if !mesh.ready_to_upload() {
                continue;
            }
            match crate::components::acquire_mesh_asset_gpu_lease(mirror, asset, &mesh) {
                Ok(gpu) => {
                    let sections = Arc::new(LevelSections::new(
                        &mesh.sections,
                        &mesh.material_slots,
                        gpu.index_range().count,
                    ));
                    self.levels.insert(asset, sections.clone());
                    self.active_assets.insert(
                        asset,
                        ActiveLodAsset {
                            sections,
                            _mesh: mesh,
                            _gpu: gpu,
                        },
                    );
                }
                Err(error) => {
                    tracing::warn!(?asset, %error, "authored LOD GPU residency failed; drawing the base mesh")
                }
            }
        }
    }

    fn poll_asset_demand(&mut self) {
        // The newest selection the GPU finished; older ones are stale.
        let Some((rows, selection_signature)) = self.demand.read_latest(|bytes| {
            let rows = || {
                bytes
                    .chunks_exact(SELECTION_ROW_BYTES as usize)
                    .map(bytemuck::pod_read_unaligned::<LodSelectionRow>)
            };
            let assets = rows()
                .filter(|row| row.valid != 0)
                .map(|row| asset_id(row.mesh_asset))
                .filter(|asset| !asset.is_zero())
                .collect::<HashSet<_>>();
            let signature = rows().fold(0xcbf2_9ce4_8422_2325u64, |mut hash, row| {
                for word in [
                    row.valid,
                    row.level_index,
                    row.mesh_asset[0],
                    row.mesh_asset[1],
                    row.mesh_asset[2],
                    row.mesh_asset[3],
                ] {
                    hash ^= u64::from(word);
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
                hash
            });
            (assets, signature)
        }) else {
            return;
        };
        for asset in rows.difference(&self.requested_assets).copied() {
            // Prefetch starts on SceneDB's asset loader workers. The
            // SceneDB residency cache still owns the RAM budget; this
            // view retains only asset identities, never every payload.
            drop(crate::components::prefetch_mesh_asset(asset));
        }
        self.requested_assets = rows;
        if self.lod_selection_signature != Some(selection_signature) {
            self.lod_selection_signature = Some(selection_signature);
            self.lod_selection_generation = self.lod_selection_generation.wrapping_add(1).max(1);
        }
    }
}

fn layout_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn valid_row_size(handle: &BufferHandle, expected: u64) -> bool {
    handle.row_bytes == 0 || handle.row_bytes == expected
}

fn signature(handles: &[&BufferHandle]) -> u64 {
    handles
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |mut hash, handle| {
            for value in [
                handle.epoch,
                handle.content_generation,
                handle.buffer.size(),
            ] {
                hash ^= value;
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            hash
        })
}

pub(crate) fn asset_id(words: [u32; 4]) -> AssetId {
    AssetId(
        u128::from(words[0])
            | (u128::from(words[1]) << 32)
            | (u128::from(words[2]) << 64)
            | (u128::from(words[3]) << 96),
    )
}

fn asset_words(asset: AssetId) -> [u32; 4] {
    let bytes = asset.0.to_le_bytes();
    std::array::from_fn(|word| {
        let offset = word * 4;
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
    })
}

fn table_handle(
    buffer: &wgpu::Buffer,
    epoch: u64,
    row_bytes: u64,
    content_generation: u64,
) -> BufferHandle {
    BufferHandle {
        buffer: buffer.clone(),
        epoch,
        row_bytes,
        content_generation,
    }
}

#[allow(dead_code)]
const _: [(); SELECTION_ROW_BYTES as usize] = [(); std::mem::size_of::<LodSelectionRow>()];
const _: [(); ASSET_ROW_BYTES as usize] = [(); std::mem::size_of::<AssetGeometryRow>()];
const _: [(); SECTION_ROW_BYTES as usize] = [(); std::mem::size_of::<AssetSectionRow>()];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::LODLevelGpu;
    use bytemuck::{Pod, Zeroable};
    use helio_core::GpuCameraUniforms;
    use std::sync::Arc;

    fn gpu() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
        static DEVICE_CREATION: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("GPU LOD test requires a local adapter");
        // Selection binds nine buffers; the default limit is eight per stage.
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("GPU LOD test device");
        (Arc::new(device), Arc::new(queue))
    }

    fn upload<T: Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: BufferKey,
        rows: &[T],
    ) -> BufferHandle {
        let bytes = bytemuck::cast_slice(rows);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD test input"),
            size: bytes.len().max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            queue.write_buffer(&buffer, 0, bytes);
        }
        let row_bytes = if rows.is_empty() {
            0
        } else {
            (bytes.len() / rows.len()) as u64
        };
        let _ = key;
        BufferHandle {
            buffer,
            epoch: 1,
            row_bytes,
            content_generation: 1,
        }
    }

    fn selection(
        derivation: &mut AuthoredLodSelection,
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        projection: &mut helio_core::SceneBufferProjection,
        world_origin: glam::DVec3,
    ) -> LodSelectionRow {
        let mut encoder = device.create_command_encoder(&Default::default());
        let output = derivation.derive(
            &SceneDerivationContext {
                device,
                queue,
                inputs: projection,
                world_origin,
            },
            &mut encoder,
        );
        let selected = output
            .buffers
            .into_iter()
            .find(|(key, _)| *key == LOD_SELECTIONS_KEY)
            .expect("selection output")
            .1;
        queue.submit([encoder.finish()]);
        derivation.after_submit();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Authored LOD selection readback"),
            size: SELECTION_ROW_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&selected.buffer, 0, &staging, 0, SELECTION_ROW_BYTES);
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map selection"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll selection");
        let bytes = slice.get_mapped_range().expect("mapped selection range");
        let row = bytemuck::pod_read_unaligned::<LodSelectionRow>(&bytes);
        drop(bytes);
        staging.unmap();
        row
    }

    #[test]
    fn gpu_selection_changes_with_the_current_view_camera() {
        let (device, queue) = gpu();
        let mut lod = AuthoredLodSelection::new(
            &device,
            AuthoredLodKeys::standard(),
            None,
            Uploads::new(&device),
        );
        let mut camera = GpuCameraUniforms::zeroed();
        camera.position_near = [0.0, 0.0, 0.0, 0.1];
        let keys = lod.keys;
        let mut projection = helio_core::SceneBufferProjection::from_handles([
            (
                keys.meshes.owners,
                upload(&device, &queue, keys.meshes.owners, &[[0u32, 7, 1]]),
            ),
            (
                keys.meshes.generations,
                upload(&device, &queue, keys.meshes.generations, &[7u32]),
            ),
            (
                keys.meshes.hidden,
                upload(&device, &queue, keys.meshes.hidden, &[0u32]),
            ),
            (
                keys.meshes.transforms,
                upload(
                    &device,
                    &queue,
                    keys.meshes.transforms,
                    &[[
                        0.0f32, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
                    ]],
                ),
            ),
            (
                keys.level_handles,
                upload(&device, &queue, keys.level_handles, &[[0u32, 2]]),
            ),
            (
                keys.levels,
                upload(
                    &device,
                    &queue,
                    keys.levels,
                    &[
                        LODLevelGpu {
                            distance_threshold: 0.0,
                            lod_bias: 0.0,
                            mesh_asset: [1, 0, 0, 0],
                        },
                        LODLevelGpu {
                            distance_threshold: 50.0,
                            lod_bias: 0.0,
                            mesh_asset: [2, 0, 0, 0],
                        },
                    ],
                ),
            ),
            (keys.camera, upload(&device, &queue, keys.camera, &[camera])),
        ]);

        let far = selection(
            &mut lod,
            &device,
            &queue,
            &mut projection,
            glam::DVec3::ZERO,
        );
        assert_eq!(far.level_index, 1);
        assert_eq!(far.mesh_asset, [2, 0, 0, 0]);
        assert_eq!(far.camera_distance, 100.0);

        camera.position_near = [0.0, 0.0, 100.0, 0.1];
        let camera_handle = upload(&device, &queue, keys.camera, &[camera]);
        projection.insert(
            keys.camera,
            BufferHandle {
                content_generation: 2,
                ..camera_handle
            },
        );
        let near = selection(
            &mut lod,
            &device,
            &queue,
            &mut projection,
            glam::DVec3::ZERO,
        );
        assert_eq!(near.level_index, 0);
        assert_eq!(near.mesh_asset, [1, 0, 0, 0]);
        assert_eq!(near.camera_distance, 0.0);

        // Another system (virtual geometry) takes over object 0's detail: no
        // authored level is selected for it until the flag clears.
        projection.insert(
            LOD_SUPPRESSED_KEY,
            upload(&device, &queue, LOD_SUPPRESSED_KEY, &[1u32, 0]),
        );
        let suppressed = selection(
            &mut lod,
            &device,
            &queue,
            &mut projection,
            glam::DVec3::ZERO,
        );
        assert_eq!(suppressed.valid, 0);
        projection.insert(
            LOD_SUPPRESSED_KEY,
            BufferHandle {
                content_generation: 2,
                ..upload(&device, &queue, LOD_SUPPRESSED_KEY, &[0u32; 2])
            },
        );
        let released = selection(
            &mut lod,
            &device,
            &queue,
            &mut projection,
            glam::DVec3::ZERO,
        );
        assert_eq!((released.valid, released.level_index), (1, 0));

        // The camera rows hold the eye relative to the frame's world origin:
        // the eye at the world origin again, with the frame's origin 60 m
        // away, measures 100 m to the object.
        let origin = glam::DVec3::new(0.0, 0.0, 60.0);
        camera.position_near = [0.0, 0.0, -60.0, 0.1];
        projection.insert(
            keys.camera,
            BufferHandle {
                content_generation: 3,
                ..upload(&device, &queue, keys.camera, &[camera])
            },
        );
        let rows = selection(&mut lod, &device, &queue, &mut projection, origin);
        assert_eq!((rows.level_index, rows.camera_distance), (1, 100.0));
        // On a planet: the object and the frame's origin both 6 371 km out,
        // the object 0.3 m off an f32 step (0.5 m) there. Measured pair-wise
        // in the frame, the distance keeps the 0.3 m; from f32 world
        // positions it would be 100.5 m.
        let surface = glam::DVec3::new(0.0, 6_371_000.0, 0.0);
        let object = surface + glam::DVec3::new(0.0, 100.3, 0.0);
        let hi = object.as_vec3();
        let lo = (object - hi.as_dvec3()).as_vec3();
        projection.insert(
            keys.meshes.transforms,
            BufferHandle {
                content_generation: 4,
                ..upload(
                    &device,
                    &queue,
                    keys.meshes.transforms,
                    &[[
                        hi.x, hi.y, hi.z, lo.x, lo.y, lo.z, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
                    ]],
                )
            },
        );
        camera.position_near = [0.0, 0.0, 0.0, 0.1];
        projection.insert(
            keys.camera,
            BufferHandle {
                content_generation: 4,
                ..upload(&device, &queue, keys.camera, &[camera])
            },
        );
        let rows = selection(&mut lod, &device, &queue, &mut projection, surface);
        assert!(
            (rows.camera_distance - 100.3).abs() < 1e-3,
            "{}",
            rows.camera_distance
        );
    }

    fn level(slots: &[(&str, u32)]) -> LevelSections {
        let mut first_index = 0;
        let sections: Vec<MeshSection> = slots
            .iter()
            .enumerate()
            .map(|(slot, &(_, index_count))| {
                let section = MeshSection {
                    first_index,
                    index_count,
                    material_slot: slot as u32,
                };
                first_index += index_count;
                section
            })
            .collect();
        let slots: Vec<MeshMaterialSlot> = slots
            .iter()
            .map(|&(name, _)| MeshMaterialSlot {
                name: name.into(),
                ..Default::default()
            })
            .collect();
        LevelSections::new(&sections, &slots, first_index)
    }

    #[test]
    fn a_level_draws_by_material_else_by_position_else_not() {
        let key = crate::components::material_key;
        let base = [key("bark"), key("leaves"), key("moss")];
        // Fewer sections, all of them the base's.
        assert_eq!(
            level(&[("leaves", 3), ("bark", 3)]).draw(&base),
            LodDraw::Material
        );
        // Renamed materials, as many sections: as before.
        assert_eq!(
            level(&[("a", 3), ("b", 3), ("c", 3)]).draw(&base),
            LodDraw::Position
        );
        // A material the base has not, and another number of sections.
        assert_eq!(level(&[("atlas", 3)]).draw(&base), LodDraw::Base);
        // An unnamed section is never matched by material.
        assert_eq!(level(&[("", 3)]).draw(&[0, 0]), LodDraw::Base);
    }

    /// A level with fewer materials than the base mesh, in another order:
    /// each draws in the base section of its material, the rest draw nothing.
    /// It is written in the join's rows, and the base mesh put back after it.
    #[test]
    fn gpu_apply_matches_a_levels_sections_to_the_mesh_by_material() {
        let (device, queue) = gpu();
        let mut lod = AuthoredLodSelection::new(
            &device,
            AuthoredLodKeys::standard(),
            None,
            Uploads::new(&device),
        );
        let key = crate::components::material_key;
        let names = ["bark", "leaves", "moss"];
        let base: Vec<crate::components::MeshSectionDraw> = names
            .iter()
            .enumerate()
            .map(|(slot, name)| crate::components::MeshSectionDraw {
                first_index: slot as u32 * 30,
                index_count: 30,
                material_slot: slot as u32,
                material_key: key(name),
                bounds: [0.0; 4],
            })
            .collect();
        let rows: Vec<helio_mesh_api::StaticObjectRow> = (0..3)
            .map(|section| helio_mesh_api::StaticObjectRow {
                mesh_generation: 1,
                index_count: 30,
                first_index: section * 30,
                section_index: section,
                transform: glam::Mat4::IDENTITY.to_cols_array_2d(),
                bounds: [0.0, 0.0, 0.0, 1.0],
                ..bytemuck::Zeroable::zeroed()
            })
            .collect();
        let far = level(&[("moss", 6), ("bark", 9)]);
        let mut table = far.sections.clone();
        table.extend_from_slice(&far.groups);
        let asset = AssetGeometryRow {
            mesh_asset: [2, 0, 0, 0],
            index_offset: 1000,
            section_count: 2,
            group_offset: 2,
            group_count: 2,
            bounds_local: [0.0, 0.0, 0.0, 4.0],
            ..Default::default()
        };
        let selection = LodSelectionRow {
            valid: 1,
            mesh_asset: [2, 0, 0, 0],
            ..Default::default()
        };
        let keys = lod.keys.meshes;
        let mut projection = helio_core::SceneBufferProjection::from_handles([
            (OBJECTS_KEY, upload(&device, &queue, OBJECTS_KEY, &rows)),
            (
                keys.owners,
                upload(&device, &queue, keys.owners, &[[0u32, 1, 1]]),
            ),
            (
                keys.section_handles,
                upload(&device, &queue, keys.section_handles, &[[0u32, 3]]),
            ),
            (
                keys.mesh_sections,
                upload(&device, &queue, keys.mesh_sections, &base),
            ),
            (
                keys.vertex_handles,
                upload(&device, &queue, keys.vertex_handles, &[[0u32, 90]]),
            ),
            (
                keys.index_handles,
                upload(&device, &queue, keys.index_handles, &[[0u32, 90]]),
            ),
            (
                keys.mesh_bounds,
                upload(
                    &device,
                    &queue,
                    keys.mesh_bounds,
                    &[[0.0f32, 0.0, 0.0, 1.0]],
                ),
            ),
        ]);
        // The asset table as it is with no level resident, and with this one.
        let tables = [
            upload(
                &device,
                &queue,
                LOD_ASSETS_KEY,
                &[AssetGeometryRow::default()],
            ),
            BufferHandle {
                content_generation: 2,
                ..upload(&device, &queue, LOD_ASSETS_KEY, &[asset])
            },
        ];
        let sections = upload(&device, &queue, LOD_SECTIONS_KEY, &table);
        // One frame with `selected`: the join's rows afterwards, and whether anything ran.
        let mut frame = |projection: &helio_core::SceneBufferProjection,
                         selected: &BufferHandle,
                         resident: bool| {
            let mut encoder = device.create_command_encoder(&Default::default());
            let ran = lod
                .apply_levels(
                    &SceneDerivationContext {
                        device: &device,
                        queue: &queue,
                        inputs: projection,
                        world_origin: glam::DVec3::ZERO,
                    },
                    &mut encoder,
                    [selected, &tables[usize::from(resident)], &sections],
                    resident,
                )
                .expect("rows it can read");
            lod.uploads.finish();
            let size = 3 * OBJECT_ROW_BYTES;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Authored LOD apply readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let objects = &projection.get(OBJECTS_KEY).unwrap().buffer;
            encoder.copy_buffer_to_buffer(objects, 0, &staging, 0, size);
            queue.submit([encoder.finish()]);
            lod.uploads.recall();
            let slice = staging.slice(..);
            slice.map_async(wgpu::MapMode::Read, |result| result.expect("map rows"));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll rows");
            let bytes = slice.get_mapped_range().expect("mapped rows");
            let drawn: Vec<(u32, u32, f32)> = bytes
                .chunks_exact(OBJECT_ROW_BYTES as usize)
                .map(bytemuck::pod_read_unaligned::<helio_mesh_api::StaticObjectRow>)
                .map(|row| (row.first_index, row.index_count, row.bounds[3]))
                .collect();
            (drawn, ran, lod.rows.generation)
        };
        let base_mesh = [(0, 30, 1.0), (30, 30, 1.0), (60, 30, 1.0)];
        let selected = |generation: u64, row: LodSelectionRow| BufferHandle {
            content_generation: generation,
            ..upload(&device, &queue, LOD_SELECTIONS_KEY, &[row])
        };
        let level = selected(2, selection);
        let none = selected(3, LodSelectionRow::default());

        // No level is resident: whatever is selected, the rows are the join's.
        let (drawn, ran, first) = frame(&projection, &level, false);
        assert_eq!((drawn, ran), (base_mesh.to_vec(), false));
        assert_eq!(frame(&projection, &none, false).1, false);
        assert_eq!(frame(&projection, &none, false).2, first);

        // bark: the level's second section; leaves: nothing; moss: its first.
        let (drawn, ran, _) = frame(&projection, &level, true);
        assert!(ran);
        assert_eq!(drawn[0], (1006, 9, 4.0));
        assert_eq!(drawn[1].1, 0);
        assert_eq!(drawn[2], (1000, 6, 4.0));

        // The join moved the rows since, which writes the base mesh's bounds.
        let moved: Vec<_> = rows
            .iter()
            .map(|row| helio_mesh_api::StaticObjectRow {
                first_index: 1000,
                index_count: 6,
                ..*row
            })
            .collect();
        projection.insert(
            OBJECTS_KEY,
            BufferHandle {
                content_generation: 2,
                ..upload(&device, &queue, OBJECTS_KEY, &moved)
            },
        );
        assert_eq!(frame(&projection, &level, true).0, drawn);

        // Nothing changed.
        assert_eq!(frame(&projection, &level, true).1, false);
        // No level is selected, then one, then none is resident: the base mesh again.
        assert_eq!(frame(&projection, &none, true).0, base_mesh);
        assert_eq!(frame(&projection, &level, true).0, drawn);
        assert_eq!(frame(&projection, &level, false).0, base_mesh);
        assert_eq!(frame(&projection, &none, false).1, false);
    }

    /// A camera moving every frame reruns the selection, and it reads demand
    /// back, with the GPU objects of the first frame: the same bind group,
    /// the ring's buffers, no new staging.
    #[test]
    fn a_moving_camera_reruns_the_selection_without_new_gpu_objects() {
        let (device, queue) = gpu();
        let keys = AuthoredLodKeys::standard();
        let mut lod = AuthoredLodSelection::new(&device, keys, None, Uploads::new(&device));
        let mut camera = GpuCameraUniforms::zeroed();
        let camera_handle = upload(&device, &queue, keys.camera, &[camera]);
        let level = |distance_threshold: f32, asset: u32| LODLevelGpu {
            distance_threshold,
            lod_bias: 0.0,
            mesh_asset: [asset, 0, 0, 0],
        };
        let mut projection = helio_core::SceneBufferProjection::from_handles([
            (
                keys.meshes.owners,
                upload(&device, &queue, keys.meshes.owners, &[[0u32, 7, 1]]),
            ),
            (
                keys.meshes.generations,
                upload(&device, &queue, keys.meshes.generations, &[7u32]),
            ),
            (
                keys.meshes.hidden,
                upload(&device, &queue, keys.meshes.hidden, &[0u32]),
            ),
            (
                keys.meshes.transforms,
                upload(
                    &device,
                    &queue,
                    keys.meshes.transforms,
                    &[[
                        0.0f32, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
                    ]],
                ),
            ),
            (
                keys.level_handles,
                upload(&device, &queue, keys.level_handles, &[[0u32, 2]]),
            ),
            (
                keys.levels,
                upload(
                    &device,
                    &queue,
                    keys.levels,
                    &[level(0.0, 1), level(50.0, 2)],
                ),
            ),
            (keys.camera, camera_handle.clone()),
        ]);
        for frame in 1..=40u64 {
            // The camera's rows move in place, as the renderer's do.
            camera.position_near = [0.0, 0.0, frame as f32 * 5.0, 0.1];
            queue.write_buffer(&camera_handle.buffer, 0, bytemuck::bytes_of(&camera));
            projection.insert(
                keys.camera,
                BufferHandle {
                    content_generation: frame + 1,
                    ..camera_handle.clone()
                },
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            let output = lod.derive(
                &SceneDerivationContext {
                    device: &device,
                    queue: &queue,
                    inputs: &projection,
                    world_origin: glam::DVec3::ZERO,
                },
                &mut encoder,
            );
            assert!(output.recorded, "frame {frame} reran the selection");
            queue.submit([encoder.finish()]);
            lod.after_submit();
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut encoder = device.create_command_encoder(&Default::default());
        lod.derive(
            &SceneDerivationContext {
                device: &device,
                queue: &queue,
                inputs: &projection,
                world_origin: glam::DVec3::ZERO,
            },
            &mut encoder,
        );
        // The demand read back is the last view's: the eye 100 m past the
        // object, its far level.
        assert!(lod.requested_assets.contains(&asset_id([2, 0, 0, 0])));
        assert_eq!(lod.select_group.created(), 1, "one selection bind group");
        assert!(
            lod.demand.created() <= DEMAND_RING as u64,
            "{} demand buffers",
            lod.demand.created()
        );
    }
}
