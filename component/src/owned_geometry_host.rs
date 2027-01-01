//! Real geometry for owners that draw meshes without an object each (stored foliage).
//!
//! ```text
//! owner entity        OwnedGeometryWants([want, ..])      (a component, the owner's own)
//! host, each frame    OwnedGeometryHost::sync              one holder entity a distinct mesh and
//!                                                          materials: a StaticMeshComponent no
//!                                                          object places, so the world binds the
//!                                                          mesh into the shared pools and its
//!                                                          materials into the materials' table
//! host, each frame    resolve                              the holder's sections -> StaticObjectRow
//!                                                          templates (pool ranges, material row,
//!                                                          shading key), written into each want
//! OwnedGeometryPublisher  OWNED_GEOMETRY, OWNED_GEOMETRY_SECTIONS   written when a row changed
//! ```
//!
//! A holder is the one thing an owner's mesh needs of the world: pool residency and material
//! rows exist only for components in it, and every other consumer already reads them from
//! there (the ray scene, the impostor bake). It is one entity a distinct mesh, never one a plant,
//! and no object places it, so the scene join writes no rows for it and nothing draws it.
//!
//! A row is published only when every section of its mesh has its geometry in the pools and its
//! material resolved; until then the owner draws its plants as impostors, as it does for a type
//! whose atlas is not resident. `asset_slot` stays [`OWNED_GEOMETRY_NOT_READY`]: virtual
//! geometry for owners is a separate publication (`virtual_geometry_host`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use engine_backend::scene::SharedScene;
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_mesh_api::{
    OWNED_COMPOSED, OWNED_COMPOSED_PARTS, OWNED_GEOMETRY, OWNED_GEOMETRY_NOT_READY,
    OWNED_GEOMETRY_ROW_BYTES, OWNED_GEOMETRY_SECTIONS, OWNED_PLACEMENTS, OwnedComposedRow,
    OwnedGeometryInfo, OwnedGeometryLink, OwnedGeometryRow, OwnedGeometryWant, OwnedGeometryWants,
    OwnedMesh, OwnedPlacement, OwnedSection, ShadingBucket, StaticObjectRow,
};
use helio_vg_format::composed::{ComposedHeader, ComposedPart};
use helio_vg_stream::VgRuntime;
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::{Entity, World};

use crate::clade_settings::CladeSettings;
use crate::clade_view::CladeView;
use crate::components::{MeshAssetPath, StaticMeshComponent, StaticMeshDraw, key_words};
use crate::mesh_materials::MeshMaterials;
use crate::owned_composed_host::ComposedHolder;
use crate::set_shadow_proxy::{ShadowProxy, shadow_proxy};
use crate::virtual_geometry_instances::Output;

const SECTION_ROW_BYTES: u64 = std::mem::size_of::<StaticObjectRow>() as u64;

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// One resolved section: its template and what the owner's CPU needs of it (its row is set when
/// the table is laid out).
#[derive(Clone, Debug, PartialEq)]
struct Resolved {
    template: StaticObjectRow,
    material_class: u32,
    graph_hash: u64,
    bucket: ShadingBucket,
}

/// Which holders to release after this sync, and which are idle. `idle` is when each unwanted holder
/// was first seen unwanted (the owner keeps it between calls). A holder is kept `grace` past that: a
/// layer switched off and on again (by its toggle or a rebind) then still has its mesh, materials and
/// Clade resident and draws at once, instead of nothing until they are loaded again (measured: 3 to
/// 3.5 s with no tree). The host's grace is the one impostor atlases are kept by
/// (`helio_pass_impostor::RETAIN_IDLE`), so the two representations of a plant go together.
fn expire<'a>(
    idle: &mut HashMap<u128, Instant>,
    held: impl Iterator<Item = &'a u128>,
    wanted: impl Fn(u128) -> bool,
    now: Instant,
    grace: Duration,
) -> Vec<u128> {
    let mut gone = Vec::new();
    for &key in held {
        if wanted(key) {
            idle.remove(&key);
        } else if now.duration_since(*idle.entry(key).or_insert(now)) >= grace {
            gone.push(key);
        }
    }
    for key in &gone {
        idle.remove(key);
    }
    gone
}

/// Whether a holder with these wants is given a plant (a Clade): Clade is on and some owner draws the mesh
/// as a composed plant.
fn wants_plant(clade_on: bool, wants: &[OwnedGeometryWant]) -> bool {
    clade_on && wants.iter().any(OwnedGeometryWant::wants_composed)
}

/// A mesh as its owners are told of it: where it is in the pools, and its sections.
#[derive(Clone, Debug, PartialEq)]
struct ResolvedMesh {
    mesh: OwnedMesh,
    sections: Vec<Resolved>,
    /// The box that stands for the mesh in a far or crowded shadow
    /// ([`crate::set_shadow_proxy`]); none where a section cuts out or is not drawn.
    proxy: Option<ShadowProxy>,
}

/// What is found once of a holder's mesh, from its vertices.
struct Extents {
    /// The sections' bounding spheres.
    spheres: Vec<[f32; 4]>,
    min: [f32; 3],
    max: [f32; 3],
    /// Its box, once asked for (the inner `None`: none stands for it).
    proxy: Option<Option<ShadowProxy>>,
}

/// On an entity a host made in the scene (its holders, its wants): dead once that host is (its
/// renderer was dropped).
pub(crate) struct HeldBy(pub(crate) Weak<()>);

/// The entities of hosts that are gone: nothing else would ever let go of their meshes.
fn abandoned_holders(world: &World) -> Vec<Entity> {
    world
        .query::<&HeldBy>()
        .filter(|(_, held)| held.0.strong_count() == 0)
        .map(|(entity, _)| entity)
        .collect()
}

fn despawn_abandoned(scene: &SharedScene) {
    let abandoned = abandoned_holders(&scene.read().world);
    if abandoned.is_empty() {
        return;
    }
    let mut scene = scene.write();
    for holder in abandoned {
        scene.world.despawn(holder);
    }
}

/// The mesh a holder entity stands for.
struct Holder {
    entity: Entity,
    mesh_asset: String,
    materials: String,
    wants: Vec<OwnedGeometryWant>,
    /// Every section resolved, or `None` while the mesh or its materials are not resident.
    resolved: Option<ResolvedMesh>,
    /// Found once the mesh is resident.
    extents: Option<Extents>,
    /// The mesh's Clade (authored beside it, else derived from it), drawn as composed instances once resident
    /// (`crate::owned_composed_host`). `None` only without a project. While it is not resident the row's slot is
    /// [`OWNED_GEOMETRY_NOT_READY`]: an owner whose layer draws Clades then draws the plant far, never as its mesh.
    composed: Option<ComposedHolder>,
}

impl Holder {
    /// Whether the holder's entity is still the one it made. A scene that was replaced or cleared
    /// (a level load) takes it away, and a holder kept idle must not stand for what took its place.
    fn stands(&self, world: &World) -> bool {
        world
            .get::<StaticMeshComponent>(self.entity)
            .is_some_and(|mesh| {
                mesh.mesh_asset.as_str() == MeshAssetPath::new(&self.mesh_asset).as_str()
            })
    }
}

/// What the publisher writes: the rows sorted by key and the sections they point at.
#[derive(Default)]
struct Table {
    rows: Vec<OwnedGeometryRow>,
    sections: Vec<StaticObjectRow>,
    /// One a row of `rows` ([`OWNED_COMPOSED`]), the placements and the part rows they index.
    composed: Vec<OwnedComposedRow>,
    placements: Vec<OwnedPlacement>,
    parts: Vec<ComposedPart>,
    /// What the part table's header carries (`clade` settings, as the renderer's [`CladeView`] scales them).
    clade: CladeSettings,
    /// `ComposedHeader::highlight`.
    highlight: u32,
    revision: u64,
}

/// The holders of one renderer's scene. See the module doc.
#[derive(Default)]
pub struct OwnedGeometryHost {
    holders: HashMap<u128, Holder>,
    /// When each unwanted holder was first seen unwanted ([`expire`]).
    idle: HashMap<u128, Instant>,
    table: Arc<Mutex<Table>>,
    /// Lives as long as this host ([`HeldBy`]).
    alive: Arc<()>,
    link: OwnedGeometryLink,
    clade: CladeSettings,
    /// The scene's [`CladeView`] the table was last laid out for.
    viewed: CladeView,
    /// Where each prototype's part rows start, of the first plant laid out.
    parts_bases: Vec<u32>,
    /// What the last complete sync read ([`Seen`]) and whether it left nothing to do: while a
    /// settled reading stands the sync is skipped (`rendering.skip_unchanged_work`).
    seen: Option<(Seen, bool)>,
}

/// What a sync reads from the scene: the world's writes, and the material rows and keys the
/// mirror flushed (the section templates are made from them).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Seen {
    revision: u64,
    materials: (u64, u64),
}

impl Seen {
    fn of(world: &World, mirror: &GpuMirrorHandle) -> Self {
        let sequence = |name: &'static str| {
            mirror
                .store()
                .flushed_rows(helio_core::BufferKey::of(name))
                .map_or(0, |rows| rows.sequence)
        };
        Self {
            revision: world.revision(),
            materials: (
                sequence(helio_mats::MATERIALS.name()),
                sequence(helio_mats::instance::MATERIAL_KEYS),
            ),
        }
    }
}

/// The section rows of one mesh as templates (identity placement) from what the world holds:
/// `None` until the mesh's geometry is in the pools and each section's material has a row and a
/// key. A section of a blended or forward-only material is kept (the rows of a mesh are
/// positional) but draws nothing: the classic G-buffer drawer draws opaque materials only.
fn resolve(
    world: &World,
    mirror: &GpuMirrorHandle,
    entity: Entity,
    extents: &mut Option<Extents>,
) -> Option<ResolvedMesh> {
    let mesh = world.get::<StaticMeshComponent>(entity)?;
    if mesh.geometry_key == crate::components::MeshGeometryKey::NONE
        || mesh.vertices.is_empty()
        || mesh.indices.is_empty()
    {
        return None;
    }
    let store = mirror.store();
    let vertices = StaticMeshComponent::vertices_gpu_handle(store, entity.index())?;
    let indices = StaticMeshComponent::indices_gpu_handle(store, entity.index())?;
    if vertices.count as usize != mesh.vertices.len()
        || indices.count as usize != mesh.indices.len()
    {
        return None;
    }
    let instances = world.get::<MeshMaterials>(entity)?;
    let sections = StaticMeshDraw::of(mesh).sections;
    if sections.is_empty() {
        return None;
    }
    // Each section's own bounding sphere (the mesh's vertices it indexes), found once: the near drawer
    // culls a plant's sections one by one against the view (the reference's per-part test).
    let extents = extents.get_or_insert_with(|| {
        let spheres = sections
            .iter()
            .map(|section| {
                crate::mesh_tiling::section_sphere(
                    &mesh.vertices,
                    &mesh.indices,
                    section.first_index,
                    section.index_count,
                )
                .unwrap_or(mesh.bounds_local)
            })
            .collect();
        let empty = (glam::Vec3::INFINITY, glam::Vec3::NEG_INFINITY);
        let (min, max) = mesh
            .vertices
            .iter()
            .map(|vertex| glam::Vec3::from(vertex.position))
            .fold(empty, |(min, max), at| (min.min(at), max.max(at)));
        Extents {
            spheres,
            min: min.to_array(),
            max: max.to_array(),
            proxy: None,
        }
    });
    let mut out = Vec::with_capacity(sections.len());
    for (index, section) in sections.iter().enumerate() {
        let material = *instances.0.get(section.material_slot as usize)?;
        let row = helio_mats::instance::resolved_row(mirror, material)?;
        let key = helio_mats::instance::resolved_key(mirror, material)?;
        let bucket = if row.flags & helio_mats::FLAG_TRANSPARENT_ONLY != 0 {
            ShadingBucket::Transparent
        } else if row.flags & helio_mats::FLAG_FORWARD_SHADING != 0 {
            ShadingBucket::Forward
        } else {
            ShadingBucket::Opaque
        };
        let in_range = section.index_count != 0
            && u64::from(section.first_index) + u64::from(section.index_count)
                <= u64::from(indices.count);
        let raster = row.flags & (helio_mats::FLAG_DOUBLE_SIDED | helio_mats::FLAG_ALPHA_TEST);
        let material_class = key.material_class | (raster << 16);
        out.push(Resolved {
            template: StaticObjectRow {
                mesh_slot: entity.index(),
                mesh_generation: 1,
                material_slot: helio_mats::instance::row_of(material),
                material_generation: 1,
                transform: IDENTITY,
                prev_transform: IDENTITY,
                normal_mat: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                bounds: extents
                    .spheres
                    .get(index)
                    .copied()
                    .unwrap_or(mesh.bounds_local),
                index_count: if in_range && bucket == ShadingBucket::Opaque {
                    section.index_count
                } else {
                    0
                },
                first_index: indices.offset + section.first_index,
                vertex_offset: vertices.offset as i32,
                material_class: key.material_class,
                graph_hash_lo: key.graph_hash as u32,
                graph_hash_hi: (key.graph_hash >> 32) as u32,
                flags: 0,
                section_index: index as u32,
            },
            material_class,
            graph_hash: key.graph_hash,
            bucket,
        });
    }
    // A box has no uvs to cut leaves out by, and draws every part of the mesh or none.
    let solid = out.iter().all(|section| {
        section.bucket == ShadingBucket::Opaque
            && section.template.index_count != 0
            && (section.material_class >> 16) & helio_mats::FLAG_ALPHA_TEST == 0
    });
    let proxy = if solid {
        *extents.proxy.get_or_insert_with(|| {
            let drawn: Vec<u32> = sections
                .iter()
                .flat_map(|section| {
                    let first = section.first_index as usize;
                    &mesh.indices[first..first + section.index_count as usize]
                })
                .copied()
                .collect();
            shadow_proxy(&mesh.vertices, &drawn)
        })
    } else {
        None
    };
    Some(ResolvedMesh {
        proxy,
        mesh: OwnedMesh {
            first_index: indices.offset,
            index_count: indices.count,
            base_vertex: vertices.offset as i32,
            min: extents.min,
            max: extents.max,
        },
        sections: out,
    })
}

impl OwnedGeometryHost {
    pub fn new() -> Self {
        Self::default()
    }

    /// The table the drawers read the sections from; a renderer's config carries it.
    pub fn link(&self) -> OwnedGeometryLink {
        self.link.clone()
    }

    /// Puts the settings and the view into the table's header.
    fn write_header(&self) {
        let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        table.clade = CladeSettings {
            tuning: self.viewed.tuning(self.clade.tuning),
            ..self.clade
        };
        table.highlight = self
            .viewed
            .highlight
            .and_then(|p| self.parts_bases.get(p as usize))
            .map_or(0, |base| base + 1);
    }

    /// The publisher of the rows. Install it before the derivations that read them.
    pub fn derivation(&self, device: &wgpu::Device) -> Box<OwnedGeometryPublisher> {
        Box::new(OwnedGeometryPublisher {
            table: Arc::clone(&self.table),
            rows: Output::new(device, "Owned Geometry", OWNED_GEOMETRY_ROW_BYTES),
            sections: Output::new(device, "Owned Geometry Sections", SECTION_ROW_BYTES),
            composed: Output::new(
                device,
                "Owned Composed",
                std::mem::size_of::<OwnedComposedRow>() as u64,
            ),
            placements: Output::new(
                device,
                "Owned Placements",
                std::mem::size_of::<OwnedPlacement>() as u64,
            ),
            // Two rows (the header and a zero part): the shaders' smallest binding of the table.
            parts: {
                let mut parts = Output::new(
                    device,
                    "Owned Composed Parts",
                    std::mem::size_of::<ComposedPart>() as u64,
                );
                parts.ensure(device, 2);
                parts
            },
            frame: 0,
            revision: None,
        })
    }

    /// The meshes owners want now, by key: the wants of each.
    pub(crate) fn wanted(world: &World) -> HashMap<u128, (String, String, Vec<OwnedGeometryWant>)> {
        let mut wanted: HashMap<u128, (String, String, Vec<OwnedGeometryWant>)> = HashMap::new();
        for (_, owner) in world.query::<&OwnedGeometryWants>() {
            for want in &owner.0 {
                let slot = wanted.entry(want.key()).or_insert_with(|| {
                    (
                        want.mesh_asset().trim().to_owned(),
                        want.materials().trim().to_owned(),
                        Vec::new(),
                    )
                });
                if !slot.2.iter().any(|held| held.is(want)) {
                    slot.2.push(want.clone());
                }
            }
        }
        wanted
    }

    /// Whether this renderer's table has the composed plant of the mesh with `key` resident. A
    /// want's `plant_ready` says it for whichever of the scene's renderers laid its table out
    /// last.
    pub(crate) fn plant_drawn(&self, key: u128) -> bool {
        let key = key_words(key);
        let table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        table
            .rows
            .iter()
            .any(|row| row.key == key && row.asset_slot != OWNED_GEOMETRY_NOT_READY)
    }

    /// The clusters the plant of the mesh with `key` puts in the cull with all its placements in
    /// view, at their coarsest; 0: not known.
    pub(crate) fn plant_clusters(&self, key: u128) -> u32 {
        let key = key_words(key);
        let table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        let row = table.rows.iter().position(|row| row.key == key);
        row.and_then(|row| table.composed.get(row))
            .map_or(0, |plant| plant.placement_clusters)
    }

    /// Whether an owner wants a mesh as a composed plant (a layer that draws Clades).
    pub fn wants_plants(&self) -> bool {
        self.holders
            .iter()
            .any(|(key, holder)| !self.idle.contains_key(key) && wants_plant(true, &holder.wants))
    }

    /// Whether the holders differ from what owners want.
    fn differs(&self, wanted: &HashMap<u128, (String, String, Vec<OwnedGeometryWant>)>) -> bool {
        // A holder no owner wants stays (it expires in `sync`), so only the wanted keys are compared.
        wanted.iter().any(|(key, (_, _, wants))| {
            self.holders.get(key).is_none_or(|holder| {
                holder.wants.len() != wants.len()
                    || !wants.iter().all(|w| holder.wants.iter().any(|h| h.is(w)))
            })
        })
    }

    /// Whether a plant is still being derived, prepared or loaded: only the
    /// next frame's [`Self::sync`] takes it in.
    pub(crate) fn pending(&self) -> bool {
        self.holders.values().any(|holder| {
            holder
                .composed
                .as_ref()
                .is_some_and(ComposedHolder::is_loading)
        })
    }

    /// Brings the holders and the table up to date. Cheap when nothing changed: one query of
    /// the owners' components, then a few rows' reads for the meshes held.
    pub fn sync(
        &mut self,
        scene: &SharedScene,
        mirror: &GpuMirrorHandle,
        runtime: &VgRuntime,
        clade: CladeSettings,
    ) {
        despawn_abandoned(scene);
        let view = CladeView::of(&scene.read().world);
        if clade != self.clade || view != self.viewed {
            let rows_change = clade != self.clade || view.only != self.viewed.only;
            self.clade = clade;
            self.viewed = view;
            if rows_change {
                self.lay_out();
                self.seen = None;
            }
            self.write_header();
        }
        let now = Seen::of(&scene.read().world, mirror);
        if engine_backend::subsystems::render::helio_renderer::project_settings::skip_unchanged_work(
        ) && now.revision != 0
            && self.seen == Some((now, true))
        {
            return;
        }
        let wanted = Self::wanted(&scene.read().world);
        let lost = self.drop_lost(&scene.read().world, runtime);
        let gone = expire(
            &mut self.idle,
            self.holders.keys(),
            |key| wanted.contains_key(&key),
            Instant::now(),
            helio_pass_impostor::RETAIN_IDLE,
        );
        let mut changed = lost || !gone.is_empty();
        if self.differs(&wanted) || !gone.is_empty() {
            let mut store = scene.write();
            let world = &mut store.world;
            for key in gone {
                if let Some(holder) = self.holders.remove(&key) {
                    if let Some(composed) = &holder.composed {
                        composed.release(runtime);
                    }
                    holder.wants.iter().for_each(|want| {
                        want.publish(None);
                        want.set_plant_ready(false);
                    });
                    world.despawn(holder.entity);
                }
            }
            for (key, (mesh_asset, materials, wants)) in wanted {
                match self.holders.get_mut(&key) {
                    Some(holder) => {
                        // A new owner's wants on a surviving holder are told what the holder resolved.
                        holder.wants = wants;
                        changed = true;
                    }
                    None => {
                        let entity = world.spawn();
                        let mut mesh = StaticMeshComponent::unplaced(&mesh_asset, &materials);
                        // The virtual-geometry host follows every mesh of the world: this one's
                        // clusters are built, streamed and stood in for like an object's.
                        mesh.virtual_geometry =
                            wants.iter().any(OwnedGeometryWant::wants_virtual_geometry);
                        world.insert(entity, mesh);
                        world.insert(entity, HeldBy(Arc::downgrade(&self.alive)));
                        // Its plant, where an owner draws it as one, is made below with every other holder's.
                        self.holders.insert(
                            key,
                            Holder {
                                entity,
                                mesh_asset,
                                materials,
                                wants,
                                resolved: None,
                                extents: None,
                                composed: None,
                            },
                        );
                    }
                }
            }
        }
        if self.holders.is_empty() {
            if changed {
                self.lay_out();
            }
            self.settle(now);
            return;
        }
        let clade_on = self.clade.enabled;
        let scene = scene.read();
        for holder in self.holders.values_mut() {
            let resolved = resolve(&scene.world, mirror, holder.entity, &mut holder.extents);
            if resolved != holder.resolved {
                holder.resolved = resolved;
                changed = true;
            }
            for want in holder
                .wants
                .iter()
                .filter(|want| want.wants_virtual_geometry())
            {
                want.set_content(
                    scene
                        .world
                        .get::<StaticMeshComponent>(holder.entity)
                        .map_or(0, |mesh| mesh.source_key().0),
                );
            }
            // A plant for the mesh, once an owner draws it as one (`OwnedGeometryWant::composed`: a layer that
            // draws Clades) and Clade is on: no other mesh is given a source, derived or cooked.
            if holder.composed.is_none() && wants_plant(clade_on, &holder.wants) {
                holder.composed = ComposedHolder::of(&holder.mesh_asset);
            }
            if let Some(composed) = &mut holder.composed {
                changed |= composed.advance(runtime);
            }
        }
        if changed {
            self.lay_out();
        }
        drop(scene);
        self.settle(now);
    }

    /// Forgets the holders whose entity is no longer theirs ([`Holder::stands`]), without
    /// despawning it: whether any was. A wanted one is made again by this sync.
    fn drop_lost(&mut self, world: &World, runtime: &VgRuntime) -> bool {
        let lost: Vec<u128> = self
            .holders
            .iter()
            .filter(|(_, holder)| !holder.stands(world))
            .map(|(key, _)| *key)
            .collect();
        for key in &lost {
            self.idle.remove(key);
            if let Some(holder) = self.holders.remove(key) {
                if let Some(composed) = &holder.composed {
                    composed.release(runtime);
                }
                holder.wants.iter().for_each(|want| {
                    want.publish(None);
                    want.set_plant_ready(false);
                });
            }
        }
        !lost.is_empty()
    }

    /// Records what a sync read. It is settled when nothing is still to come without a write (a
    /// holder expiring by time, a mesh or material not resident yet, a plant being derived or cooked or that the
    /// virtual-geometry runtime streams) and the sync before read the same: a frame has flushed
    /// between them, so the pool ranges read are those writes'.
    fn settle(&mut self, now: Seen) {
        let settled = self.seen.is_some_and(|(before, _)| before == now)
            && self.idle.is_empty()
            && self.holders.values().all(|holder| {
                holder.resolved.is_some()
                    && holder.composed.as_ref().is_none_or(ComposedHolder::is_off)
            });
        self.seen = Some((now, settled));
    }

    /// Lays the resolved holders out as the table and hands each want its sections.
    fn lay_out(&mut self) {
        let mut ready: Vec<(u128, &mut Holder)> = self
            .holders
            .iter_mut()
            .filter(|(_, holder)| holder.resolved.is_some())
            .map(|(key, holder)| (*key, holder))
            .collect();
        ready.sort_unstable_by_key(|(key, _)| *key);
        let mut rows = Vec::with_capacity(ready.len());
        let mut sections: Vec<StaticObjectRow> = Vec::new();
        let mut described: Vec<OwnedSection> = Vec::new();
        let mut composed_rows = Vec::with_capacity(ready.len());
        let mut placements = Vec::new();
        let mut parts = Vec::new();
        let mut composed_sections = Vec::new();
        self.parts_bases.clear();
        for (key, holder) in &mut ready {
            let ResolvedMesh {
                mesh,
                sections: resolved,
                ..
            } = holder.resolved.as_ref().expect("filtered above");
            let first = sections.len() as u32;
            // A resident plant: its placements (with their bounds) and its proxy, its materials onto the
            // mesh's sections. The row's slot is its first prototype's, so the cull lists the plant near
            // for virtual geometry.
            let templates: Vec<StaticObjectRow> =
                resolved.iter().map(|section| section.template).collect();
            let scores: Vec<u8> = resolved
                .iter()
                .map(|section| {
                    let raster = section.material_class >> 16;
                    crate::owned_composed_host::section_foliage_score(
                        raster & helio_mats::FLAG_ALPHA_TEST != 0,
                        raster & helio_mats::FLAG_DOUBLE_SIDED != 0,
                    )
                })
                .collect();
            let mut slot = OWNED_GEOMETRY_NOT_READY;
            let mut composed = OwnedComposedRow::default();
            let plant = holder
                .composed
                .as_ref()
                .filter(|_| self.clade.enabled)
                .and_then(|composed| Some((composed, composed.rows()?)));
            if let Some((composed_holder, plant)) = plant {
                match composed_holder.material_sections(&plant.plant.material_foliage, &scores) {
                    Some((map, skipped)) => {
                        if !skipped.is_empty() {
                            tracing::warn!(
                                "clade: {}: section overrides name no material or section (material, section): {skipped:?}; the default mapping stands",
                                holder.mesh_asset
                            );
                        }
                        let (row, bases) = crate::owned_composed_host::lay_out(
                            &plant,
                            self.viewed.only,
                            &templates,
                            &map,
                            &mut composed_sections,
                            &mut placements,
                            &mut parts,
                        );
                        composed = row;
                        if self.parts_bases.is_empty() {
                            self.parts_bases = bases;
                        }
                        slot = plant
                            .slots
                            .first()
                            .copied()
                            .unwrap_or(OWNED_GEOMETRY_NOT_READY);
                    }
                    // No Clade for this mesh: the row stays not ready, so the owner draws the plant by its far
                    // representation, never as its mesh. Said when the table is laid out (a holder's change).
                    None => tracing::error!(
                        "clade: {}: no section of the mesh matches the plant's materials; the plant has no Clade and is not drawn near",
                        holder.mesh_asset
                    ),
                }
            }
            holder
                .wants
                .iter()
                .for_each(|want| want.set_plant_ready(slot != OWNED_GEOMETRY_NOT_READY));
            composed_rows.push(composed);
            rows.push(OwnedGeometryRow::new(
                *key,
                slot,
                first,
                resolved.len() as u32,
                1.0,
            ));
            let info = Arc::new(OwnedGeometryInfo {
                mesh: *mesh,
                section_first: first,
                sections: resolved
                    .iter()
                    .enumerate()
                    .map(|(index, section)| OwnedSection {
                        row: first + index as u32,
                        material_class: section.material_class,
                        graph_hash: section.graph_hash,
                        bucket: section.bucket,
                    })
                    .collect(),
            });
            described.extend(info.sections.iter().cloned());
            sections.extend(resolved.iter().map(|section| section.template));
            holder
                .wants
                .iter()
                .for_each(|want| want.publish(Some(Arc::clone(&info))));
        }
        for holder in self
            .holders
            .values()
            .filter(|holder| holder.resolved.is_none())
        {
            holder.wants.iter().for_each(|want| {
                want.publish(None);
                want.set_plant_ready(false);
            });
        }
        // The plants' section templates follow every mesh's (the link's rows stay the meshes'): the
        // placements' and the proxies' firsts move with them.
        let base = sections.len() as u32;
        for placement in &mut placements {
            placement.section_first += base;
        }
        for composed in composed_rows
            .iter_mut()
            .filter(|composed| composed.has_proxy())
        {
            composed.proxy_section_first += base;
        }
        sections.extend(composed_sections);
        self.link.set(described);
        let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        table.rows = rows;
        table.composed = composed_rows;
        table.placements = placements;
        table.parts = parts;
        table.sections = sections;
        table.revision += 1;
        drop(table);
        self.write_header();
    }

    /// The entity that holds the mesh of the want with `key`.
    pub(crate) fn holder(&self, key: u128) -> Option<Entity> {
        self.holders.get(&key).map(|holder| holder.entity)
    }

    /// The section rows of a resolved mesh, in order: what an owner lists its own draws from.
    pub(crate) fn section_rows(&self, key: u128) -> impl Iterator<Item = &StaticObjectRow> {
        let resolved = self
            .holders
            .get(&key)
            .and_then(|holder| holder.resolved.as_ref());
        resolved
            .into_iter()
            .flat_map(|mesh| mesh.sections.iter().map(|section| &section.template))
    }

    /// The box that stands for a resolved mesh in shadows, where one does.
    pub(crate) fn shadow_proxy(&self, key: u128) -> Option<ShadowProxy> {
        self.holders.get(&key)?.resolved.as_ref()?.proxy
    }

    /// How many distinct meshes owners hold (resident or not).
    pub fn holders(&self) -> usize {
        self.holders.len()
    }

    /// The mesh asset and materials of every holder (diagnostics).
    pub fn describe(&self) -> Vec<(String, String, bool)> {
        self.holders
            .values()
            .map(|h| {
                (
                    h.mesh_asset.clone(),
                    h.materials.clone(),
                    h.resolved.is_some(),
                )
            })
            .collect()
    }
}

/// Publishes [`OWNED_GEOMETRY`] and [`OWNED_GEOMETRY_SECTIONS`]: rows sorted by key and padded,
/// written when the table changed.
pub struct OwnedGeometryPublisher {
    table: Arc<Mutex<Table>>,
    rows: Output,
    sections: Output,
    composed: Output,
    placements: Output,
    /// The part table: a header row (rewritten each frame: the frame the thinning rotates by),
    /// then the parts.
    parts: Output,
    frame: u32,
    revision: Option<u64>,
}

impl SceneDerivation for OwnedGeometryPublisher {
    fn name(&self) -> &'static str {
        "OwnedGeometryPublisher"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        if self.revision != Some(table.revision) {
            self.revision = Some(table.revision);
            let mut rows = table.rows.clone();
            self.rows.ensure(ctx.device, rows.len() as u32);
            rows.resize(self.rows.rows as usize, OwnedGeometryRow::PADDING);
            ctx.queue
                .write_buffer(&self.rows.buffer, 0, bytemuck::cast_slice(&rows));
            self.rows.content_generation += 1;
            let mut sections = table.sections.clone();
            self.sections.ensure(ctx.device, sections.len() as u32);
            sections.resize(self.sections.rows as usize, bytemuck::Zeroable::zeroed());
            ctx.queue
                .write_buffer(&self.sections.buffer, 0, bytemuck::cast_slice(&sections));
            self.sections.content_generation += 1;
            let mut composed = table.composed.clone();
            self.composed.ensure(ctx.device, composed.len() as u32);
            composed.resize(self.composed.rows as usize, OwnedComposedRow::default());
            ctx.queue
                .write_buffer(&self.composed.buffer, 0, bytemuck::cast_slice(&composed));
            self.composed.content_generation += 1;
            let mut placements = table.placements.clone();
            self.placements.ensure(ctx.device, placements.len() as u32);
            placements.resize(self.placements.rows as usize, OwnedPlacement::default());
            ctx.queue.write_buffer(
                &self.placements.buffer,
                0,
                bytemuck::cast_slice(&placements),
            );
            self.placements.content_generation += 1;
            // Row 0 is the header (same stride). At least one part row after it, zero while no plant is
            // laid out: the shaders' table (`VgComposedTable`) is a header and a runtime array, so its
            // smallest binding is two rows (the passes bind it from the first frame, Clade or not).
            let mut parts = vec![ComposedPart::default()];
            parts.extend_from_slice(&table.parts);
            self.parts.ensure(ctx.device, (parts.len() as u32).max(2));
            parts.resize(self.parts.rows as usize, ComposedPart::default());
            ctx.queue
                .write_buffer(&self.parts.buffer, 0, bytemuck::cast_slice(&parts));
            self.parts.content_generation += 1;
        }
        // The part table's header each frame: the part rules' settings and the frame survivors rotate
        // by. Written only while some plant is composed (48 bytes).
        if !table.parts.is_empty() {
            self.frame = self.frame.wrapping_add(1);
            let header = ComposedHeader {
                tuning: table.clade.tuning.to_gpu(),
                frame: self.frame,
                flags: helio_vg_format::composed::dither_flags(table.clade.dither)
                    | if table.clade.temporal {
                        helio_vg_format::composed::TEMPORAL
                    } else {
                        0
                    }
                    | table.clade.crown.flags()
                    | helio_vg_format::composed::shade_lift_flags(table.clade.shade_lift),
                forced_level: table.clade.force_level
                    | if table.clade.dotted_leaf_edges {
                        helio_vg_format::composed::HASHED_CUT_OUT
                    } else {
                        0
                    },
                highlight: table.highlight,
            };
            ctx.queue
                .write_buffer(&self.parts.buffer, 0, bytemuck::bytes_of(&header));
        }
        SceneDerivationOutput {
            buffers: vec![
                (OWNED_GEOMETRY.key(), self.rows.handle()),
                (OWNED_GEOMETRY_SECTIONS.key(), self.sections.handle()),
                (OWNED_COMPOSED.key(), self.composed.handle()),
                (OWNED_PLACEMENTS.key(), self.placements.handle()),
                (OWNED_COMPOSED_PARTS.key(), self.parts.handle()),
            ],
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plant_is_drawn_only_from_a_row_with_a_resident_asset() {
        let host = OwnedGeometryHost::new();
        let (resident, loading) = (1u128 << 90 | 5, 1u128 << 90 | 6);
        host.table.lock().unwrap_or_else(|p| p.into_inner()).rows = vec![
            OwnedGeometryRow::new(resident, 3, 0, 1, 1.0),
            OwnedGeometryRow::new(loading, OWNED_GEOMETRY_NOT_READY, 1, 1, 1.0),
        ];
        assert!(host.plant_drawn(resident));
        assert!(!host.plant_drawn(loading));
        assert!(!host.plant_drawn(7), "a mesh without a row");
    }

    /// The composed part table binds at the shaders' smallest size (`VgComposedTable`: a header and
    /// one part row) before any plant is laid out. With Clade on and the project's virtual geometry
    /// off, the VG passes bind it from the first frame: a header-only table panicked the renderer
    /// (2026-12-10, every editor of a project with Clade on and no Clade layer would have).
    #[test]
    fn the_composed_part_table_binds_at_its_smallest_size_with_no_plant_laid_out() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
            apply_limit_buckets: false,
        }))
        .expect("an adapter (HELIO_TEST_FALLBACK_ADAPTER=1 for the software one)");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("a device");
        let publisher = OwnedGeometryHost::new().derivation(&device);
        let smallest = helio_vg_format::composed::stand_in().len() as u64;
        assert!(
            publisher.parts.buffer.size() >= smallest,
            "{} bytes, the shaders bind at least {smallest}",
            publisher.parts.buffer.size()
        );
    }

    #[test]
    fn a_want_is_keyed_by_mesh_and_materials_and_clones_are_one_want() {
        let a = OwnedGeometryWant::new("a.mesh", "");
        assert_eq!(a.key(), helio_mesh_api::owned_geometry_key("a.mesh", ""));
        assert!(a.is(&a.clone()) && !a.is(&OwnedGeometryWant::new("a.mesh", "")));
        assert_eq!(
            OwnedGeometryWant::new(" a.mesh ", " ").key(),
            a.key(),
            "the host trims as the owner's key does"
        );
    }

    /// A mesh gets a plant (a source beside it or derived from it, a cook, a gate) only when an owner
    /// draws it as one and Clade is on: a rock of a layer drawn classically is never derived, so it
    /// costs no preparation and can fail no gate.
    #[test]
    fn a_mesh_is_given_a_plant_only_where_an_owner_draws_it_as_one() {
        let (plain, composed) = (
            OwnedGeometryWant::new("rock.mesh", ""),
            OwnedGeometryWant::composed("rock.mesh", ""),
        );
        assert!(!plain.wants_composed() && composed.wants_composed());
        assert_eq!(
            plain.key(),
            composed.key(),
            "one holder a mesh, however it is wanted"
        );
        assert!(!wants_plant(true, &[plain.clone()]));
        assert!(
            wants_plant(true, &[plain.clone(), composed.clone()]),
            "one owner drawing it as a plant is enough"
        );
        assert!(
            !wants_plant(false, &[composed]),
            "Clade off: no plant is made"
        );
        assert!(!wants_plant(true, &[]));
    }

    #[test]
    fn a_holder_survives_its_owners_letting_go_and_coming_back_seconds_later() {
        // A layer switched off for a while and on again: the holder is never released, so there is no
        // frame with nothing resident.
        let mut idle = HashMap::new();
        let held = [7u128, 9u128];
        let (start, grace) = (Instant::now(), Duration::from_secs(60));
        let mut at = |seconds, wanted: &[u128]| {
            expire(
                &mut idle,
                held.iter(),
                |key| wanted.contains(&key),
                start + Duration::from_secs(seconds),
                grace,
            )
        };
        assert!(at(0, &[9]).is_empty());
        assert!(
            at(30, &[9]).is_empty(),
            "7 is unwanted for half the grace, many syncs or one"
        );
        assert!(at(31, &[7, 9]).is_empty());
        assert!(
            at(80, &[9]).is_empty(),
            "wanted again in between: the time restarts"
        );
        assert!(at(139, &[9]).is_empty());
    }

    #[test]
    fn a_holder_nobody_wants_is_released_after_the_grace_and_only_then() {
        let mut idle = HashMap::new();
        let held = [7u128];
        let (start, grace) = (Instant::now(), Duration::from_secs(60));
        for seconds in [0, 1, 59] {
            let at = start + Duration::from_secs(seconds);
            assert!(
                expire(&mut idle, held.iter(), |_| false, at, grace).is_empty(),
                "{seconds} s: still kept"
            );
        }
        assert_eq!(
            expire(&mut idle, held.iter(), |_| false, start + grace, grace),
            vec![7],
            "past the grace: released"
        );
        assert!(idle.is_empty(), "a released holder's time goes with it");
    }

    #[test]
    fn the_entities_of_a_host_that_is_gone_are_abandoned() {
        let mut world = World::new();
        let alive = Arc::new(());
        let (kept, left) = (world.spawn(), world.spawn());
        world.insert(kept, HeldBy(Arc::downgrade(&alive)));
        let gone = Arc::new(());
        world.insert(left, HeldBy(Arc::downgrade(&gone)));
        assert!(abandoned_holders(&world).is_empty());
        drop(gone);
        assert_eq!(abandoned_holders(&world), [left]);
    }

    #[test]
    fn a_holder_whose_entity_the_scene_took_away_does_not_stand() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, StaticMeshComponent::unplaced("tree.mesh", ""));
        let holder = Holder {
            entity,
            mesh_asset: "tree.mesh".into(),
            materials: String::new(),
            wants: Vec::new(),
            resolved: None,
            extents: None,
            composed: None,
        };
        assert!(holder.stands(&world));
        world.despawn(entity);
        assert!(!holder.stands(&world));
        assert!(
            !holder.stands(&World::new()),
            "nor in the scene that replaced it"
        );
    }

    #[test]
    fn owners_wants_become_one_holder_a_distinct_mesh() {
        let mut world = World::new();
        let (a, b) = (world.spawn(), world.spawn());
        let shared = OwnedGeometryWant::new("tree.mesh", "");
        world.insert(
            a,
            OwnedGeometryWants(vec![
                shared.clone(),
                OwnedGeometryWant::new("rock.mesh", ""),
            ]),
        );
        world.insert(
            b,
            OwnedGeometryWants(vec![OwnedGeometryWant::new("tree.mesh", "")]),
        );
        let wanted = OwnedGeometryHost::wanted(&world);
        assert_eq!(
            wanted.len(),
            2,
            "two owners naming tree.mesh share one holder"
        );
        assert_eq!(
            wanted[&shared.key()].2.len(),
            2,
            "both wants are kept to be told"
        );
        let host = OwnedGeometryHost::new();
        assert!(host.differs(&wanted));
        assert!(
            !host.differs(&HashMap::new()),
            "nothing wanted and nothing held"
        );
    }
}
