//! Geometry for owners that draw meshes without a level object each (stored
//! foliage: plants in a packed file), and how they join the frame's
//! virtual-geometry run.
//!
//! The meshes' host resolves what an owner asks for (a mesh asset and its
//! material overrides, named by [`owned_geometry_key`]) into rows the owner's
//! passes read on the GPU:
//!
//! * [`OWNED_GEOMETRY`], one [`OwnedGeometryRow`] per resolved key, sorted
//!   ascending by key: the virtual-geometry asset's slot (or
//!   [`OWNED_GEOMETRY_NOT_READY`] while its root pages are not resident), its
//!   section count and each section's rows;
//! * [`OWNED_GEOMETRY_SECTIONS`], the sections' [`StaticObjectRow`] templates:
//!   material, draw parameters and flags with an identity placement. An owner
//!   copies a template per plant and sets the placement, normal matrix and
//!   bounds, as the portal instances do (`VgRun::SECONDARY`).
//!
//! The owner publishes its instances ([`GpuVgInstance`] with
//! [`INST_PUBLISHED`], 16 bytes, and one object row per section) as registry
//! buffers named by [`VgPublished`] ([`VgRun::DIRECT`]'s), and the run draws
//! them with the scene's: one cull, one visibility buffer, one shade. Only one
//! owner publishes. It offers a [`VgRunGate`] through [`VgRunOffers`]; the
//! meshes' virtual-geometry feature answers there with what the owner needs to
//! know of the run: whether its long pipelines landed
//! ([`VgRunGate::pipelines_ready`]: until then the owner draws classic) and
//! what one cluster bin of it holds ([`VgRunOffers::cluster_capacity`]), so an
//! owner never publishes more than the run can draw.

use std::sync::{Arc, Mutex};

pub use helio_vg_format::{
    GpuVgInstance, VgPublished, VgRun, VgRunGate, INST_COMPOSED, INST_CONE_CULL, INST_ENABLED,
    INST_IMPOSTOR, INST_PUBLISHED, INST_SECTION_MASK, INST_SECTION_SHIFT,
};

use crate::StaticObjectRow;

/// `asset_slot` of a row whose virtual-geometry asset is not resident.
pub const OWNED_GEOMETRY_NOT_READY: u32 = u32::MAX;

/// One resolved mesh of an owner. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OwnedGeometryRow {
    /// [`owned_geometry_key`], low word first.
    pub key: [u32; 4],
    /// The virtual-geometry asset's slot (`vg_asset_ready`), or
    /// [`OWNED_GEOMETRY_NOT_READY`].
    pub asset_slot: u32,
    /// The first of [`Self::section_count`] rows in [`OWNED_GEOMETRY_SECTIONS`].
    pub section_first: u32,
    pub section_count: u32,
    /// Scales the cluster error threshold (`GpuVgInstance::lod_error_scale`).
    pub lod_error_scale: f32,
}

/// Bytes of an [`OwnedGeometryRow`].
pub const OWNED_GEOMETRY_ROW_BYTES: u64 = 32;

const _: () = assert!(std::mem::size_of::<OwnedGeometryRow>() as u64 == OWNED_GEOMETRY_ROW_BYTES);

impl OwnedGeometryRow {
    /// Past the last row: sorts last and matches nothing.
    pub const PADDING: Self = Self {
        key: [u32::MAX; 4],
        asset_slot: OWNED_GEOMETRY_NOT_READY,
        section_first: 0,
        section_count: 0,
        lod_error_scale: 1.0,
    };

    /// The row of `key`.
    pub fn new(
        key: u128,
        asset_slot: u32,
        section_first: u32,
        section_count: u32,
        lod_error_scale: f32,
    ) -> Self {
        Self {
            key: [
                key as u32,
                (key >> 32) as u32,
                (key >> 64) as u32,
                (key >> 96) as u32,
            ],
            asset_slot,
            section_first,
            section_count,
            lod_error_scale,
        }
    }
}

/// The resolved meshes, sorted ascending by key ([`OwnedGeometryRow`]).
pub const OWNED_GEOMETRY: helio_core::BufferContract<OwnedGeometryRow> =
    helio_core::BufferContract::new("owned_geometry");

/// The sections' object row templates ([`OwnedGeometryRow::section_first`]).
pub const OWNED_GEOMETRY_SECTIONS: helio_core::BufferContract<StaticObjectRow> =
    helio_core::BufferContract::new("owned_geometry_sections");

/// The key of a mesh asset and the material overrides drawn with it: what an
/// owner asks the host for, and the host's rows are found by. Stable across
/// runs and machines (two FNV-1a words over both strings).
pub fn owned_geometry_key(mesh_asset: &str, materials: &str) -> u128 {
    fn fnv(seed: u64, parts: [&str; 2]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325 ^ seed;
        for part in parts {
            for byte in part.bytes().chain(std::iter::once(0xff)) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }
    let parts = [mesh_asset, materials];
    let key = (u128::from(fnv(0x9e37_79b9_7f4a_7c15, parts)) << 64) | u128::from(fnv(0, parts));
    // Zero names nothing.
    key.max(1)
}

/// The rows and their lookup in WGSL (`//!use mesh_owned_geometry`):
/// `OwnedGeometry`, `OWNED_NOT_READY`, `OWNED_NONE` and `owned_geometry_find`.
/// A reader declares `owned_geometry: array<OwnedGeometry>` and includes
/// `mesh_impostor_ready` for `content_less` ([`crate::IMPOSTOR_READY_SNIPPET`]).
pub const OWNED_GEOMETRY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_owned_geometry", "shaders/owned_geometry.wgsl");

/// `VgInstance`, its `VG_INST_*` flags and the cluster rows
/// (`//!use helio_vg_format`): what an owner writes its instances with.
pub const VG_FORMAT_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::shader::ShaderSnippet::new("//!use helio_vg_format", helio_vg_format::WGSL);

/// What one cluster bin of a run holds now (its settings can change while the graph runs).
type ClusterCapacity = Arc<dyn Fn() -> u32 + Send + Sync>;

/// The gates of the owners that publish into the frame's virtual-geometry run: owners
/// offer, the meshes' virtual-geometry feature reads when it builds the graph
/// and answers with the run's capacity ([`Self::set_cluster_capacity`]).
/// Clones share them.
#[derive(Clone, Default)]
pub struct VgRunOffers(Arc<Mutex<Offers>>);

#[derive(Default)]
struct Offers {
    gates: Vec<(&'static str, VgRunGate)>,
    /// Of the run built for the offers; `None` until one is, and where none is.
    capacity: Option<ClusterCapacity>,
}

impl VgRunOffers {
    /// Offers `gate` under `name`, replacing the offer of that name (a graph
    /// rebuilt offers again). The owner opens the gate while it publishes
    /// instances.
    pub fn offer(&self, name: &'static str, gate: VgRunGate) {
        let mut offers = self.0.lock().unwrap_or_else(|p| p.into_inner());
        match offers
            .gates
            .iter_mut()
            .find(|(offered, _)| *offered == name)
        {
            Some(held) => held.1 = gate,
            None => offers.gates.push((name, gate)),
        }
    }

    /// The feature's answer when it built the run: `capacity` gives the clusters one bin of it holds
    /// before any is dropped, whenever it is asked (0: the run draws nothing now).
    pub fn set_cluster_capacity(&self, capacity: impl Fn() -> u32 + Send + Sync + 'static) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).capacity = Some(Arc::new(capacity));
    }

    /// The clusters one bin of the run holds now. 0 where no run was built for the offers (the device
    /// cannot run it, or the view is not the frame's own): nothing would draw what an owner publishes.
    ///
    /// Every cluster of the run may land in one bin, so an owner whose instances cannot be drawn with
    /// more than this many clusters at their coarsest never overflows one.
    pub fn cluster_capacity(&self) -> u32 {
        let capacity = self
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .capacity
            .clone();
        capacity.map_or(0, |capacity| capacity())
    }

    /// The offered gates, in the order they were first offered.
    pub fn gates(&self) -> Vec<VgRunGate> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .gates
            .iter()
            .map(|(_, gate)| gate.clone())
            .collect()
    }
}

/// Raster flag (in [`crate::DrawSegment::raster_flags`]) of a segment whose cut-out is tested
/// against a threshold hashed from the surface's position (hashed alpha) instead of the
/// material's fixed one: coverage that survives minification without the thinning a fixed test
/// gives. Set by an owner on its own segments; the classic G-buffer drawer reads it.
pub const RASTER_FLAG_HASHED_ALPHA: u32 = 1 << 14;

/// One section of an owned mesh, as the owner's draws need it on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnedSection {
    /// The section's row in [`OWNED_GEOMETRY_SECTIONS`]; also the index of its draw in the
    /// owner's indirect list.
    pub row: u32,
    /// The segment's packed class: the material's template class, its raster flags above
    /// (double sided, alpha test), as the object batch keys its draws.
    pub material_class: u32,
    pub graph_hash: u64,
    pub bucket: crate::ShadingBucket,
}

/// An owned mesh whole, where its geometry lies in the pools: what an owner needs that draws every
/// triangle itself with a surface of its own (a cable made of a mesh).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OwnedMesh {
    /// The first of its [`Self::index_count`] indices in [`crate::MESH_INDICES`].
    pub first_index: u32,
    pub index_count: u32,
    /// What an index counts from in [`crate::MESH_VERTICES`].
    pub base_vertex: i32,
    /// The box its vertices fill, in its own space.
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// What the host resolved of one [`OwnedGeometryWant`].
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedGeometryInfo {
    pub mesh: OwnedMesh,
    /// The row of the first section in [`OWNED_GEOMETRY_SECTIONS`].
    pub section_first: u32,
    /// Its sections, in order.
    pub sections: Arc<[OwnedSection]>,
}

struct OwnedWantState {
    mesh_asset: String,
    materials: String,
    composed: bool,
    virtual_geometry: bool,
    /// The content id of the mesh's clusters, once it is loaded (0: not yet).
    content: Mutex<u128>,
    info: Mutex<Option<Arc<OwnedGeometryInfo>>>,
    revision: std::sync::atomic::AtomicU64,
    plant_ready: std::sync::atomic::AtomicBool,
}

/// One mesh an owner without a mesh entity draws as real geometry (stored foliage: plants in a
/// packed file). The owner puts its wants on its own entity as [`OwnedGeometryWants`]; the
/// meshes' host holds the mesh resident in the shared pools while a want names it, publishes
/// its rows ([`OWNED_GEOMETRY`], [`OWNED_GEOMETRY_SECTIONS`]) and writes what the CPU needs
/// of them into the want ([`Self::info`]). Clones are the same want.
#[derive(Clone)]
pub struct OwnedGeometryWant(Arc<OwnedWantState>);

impl OwnedGeometryWant {
    /// A want of the mesh asset at the project-relative `mesh_asset` drawn with `materials`
    /// (the JSON of the mesh component's `material_slots`; empty for the mesh's own).
    pub fn new(mesh_asset: impl Into<String>, materials: impl Into<String>) -> Self {
        Self::of(mesh_asset.into(), materials.into(), false, false)
    }

    fn of(mesh_asset: String, materials: String, composed: bool, virtual_geometry: bool) -> Self {
        Self(Arc::new(OwnedWantState {
            mesh_asset,
            materials,
            composed,
            virtual_geometry,
            content: Mutex::new(0),
            info: Mutex::new(None),
            revision: std::sync::atomic::AtomicU64::new(0),
            plant_ready: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    /// [`Self::new`], for an owner that draws the mesh's own clusters (a mesh instance set): the
    /// host builds and streams them as for an object with virtual geometry on, and holds the
    /// mesh's fallback in the pools once they are resident. [`Self::content`] finds them. Such a
    /// mesh has its own key: another owner of the same mesh keeps the full geometry.
    pub fn virtual_geometry(mesh_asset: impl Into<String>, materials: impl Into<String>) -> Self {
        Self::of(mesh_asset.into(), materials.into(), false, true)
    }

    /// Whether this is a [`Self::virtual_geometry`] want.
    pub fn wants_virtual_geometry(&self) -> bool {
        self.0.virtual_geometry
    }

    /// The content id the mesh's clusters are streamed under, once it is loaded.
    pub fn content(&self) -> Option<u128> {
        Some(*self.0.content.lock().unwrap_or_else(|p| p.into_inner()))
            .filter(|content| *content != 0)
    }

    /// The host's side: records [`Self::content`].
    pub fn set_content(&self, content: u128) {
        let mut held = self.0.content.lock().unwrap_or_else(|p| p.into_inner());
        if *held != content {
            *held = content;
            self.0
                .revision
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// [`Self::new`], for an owner that draws the mesh as a composed plant (a Clade) where it is near: the
    /// host then gives the mesh a plant source (the one beside it, else one derived from the mesh), cooks it
    /// and publishes its rows ([`crate::OWNED_COMPOSED`]). Without it the host makes no plant of the mesh.
    pub fn composed(mesh_asset: impl Into<String>, materials: impl Into<String>) -> Self {
        Self::of(mesh_asset.into(), materials.into(), true, false)
    }

    /// Whether the owner draws the mesh as a composed plant ([`Self::composed`]). Not part of the key: a
    /// mesh wanted both ways has one holder, with its plant.
    pub fn wants_composed(&self) -> bool {
        self.0.composed
    }

    pub fn mesh_asset(&self) -> &str {
        &self.0.mesh_asset
    }

    pub fn materials(&self) -> &str {
        &self.0.materials
    }

    /// The key the host's rows are found by ([`owned_geometry_key`]).
    pub fn key(&self) -> u128 {
        let key = owned_geometry_key(self.0.mesh_asset.trim(), self.0.materials.trim());
        // One bit apart from the plain want's.
        if self.0.virtual_geometry {
            (key ^ 1).max(1)
        } else {
            key
        }
    }

    /// What the host resolved, once the mesh and its materials are resident; `None` before.
    pub fn info(&self) -> Option<Arc<OwnedGeometryInfo>> {
        self.0
            .info
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Moves whenever [`Self::info`] or [`Self::content`] changes.
    pub fn revision(&self) -> u64 {
        self.0.revision.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The host's side: records what it resolved. Nothing happens when it is what is held.
    pub fn publish(&self, info: Option<Arc<OwnedGeometryInfo>>) {
        let mut held = self.0.info.lock().unwrap_or_else(|p| p.into_inner());
        if *held != info {
            *held = info;
            self.0
                .revision
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether the host has this mesh's composed plant resident and in its rows: an owner that
    /// switches to drawing Clades keeps drawing what it drew before until then.
    pub fn plant_ready(&self) -> bool {
        self.0
            .plant_ready
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The host's side: records whether the plant is drawn from its rows.
    pub fn set_plant_ready(&self, ready: bool) {
        self.0
            .plant_ready
            .store(ready, std::sync::atomic::Ordering::Release);
    }

    /// Whether `other` is this very want.
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for OwnedGeometryWant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedGeometryWant")
            .field("mesh_asset", &self.0.mesh_asset)
            .finish()
    }
}

/// The meshes an owner draws as real geometry, as a component on the owner's own entity.
#[derive(Clone, Debug, Default)]
pub struct OwnedGeometryWants(pub Vec<OwnedGeometryWant>);

/// The sections the meshes' host laid out in [`OWNED_GEOMETRY_SECTIONS`], by row, for the passes that
/// draw them: a renderer's config carries one ([`crate::OwnedGeometryLink`] is a clone of the host's
/// own), so a drawer builds its material segments from the same table the GPU rows come from.
#[derive(Clone, Default)]
pub struct OwnedGeometryLink(
    Arc<Mutex<Arc<[OwnedSection]>>>,
    Arc<std::sync::atomic::AtomicBool>,
);

impl OwnedGeometryLink {
    /// Sets whether the owners' composed plants cast from their clusters rather than as their
    /// impostors (the project's `clade.shadow_source`), read each frame by their drawers.
    pub fn set_clade_geometry_shadows(&self, on: bool) {
        self.1.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// As last set; false until the host says otherwise.
    pub fn clade_geometry_shadows(&self) -> bool {
        self.1.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Replaces the table: `sections[i]` describes row `i` of [`OWNED_GEOMETRY_SECTIONS`].
    pub fn set(&self, sections: Vec<OwnedSection>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = sections.into();
    }

    /// The table as last set.
    pub fn sections(&self) -> Arc<[OwnedSection]> {
        Arc::clone(&self.0.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_stable_distinct_and_never_zero() {
        let a = owned_geometry_key("assets/oak.mesh", "{}");
        assert_eq!(a, owned_geometry_key("assets/oak.mesh", "{}"));
        assert_ne!(a, owned_geometry_key("assets/oak.mesh", "{\"0\":1}"));
        assert_ne!(a, owned_geometry_key("assets/oak.mesh{}", ""));
        assert_ne!(a, owned_geometry_key("assets/pine.mesh", "{}"));
        assert_ne!(owned_geometry_key("", ""), 0);
    }

    #[test]
    fn a_want_of_clusters_has_a_holder_of_its_own() {
        let plain = OwnedGeometryWant::new("rock.mesh", "");
        let clusters = OwnedGeometryWant::virtual_geometry("rock.mesh", "");
        assert_ne!(plain.key(), clusters.key());
        assert_eq!(
            clusters.key(),
            OwnedGeometryWant::virtual_geometry(" rock.mesh ", "").key()
        );
        let before = clusters.revision();
        assert_eq!(clusters.content(), None);
        clusters.set_content(7);
        assert_eq!(
            (clusters.content(), clusters.revision()),
            (Some(7), before + 1)
        );
    }

    #[test]
    fn rows_sort_by_the_key_as_a_u128() {
        let low = OwnedGeometryRow::new(5, 0, 0, 1, 1.0);
        let high = OwnedGeometryRow::new(1u128 << 96, 0, 0, 1, 1.0);
        let word = |row: &OwnedGeometryRow| {
            (u128::from(row.key[3]) << 96)
                | (u128::from(row.key[2]) << 64)
                | (u128::from(row.key[1]) << 32)
                | u128::from(row.key[0])
        };
        assert!(word(&low) < word(&high));
        assert!(word(&high) < word(&OwnedGeometryRow::PADDING));
    }

    #[test]
    fn an_offer_by_name_replaces() {
        let offers = VgRunOffers::default();
        let first = VgRunGate::default();
        offers.offer("owner", first.clone());
        offers.offer("owner", VgRunGate::default());
        assert_eq!(offers.gates().len(), 1);
        first.set(false);
        assert!(
            offers.gates()[0].is_open(),
            "the replaced gate is not the held one"
        );
    }

    /// The capacity is asked of the run each time (its settings are live), through any clone of the
    /// offers, and is 0 while no run answered.
    #[test]
    fn the_run_answers_with_its_capacity_as_it_is_now() {
        let offers = VgRunOffers::default();
        let owners = offers.clone();
        assert_eq!(
            owners.cluster_capacity(),
            0,
            "no run: nothing draws an owner's instances"
        );
        let holds = Arc::new(std::sync::atomic::AtomicU32::new(1 << 20));
        let probe = Arc::clone(&holds);
        offers.set_cluster_capacity(move || probe.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(owners.cluster_capacity(), 1 << 20);
        holds.store(4096, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            owners.cluster_capacity(),
            4096,
            "a setting changed: no rebuild needed to see it"
        );
    }
}
