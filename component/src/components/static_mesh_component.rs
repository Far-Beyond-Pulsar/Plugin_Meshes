//! Static mesh component for mesh asset assignment.

#[cfg(feature = "gpu")]
mod gpu_lease;
#[cfg(feature = "gpu")]
pub use gpu_lease::{LoadedMeshGpuLease, acquire_mesh_asset_gpu_lease};

use engine_class_derive::{engine_class, register_scene_props_applier, world_component};
use helio_mesh_api::PackedVertex;
use pulsar_reflection::{ReflectError, ScenePropsProjector};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use crate::mesh_cache::{MeshAssetFile, MeshMaterialSlot, MeshSection};
use crate::mesh_files::open_mesh_asset;
use helio_component::subsystems::resolve_asset_path;
use pulsar_scenedb::{AssetId, AssetPayload, AssetView, Prefetch, Residency, SharedSlice};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

// Mat4/Quat/Vec3 used to build the transform passed to sync_mesh_object.

// ── MeshAssetPath ─────────────────────────────────────────────────────────────

/// Strongly-typed wrapper for mesh asset paths.
///
/// Using this as a field type causes the reflection property inspector to render
/// a mesh-asset search browser (via `AssetPicker`) instead of a plain text box.
///
/// Serialises transparently as a JSON string so existing scene files require no
/// migration.
///
/// # Example
///
/// ```ignore
/// #[property]
/// pub mesh_asset: MeshAssetPath,
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MeshAssetPath(pub String);

impl MeshAssetPath {
    /// Create a new `MeshAssetPath` from any string-like value.
    pub fn new(path: impl Into<String>) -> Self {
        Self(path.into())
    }

    /// Borrow the inner path string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if the path is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Names geometry generated at runtime (not an asset file) by its
    /// content id, so it interns like an asset's: equal content shares one
    /// GPU copy, and a changed shape is a new id. Never loaded from disk.
    pub fn generated(content_id: u128) -> Self {
        Self(format!("{GENERATED_MESH_PREFIX}{content_id:032x}"))
    }

    /// The content id of a [`Self::generated`] path.
    pub fn generated_content_id(&self) -> Option<u128> {
        let hex = self.0.strip_prefix(GENERATED_MESH_PREFIX)?;
        (hex.len() == 32)
            .then(|| u128::from_str_radix(hex, 16).ok())
            .flatten()
            .filter(|id| *id != 0)
    }
}

/// Prefix of [`MeshAssetPath::generated`] paths.
const GENERATED_MESH_PREFIX: &str = "generated-mesh:";

/// The content identity of the file a path names (Pulsar-Native#632/#659),
/// what [`MeshGeometryKey::for_path`] keys geometry by. Resolution: an empty
/// path is `HandleId::ZERO` (no asset); otherwise resolves the
/// project-relative path and defers to `mesh_cache::content_id_for_path`
/// (native `.mesh` v2-v5: a header read; anything else: a canonical-path +
/// mtime/size memoized hash — see that fn's own doc for why this converges
/// path aliases onto one id and mints a new one on a real edit). No project
/// path available, or the file can't be read at all, ALSO falls back to
/// `HandleId::ZERO`. A [`MeshAssetPath::generated`] path carries its id
/// itself.
impl pulsar_scenedb::handle_ledger::ContentAddressed for MeshAssetPath {
    fn content_id(&self) -> pulsar_scenedb::handle_ledger::HandleId {
        use pulsar_scenedb::handle_ledger::HandleId;

        if let Some(id) = self.generated_content_id() {
            return HandleId(id);
        }
        let path = self.0.trim();
        if path.is_empty() {
            return HandleId::ZERO;
        }
        let Some(project_root) = engine_state::get_project_path() else {
            return HandleId::ZERO;
        };
        let abs_path = helio_component::subsystems::resolve_asset_path(
            std::path::Path::new(&project_root),
            path,
        );
        crate::mesh_cache::content_id_for_path(&abs_path)
            .map(HandleId)
            .unwrap_or(HandleId::ZERO)
    }
}

// ── Mesh assets (SceneDB#84) ──────────────────────────────────────────────────

/// Which loaded geometry a [`StaticMeshComponent`]'s `vertices`/`indices`
/// hold: the content id SceneDB interns their GPU copy under. Zero until the
/// component's mesh asset is bound (an empty, private GPU row), then the id
/// of the content that was loaded, so components showing the same content
/// share one GPU copy and a re-import that changed the file is a new id.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MeshGeometryKey(pub u128);

impl MeshGeometryKey {
    /// No geometry bound.
    pub const NONE: Self = Self(0);

    /// The key of the geometry `path` names as its file is now (or, for a
    /// [`MeshAssetPath::generated`] path, the id it carries): for geometry
    /// a caller fills in itself rather than through the mesh asset.
    pub fn for_path(path: &MeshAssetPath) -> Self {
        use pulsar_scenedb::handle_ledger::ContentAddressed;
        Self(path.content_id().0)
    }
}

impl pulsar_scenedb::handle_ledger::ContentAddressed for MeshGeometryKey {
    fn content_id(&self) -> pulsar_scenedb::handle_ledger::HandleId {
        pulsar_scenedb::handle_ledger::HandleId(self.0)
    }
}

/// Mesh geometry held once and shared: what an instance's
/// `vertices`/`indices`/`mesh_sections` hold, under `key`.
#[derive(Debug, Default)]
pub struct MeshGeometry {
    pub key: MeshGeometryKey,
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
    pub sections: Vec<MeshSection>,
    /// How far its surface may be off the mesh's, in the mesh's units: a
    /// virtual-geometry fallback is a simplified copy. 0: it is the mesh.
    pub surface_error: f32,
}

/// A virtual-geometry fallback as it was cut.
#[derive(Clone)]
pub struct FallbackCut {
    pub geometry: Arc<MeshGeometry>,
    /// The error it was cut at, in the mesh's units (its surface may be
    /// nearer: [`MeshGeometry::surface_error`]).
    pub error: f32,
    /// What the mesh's other cuts would cost.
    #[cfg(feature = "gpu")]
    pub cuts: crate::copy_budget::CopyCuts,
}

impl MeshGeometry {
    /// Bytes its vertices and indices take on the GPU.
    pub fn gpu_bytes(&self) -> u64 {
        (self.vertices.len() * std::mem::size_of::<PackedVertex>() + self.indices.len() * 4) as u64
    }
}

/// A mesh's full geometry, kept on the CPU while its instance's
/// `vertices`/`indices` hold its virtual-geometry fallback
/// ([`StaticMeshComponent::full_geometry`]): the source to show again when
/// the instance stops using virtual geometry.
#[derive(Clone)]
pub enum FullGeometry {
    /// The mesh asset's loaded payload (shared with the world's asset
    /// cache), under the key its binding gave it.
    Asset {
        key: MeshGeometryKey,
        mesh: Arc<LoadedMesh>,
    },
    /// Geometry its writer filled in (a generated mesh), shared by the
    /// instances that showed it.
    Owned(Arc<MeshGeometry>),
}

impl FullGeometry {
    pub fn key(&self) -> MeshGeometryKey {
        match self {
            Self::Asset { key, .. } => *key,
            Self::Owned(geometry) => geometry.key,
        }
    }

    pub fn vertices(&self) -> &[PackedVertex] {
        match self {
            Self::Asset { mesh, .. } => &mesh.vertices,
            Self::Owned(geometry) => &geometry.vertices,
        }
    }

    pub fn indices(&self) -> &[u32] {
        match self {
            Self::Asset { mesh, .. } => &mesh.indices,
            Self::Owned(geometry) => &geometry.indices,
        }
    }

    /// The vertices as the instance holds them: shared, not copied.
    pub fn shared_vertices(&self) -> SharedSlice<PackedVertex> {
        match self {
            Self::Asset { mesh, .. } => mesh.vertices.clone(),
            Self::Owned(geometry) => geometry.vertices.clone(),
        }
    }

    /// The indices as the instance holds them: shared, not copied.
    pub fn shared_indices(&self) -> SharedSlice<u32> {
        match self {
            Self::Asset { mesh, .. } => mesh.indices.clone(),
            Self::Owned(geometry) => geometry.indices.clone(),
        }
    }

    pub fn sections(&self) -> &[MeshSection] {
        match self {
            Self::Asset { mesh, .. } => &mesh.sections,
            Self::Owned(geometry) => &geometry.sections,
        }
    }

    /// Bytes its vertices and indices take on the GPU while shown.
    pub fn gpu_bytes(&self) -> u64 {
        (std::mem::size_of_val(self.vertices()) + self.indices().len() * 4) as u64
    }
}

impl std::fmt::Debug for FullGeometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FullGeometry")
            .field("key", &self.key())
            .field("vertices", &self.vertices().len())
            .field("indices", &self.indices().len())
            .finish()
    }
}

/// The SceneDB asset kind of mesh files. A mesh asset's source is its
/// file's absolute path.
pub const MESH_ASSET_KIND: &str = "mesh";

/// A loaded mesh asset: what every component showing it is bound to.
///
/// The geometry is held once, here, and the components showing it hold clones
/// of these slices (their GPU copy is one interned range per content id, so
/// the CPU side is one allocation per asset the same way): binding an asset to
/// thousands of instances copies no vertex. A native mesh's geometry is its
/// file, mapped: with a virtual-geometry fallback shown, nothing reads it, and
/// it takes no memory.
pub struct LoadedMesh {
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
    /// Index ranges that route the geometry to material slots.
    pub sections: Vec<MeshSection>,
    pub material_slots: Vec<MeshMaterialSlot>,
    /// Local-space bounding sphere of the vertices.
    pub bounds_local: [f32; 4],
    /// The content id the file was read as (0 when it has none).
    pub content_id: u128,
    /// The key of the geometry as held here, where it differs from the file's content
    /// (tiled, [`crate::mesh_tiling`]); 0 otherwise.
    pub tiled_key: u128,
    /// The virtual-geometry fallback cut as the file was loaded, with its
    /// error: what an instance that draws virtual geometry is bound to.
    pub fallback: Option<FallbackCut>,
    /// Whether the geometry has been read in for an upload.
    pub warmth: Warmth,
}

/// A mesh's geometry with a lightmap layout of its own
/// ([`StaticMeshComponent::lay_out`]).
#[derive(Debug, Clone)]
pub struct LaidOutGeometry {
    pub key: MeshGeometryKey,
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
}

/// Whether a mapped geometry's pages have been read ([`LoadedMesh::ready_to_upload`]).
#[derive(Default)]
pub struct Warmth(AtomicU8);

impl Warmth {
    const COLD: u8 = 0;
    const READING: u8 = 1;
    const READY: u8 = 2;
    /// The task that read ended without having read.
    const FAILED: u8 = 3;
}

/// Held by the task that reads: dropped while the geometry is not read in (the task panicked,
/// or never ran), it gives the read up.
struct Read(Arc<LoadedMesh>);

impl Drop for Read {
    fn drop(&mut self) {
        let state = &self.0.warmth.0;
        let gave_up = state.compare_exchange(
            Warmth::READING,
            Warmth::FAILED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if gave_up.is_ok() {
            tracing::error!("mesh geometry could not be read in; it is not uploaded in full");
        }
    }
}

impl LoadedMesh {
    /// Whether the full geometry can go to the GPU without the calling thread
    /// waiting for the disk. The first time it cannot, a background task starts
    /// reading it: ask again in a later frame.
    pub fn ready_to_upload(self: &Arc<Self>) -> bool {
        if !self.vertices.is_mapped() && !self.indices.is_mapped() {
            return true;
        }
        let state = &self.warmth.0;
        let was = state.compare_exchange(
            Warmth::COLD,
            Warmth::READING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if was.is_ok() {
            let mesh = Read(Arc::clone(self));
            helio_tasks::submit(
                helio_tasks::JobSpec::new("Read mesh geometry").owner("meshes"),
                move |_| {
                    let mesh = mesh;
                    mesh.0.read_geometry();
                },
            );
        }
        was == Err(Warmth::READY)
    }

    /// Whether reading the geometry in was given up: [`Self::ready_to_upload`] will not
    /// become true, so there is nothing to wait for.
    pub fn read_failed(&self) -> bool {
        self.warmth.0.load(Ordering::Acquire) == Warmth::FAILED
    }

    /// Reads the full geometry in, on a thread that may wait.
    fn read_geometry(&self) {
        self.vertices.touch();
        self.indices.touch();
        self.warmth.0.store(Warmth::READY, Ordering::Release);
    }

    fn resident_size_bytes(&self) -> usize {
        let geometry = self.vertices.heap_bytes() + self.indices.heap_bytes();
        let sections = self
            .sections
            .len()
            .saturating_mul(std::mem::size_of::<MeshSection>());
        let material_metadata = self
            .material_slots
            .iter()
            .map(|slot| slot.name.len())
            .sum::<usize>();
        let fallback = self.fallback.as_ref().map_or(0, |cut| {
            cut.geometry.vertices.heap_bytes() + cut.geometry.indices.heap_bytes()
        });
        geometry
            .saturating_add(fallback)
            .saturating_add(sections)
            .saturating_add(std::mem::size_of::<crate::mesh_cache::MeshLocalBounds>())
            .saturating_add(material_metadata)
    }
}

/// Registers the mesh asset kind with SceneDB: its loader, and how a
/// [`StaticMeshComponent`] takes in a loaded mesh. Idempotent; done on the
/// first [`mesh_asset_id`].
pub fn register_mesh_assets() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        pulsar_scenedb::register_loader(MESH_ASSET_KIND, load_mesh_asset);
        pulsar_scenedb::register_load_cost(MESH_ASSET_KIND, crate::load_cost::load_cost);
        pulsar_scenedb::register_asset_extent(MESH_ASSET_KIND, crate::load_cost::extent);
        pulsar_scenedb::register_payload_size(MESH_ASSET_KIND, |payload| {
            payload
                .downcast_ref::<LoadedMesh>()
                .map_or(0, LoadedMesh::resident_size_bytes)
        });
        pulsar_scenedb::register_binding::<StaticMeshComponent>(MESH_ASSET_KIND, bind_mesh_asset);
    });
}

/// The shared SceneDB residency entry for a declared mesh asset.
///
/// LOD render views request the selected asset through this cache and retain
/// the returned `Arc` only while that level is active. Adjacent levels can
/// use [`prefetch_mesh_asset`] without becoming strong references in the
/// authored component's asset ledger.
pub fn mesh_asset_residency(asset: AssetId) -> Option<Residency<LoadedMesh>> {
    if asset.is_zero() {
        return None;
    }
    let (kind, source) = asset.source()?;
    if kind != MESH_ASSET_KIND {
        return None;
    }

    const MAX_MESH_RESIDENCIES: usize = 4096;
    static CACHE: OnceLock<Mutex<HashMap<(AssetId, u128), Residency<LoadedMesh>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache.lock().unwrap_or_else(|poison| poison.into_inner());
    // AssetId names a source path and stays stable across reimports. Include
    // the source content id in the residency key so file reloads rebuild the
    // cooked mesh while unchanged content still shares one resident value.
    let content_id =
        crate::mesh_cache::content_id_for_path(std::path::Path::new(source.as_ref())).unwrap_or(0);
    // Reimports replace this asset's previous cache identity. Residency
    // handles already returned to active views remain valid after removal.
    cache.retain(|(cached_asset, cached_content), _| {
        *cached_asset != asset || *cached_content == content_id
    });
    if cache.len() >= MAX_MESH_RESIDENCIES
        && !cache.contains_key(&(asset, content_id))
        && let Some(victim) = cache.keys().next().copied()
    {
        cache.remove(&victim);
    }
    Some(
        cache
            .entry((asset, content_id))
            .or_insert_with(|| {
                let source = source.to_string();
                Residency::lazy(LoadedMesh::resident_size_bytes, move || {
                    load_mesh_asset_data(&source)
                })
            })
            .clone(),
    )
}

/// Current source content identity used to invalidate a selected GPU lease
/// after the asset is reimported or edited in place.
pub fn mesh_asset_content_version(asset: AssetId) -> Option<u128> {
    let (kind, source) = asset.source()?;
    (kind == MESH_ASSET_KIND).then(|| {
        crate::mesh_cache::content_id_for_path(std::path::Path::new(source.as_ref())).unwrap_or(0)
    })
}

/// Start loading a declared LOD mesh on SceneDB's asset loader workers.
/// The caller keeps the returned prefetch while the view may soon need it.
pub fn prefetch_mesh_asset(asset: AssetId) -> Option<Prefetch<LoadedMesh>> {
    Some(mesh_asset_residency(asset)?.prefetch())
}

/// The asset id of the mesh `mesh_asset` names, declared so the world can
/// load it. [`AssetId::ZERO`] for no mesh, a generated mesh (never loaded
/// from disk), or when there is no project to resolve the path against.
pub fn mesh_asset_id(mesh_asset: &MeshAssetPath) -> AssetId {
    let path = mesh_asset.as_str().trim();
    if path.is_empty() || mesh_asset.generated_content_id().is_some() {
        return AssetId::ZERO;
    }
    let Some(project_root) = engine_state::get_project_path() else {
        tracing::warn!(
            "StaticMeshComponent: no project path available, cannot resolve mesh_asset '{path}'"
        );
        return AssetId::ZERO;
    };
    register_mesh_assets();
    AssetId::declare(MESH_ASSET_KIND, &mesh_source(&project_root, path))
}

/// The [`engine_fs::read_ahead`] question whether the project's own file is
/// there, for a mesh found elsewhere.
const MESH_OUTRANKED: &str = "mesh.outranked";

/// The source string (absolute path) the mesh asset at the project-relative
/// `path` is declared under. A file event's path maps to the same string.
///
/// Every object that comes into a world asks, on the thread that writes the
/// world, and finding the file is a dozen questions to the disk (0.4 ms on
/// Windows): one that was found is not looked for again.
pub fn mesh_source(project_root: &str, path: &str) -> String {
    static FOUND: Mutex<FoundSources> = Mutex::new(FoundSources::new());
    let root = std::path::Path::new(project_root);
    let known = {
        let found = FOUND.lock().unwrap_or_else(PoisonError::into_inner);
        found.get(project_root, path).cloned()
    };
    if let Some(known) = known {
        let outranked = known.outranked_by.is_some_and(|file| {
            engine_fs::read_ahead::remembered(MESH_OUTRANKED, &file, || {
                engine_fs::virtual_fs::exists(&file).ok()
            })
            .unwrap_or(false)
        });
        if !outranked {
            return known.source.to_string();
        }
    }
    let file = resolve_asset_path(root, path);
    let Ok(canonical) = engine_fs::virtual_fs::canonicalize(&file) else {
        return missing_source(&file);
    };
    let source = canonical.to_string_lossy().into_owned();
    let of_project = root.join(path.replace('\\', "/"));
    // It was not there a moment ago: finding `file` asked.
    if file != of_project {
        engine_fs::read_ahead::remember(MESH_OUTRANKED, &of_project, false);
    }
    let found = FoundSource {
        source: source.as_str().into(),
        outranked_by: (file != of_project).then_some(of_project),
    };
    FOUND
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(project_root, path, found);
    source
}

/// The source of a mesh whose `file` is not there: the one it has once it is, so
/// that a file which arrives later (from a shared session, say) is loaded for
/// the objects that already name it. Its folder may be missing too.
fn missing_source(file: &std::path::Path) -> String {
    let known = file.ancestors().skip(1).find_map(|folder| {
        let mut source = engine_fs::virtual_fs::canonicalize(folder).ok()?;
        source.extend(file.strip_prefix(folder).ok()?.components());
        Some(source)
    });
    known
        .as_deref()
        .unwrap_or(file)
        .to_string_lossy()
        .into_owned()
}

/// The mesh files [`mesh_source`] found, for the project asked about last: one
/// entry per mesh its levels name.
struct FoundSources {
    project_root: String,
    by_path: Option<HashMap<String, FoundSource>>,
}

#[derive(Clone)]
struct FoundSource {
    source: Arc<str>,
    /// The file of the project that goes before this one, once it is there.
    outranked_by: Option<std::path::PathBuf>,
}

impl FoundSources {
    const fn new() -> Self {
        Self {
            project_root: String::new(),
            by_path: None,
        }
    }

    fn get(&self, project_root: &str, path: &str) -> Option<&FoundSource> {
        if self.project_root != project_root {
            return None;
        }
        self.by_path.as_ref()?.get(path)
    }

    fn insert(&mut self, project_root: &str, path: &str, found: FoundSource) {
        if self.project_root != project_root {
            self.project_root = project_root.to_owned();
            self.by_path = None;
        }
        self.by_path
            .get_or_insert_default()
            .insert(path.to_owned(), found);
    }
}

/// The source string of the mesh file at `abs`.
pub fn mesh_source_for_file(abs: &std::path::Path) -> String {
    engine_fs::virtual_fs::canonicalize(abs)
        .unwrap_or_else(|_| abs.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// The mesh kind's loader: runs on a SceneDB worker thread.
fn load_mesh_asset(source: &str) -> Result<AssetPayload, String> {
    let asset = AssetId::of(MESH_ASSET_KIND, source);
    let residency = mesh_asset_residency(asset)
        .ok_or_else(|| format!("mesh asset source is not declared: '{source}'"))?;
    let loaded = residency.get()?;
    Ok(loaded)
}

fn load_mesh_asset_data(source: &str) -> Result<LoadedMesh, String> {
    let path = std::path::Path::new(source);
    let (file, content_id) =
        open_mesh_asset(path).ok_or_else(|| format!("could not load mesh '{source}'"))?;
    tracing::info!(
        "StaticMeshComponent: loaded '{}' ({} vertices, {} indices, {} material sections)",
        source,
        file.vertices.len(),
        file.indices.len(),
        file.sections.len()
    );
    // The one copy of the geometry: from here on instances share it.
    let MeshAssetFile {
        vertices,
        indices,
        sections,
        material_slots,
        bounds,
        settings,
    } = file;
    let cooked = CookedGeometry {
        vertices,
        indices,
        sections,
        tiled_key: 0,
        fallback: None,
    };
    #[cfg(feature = "gpu")]
    let cooked = cook_to_draw(source, content_id, &settings, cooked);
    let CookedGeometry {
        vertices,
        indices,
        sections,
        tiled_key,
        fallback,
    } = cooked;
    // Instances take the asset's default when they are placed. Virtual geometry
    // shows the fallback, so the full geometry stays on the disk; one that turns
    // it off asks for it (`LoadedMesh::ready_to_upload`).
    let shows_full = fallback.is_none() || !settings.virtual_geometry;
    let loaded = LoadedMesh {
        fallback,
        vertices,
        indices,
        sections,
        material_slots,
        bounds_local: local_bounding_sphere_from_bounds(bounds),
        content_id,
        tiled_key,
        warmth: Warmth::default(),
    };
    if shows_full {
        loaded.read_geometry();
    }
    Ok(loaded)
}

/// A mesh file's geometry on its way into a [`LoadedMesh`].
struct CookedGeometry {
    vertices: SharedSlice<PackedVertex>,
    indices: SharedSlice<u32>,
    sections: Vec<MeshSection>,
    tiled_key: u128,
    fallback: Option<FallbackCut>,
}

/// What drawing (and picking) the mesh wants of its geometry: the
/// virtual-geometry fallback, the tiles, the ray index.
#[cfg(feature = "gpu")]
fn cook_to_draw(
    source: &str,
    content_id: u128,
    settings: &crate::mesh_cache::MeshAssetSettings,
    cooked: CookedGeometry,
) -> CookedGeometry {
    let CookedGeometry {
        mut vertices,
        mut indices,
        mut sections,
        ..
    } = cooked;
    let fallback = crate::virtual_geometry_host::load_fallback(
        std::path::Path::new(source),
        content_id,
        &sections,
        settings.vg_fallback_error,
    );
    // A large mesh is split into tiles that cull on their own (`mesh_tiles`). Not one that
    // culls another way (virtual geometry, impostors).
    let mut tiled_key = 0;
    if content_id != 0 && fallback.is_none() && !settings.virtual_geometry && !settings.impostor {
        let tiling = crate::mesh_tiling::TileSettings::project();
        if let Some(tiled) = crate::mesh_tiling::tile(&vertices, &indices, &sections, &tiling) {
            tiled_key = crate::mesh_tiling::tiled_key(content_id, &tiling);
            tracing::info!(
                "StaticMeshComponent: '{}' split into {} tiles",
                source,
                tiled.sections.len()
            );
            crate::mesh_tiling::register(
                tiled_key,
                crate::mesh_tiling::TileBounds {
                    spheres: tiled.spheres,
                    occlusion_test: tiling.occlusion_test,
                },
            );
            vertices = tiled.vertices.into();
            indices = tiled.indices.into();
            sections = tiled.sections;
        }
    }
    // The SceneDB asset loader runs this on an asset worker: make the ray index
    // here, so that the first viewport pick does not wait for it.
    if content_id != 0 {
        let key = if tiled_key != 0 {
            tiled_key
        } else {
            content_id
        };
        crate::mesh_spatial::prepare_mesh_bvh(
            std::path::Path::new(source),
            MeshGeometryKey(key),
            &vertices,
            &indices,
        );
    }
    CookedGeometry {
        vertices,
        indices,
        sections,
        tiled_key,
        fallback,
    }
}

/// How a [`StaticMeshComponent`] takes in its loaded (or failed) mesh.
fn bind_mesh_asset(component: &mut StaticMeshComponent, view: &AssetView) {
    if view.id != component.mesh {
        return;
    }
    let Some(mesh) = view.payload::<LoadedMesh>() else {
        tracing::warn!(
            "StaticMeshComponent: mesh '{}' is unavailable ({:?})",
            component.mesh_asset,
            view.state
        );
        clear_mesh_geometry(component);
        return;
    };
    bind_loaded_mesh(component, mesh, view.id, view.version);
}

/// Takes in the loaded `mesh` of the asset `id` (its `version` of it): what binding the
/// asset to a component in a world does, and what a component outside one is given
/// ([`StaticMeshComponent::for_loaded_mesh`]).
fn bind_loaded_mesh(
    component: &mut StaticMeshComponent,
    mesh: Arc<LoadedMesh>,
    id: AssetId,
    version: u64,
) {
    component.bounds_local = mesh.bounds_local;
    // The asset's geometry replaces whatever the instance showed (its
    // fallback included); the virtual-geometry host cuts a new one.
    component.full_geometry = None;
    component.laid_out_from = None;
    // Shared with every other instance of the asset: no vertex is copied.
    component.vertices = mesh.vertices.clone();
    component.indices = mesh.indices.clone();
    component.material_slots =
        reconcile_material_slots(&component.material_slots, &mesh.material_slots);
    apply_legacy_material_override(component);
    component.mesh_sections = mesh.sections.clone();
    component.material_slot_metadata = mesh.material_slots.clone();
    component.geometry_key = MeshGeometryKey(if mesh.tiled_key != 0 {
        mesh.tiled_key
    } else if mesh.content_id != 0 {
        mesh.content_id
    } else {
        // No content id from the file: this load of this asset.
        (id.0 ^ u128::from(version).rotate_left(64)).max(1)
    });
    crate::geometry_memory::name(component.geometry_key.0, component.mesh_asset.as_str());
    crate::geometry_memory::name(mesh.content_id, component.mesh_asset.as_str());
    #[cfg(feature = "gpu")]
    show_loaded_fallback(component, &mesh);
}

/// Shows the virtual-geometry fallback cut with the mesh, if the instance
/// draws virtual geometry.
#[cfg(feature = "gpu")]
fn show_loaded_fallback(component: &mut StaticMeshComponent, mesh: &Arc<LoadedMesh>) {
    // An instance that draws virtual geometry shows the fallback from the
    // start, so its full geometry is never uploaded. The virtual-geometry host
    // shows the full one again where a renderer cannot draw clusters.
    if let Some(cut) = &mesh.fallback {
        // One that draws the full geometry shows the fallback for the frames its
        // file takes to read; the host then shows the full one.
        if crate::virtual_geometry_host::wanted_content(component) == Some(mesh.content_id)
            || !mesh.ready_to_upload()
        {
            let key = MeshGeometryKey(mesh.content_id);
            let full = Arc::clone(mesh);
            component.show_fallback(&cut.geometry, |_| FullGeometry::Asset { key, mesh: full });
        }
    }
}

/// The "no mesh" geometry: what a component without a loadable mesh shows.
fn clear_mesh_geometry(component: &mut StaticMeshComponent) {
    component.bounds_local = [0.0, 0.0, 0.0, 0.5];
    component.vertices = SharedSlice::default();
    component.indices = SharedSlice::default();
    component.mesh_sections.clear();
    component.material_slot_metadata.clear();
    component.geometry_key = MeshGeometryKey::NONE;
    component.full_geometry = None;
    component.laid_out_from = None;
}

/// Points `component` at the mesh asset its `mesh_asset` names. The world
/// loads it off the write path and binds the geometry when it is ready; a
/// component naming no loadable mesh shows none.
fn attach_mesh_asset(component: &mut StaticMeshComponent) {
    let id = mesh_asset_id(&component.mesh_asset);
    if id.is_zero() && component.mesh_asset.generated_content_id().is_none() {
        clear_mesh_geometry(component);
    }
    component.mesh = id;
}

impl std::fmt::Display for MeshAssetPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for MeshAssetPath {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for MeshAssetPath {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// One component-level material choice corresponding to a mesh asset slot.
/// `source_material` is the material's place in the source, which finds a slot
/// without a name of its own again; it is not a GPU material index.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StaticMeshMaterialSlot {
    pub source_material: Option<u32>,
    pub name: String,
    #[serde(default)]
    pub material_asset: String,
    #[serde(default)]
    pub imported_surface: crate::mesh_cache::ImportedSurfaceMaterial,
    #[serde(default)]
    pub surface_override: Option<crate::mesh_cache::ImportedSurfaceMaterial>,
    /// The mesh asset's own default material for this slot (authored in the
    /// mesh viewer). Refreshed from the asset whenever it loads and never
    /// saved with the level; an empty `material_asset` inherits it.
    #[serde(skip)]
    pub mesh_default_material: String,
}

impl StaticMeshMaterialSlot {
    /// The material asset this slot draws with: its own assignment, else the
    /// mesh asset's default for the slot (empty: the imported surface).
    pub fn effective_material_asset(&self) -> &str {
        if self.material_asset.trim().is_empty() {
            &self.mesh_default_material
        } else {
            &self.material_asset
        }
    }
}

/// Temporary persistence adapter for levels authored with the deprecated
/// `MaterialOverrideComponent`. Scene loading migrates this into each mesh
/// slot and clears it before the component is saved again.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LegacyMaterialOverrideData {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive_color: [f32; 3],
    pub emissive_intensity: f32,
    pub alpha: f32,
}

impl LegacyMaterialOverrideData {
    pub fn into_surface(self) -> crate::mesh_cache::ImportedSurfaceMaterial {
        crate::mesh_cache::ImportedSurfaceMaterial {
            base_color: self.base_color,
            roughness: self.roughness,
            metallic: self.metallic,
            emissive: self.emissive_color,
            emissive_intensity: self.emissive_intensity,
            alpha: self.alpha,
            ..Default::default()
        }
    }
}

/// Editor-facing dynamic list of per-slot material assignments. Kept as one
/// reflected value so a custom property editor can render a named picker for
/// every imported slot instead of exposing an unhelpful raw vector editor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StaticMeshMaterialSlots {
    pub slots: Vec<StaticMeshMaterialSlot>,
}

// ── Reflection registration ───────────────────────────────────────────────────

fn serialize_mesh_asset_path_json(
    value: &MeshAssetPath,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    Ok(serde_json::json!(value.0))
}

fn deserialize_mesh_asset_path_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<MeshAssetPath> {
    value
        .as_str()
        .map(|s| MeshAssetPath(s.to_string()))
        .ok_or_else(|| ReflectError::TypeMismatch {
            expected: "MeshAssetPath",
            found: format!("{:?}", value),
        })
}

// ── MeshAssetPath property editor ─────────────────────────────────────────────

/// Engine primitives that are always offered, even in an empty project.
#[cfg(feature = "editor")]
const BUILTIN_MESHES: &[&str] = &[
    "meshes/primitives/SM_Cube.fbx",
    "meshes/primitives/SM_Sphere.fbx",
    "meshes/primitives/SM_Cylinder.fbx",
    "meshes/primitives/SM_Plane.fbx",
    "meshes/primitives/SM_Torus.fbx",
];

/// Property editor for [`MeshAssetPath`] — a searchable mesh-asset browser.
///
/// Owns its [`AssetPicker`](ui_common::asset_picker::AssetPicker) child
/// entity and the subscription that turns a pick into a write-back.
#[cfg(feature = "editor")]
pub struct MeshAssetEditor {
    label: String,
    id_prefix: String,
    prop_name: String,
    picker: gpui::Entity<ui_common::asset_picker::AssetPicker>,
    path: String,
    write_back: pulsar_reflection::PropertyWriteBack,
    _subs: Vec<gpui::Subscription>,
}

#[cfg(feature = "editor")]
impl MeshAssetEditor {
    fn new(
        args: &pulsar_reflection::PropertyEditorArgs<'_>,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> Self {
        use gpui::AppContext as _;
        use ui_common::asset_picker::{AssetPickedEvent, AssetPicker, AssetQuery};

        let path = args
            .current_value
            .downcast_ref::<MeshAssetPath>()
            .map(|p| p.0.clone())
            .unwrap_or_default();

        let project_root = engine_state::get_project_path().map(std::path::PathBuf::from);
        let queries = vec![
            AssetQuery::extension("mesh"),
            AssetQuery::extension("fbx"),
            AssetQuery::extension("gltf"),
            AssetQuery::extension("glb"),
            AssetQuery::extension("obj"),
        ];

        let picker = cx.new(|cx| {
            AssetPicker::new(
                path.clone(),
                BUILTIN_MESHES.iter().map(|s| s.to_string()).collect(),
                project_root,
                queries,
                window,
                cx,
            )
        });

        let subs = vec![cx.subscribe_in(
            &picker,
            window,
            |this: &mut Self, picker, _event: &AssetPickedEvent, window, cx| {
                let selected = picker.read(cx).selected_path().to_string();
                if this.path == selected {
                    return;
                }
                this.path = selected.clone();
                (this.write_back)(Box::new(MeshAssetPath(selected)), window, cx);
                cx.notify();
            },
        )];

        Self {
            label: args.display_name.to_string(),
            id_prefix: args.id_prefix.to_string(),
            prop_name: args.prop_name.to_string(),
            picker,
            path,
            write_back: args.write_back.clone(),
            _subs: subs,
        }
    }

    /// Accept a mesh assigned elsewhere — e.g. dropped straight onto the
    /// viewport, which writes `mesh_asset` without going through this row.
    fn set_value(&mut self, path: &MeshAssetPath, cx: &mut gpui::Context<Self>) {
        if self.path == path.0 {
            return;
        }
        self.path = path.0.clone();
        self.picker.update(cx, |picker, _| {
            picker.set_selected_path(path.0.clone());
        });
        cx.notify();
    }
}

#[cfg(feature = "editor")]
impl gpui::Render for MeshAssetEditor {
    fn render(
        &mut self,
        _window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        use gpui::prelude::*;
        use ui::button::{Button, ButtonVariants as _};
        use ui::{ActiveTheme, Sizable, h_flex};

        let display = if self.path.is_empty() {
            "No mesh selected".to_string()
        } else {
            std::path::Path::new(&self.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&self.path)
                .to_string()
        };

        let picker = self.picker.clone();

        h_flex()
            .w_full()
            .justify_between()
            .items_center()
            .gap_2()
            .py_1()
            .child(
                gpui::div()
                    .text_sm()
                    .text_color(cx.theme().muted_foreground)
                    .child(self.label.clone()),
            )
            .child(ui_common::asset_picker::AssetPicker::control(
                picker.clone(),
                format!("mesh-asset-picker-{}-{}", self.id_prefix, self.prop_name),
                gpui::Corner::BottomRight,
                Button::new(format!(
                    "mesh-asset-picker-btn-{}-{}",
                    self.id_prefix, self.prop_name
                ))
                .small()
                .ghost(),
                display,
            ))
    }
}

#[cfg(feature = "editor")]
fn mesh_asset_editor(
    args: &pulsar_reflection::PropertyEditorArgs<'_>,
    window: &mut gpui::Window,
    cx: &mut gpui::App,
) -> pulsar_reflection::BoundPropertyEditor {
    use gpui::AppContext as _;

    let entity = cx.new(|cx| MeshAssetEditor::new(args, window, cx));
    pulsar_reflection::BoundPropertyEditor::new(
        entity,
        |editor: &mut MeshAssetEditor, value: &MeshAssetPath, _window, cx| {
            editor.set_value(value, cx)
        },
    )
}

/// Register `MeshAssetPath` with the reflection system.
///
/// `structure = String` makes `type_info.is_string()` return `true`, so the
/// type round-trips through the JSON codec as a plain string; the mesh-browser
/// UI comes from the `editor` registration above.
#[cfg_attr(feature = "editor", pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_mesh_asset_path_json,
    deserialize_json_with = deserialize_mesh_asset_path_json,
    editor = mesh_asset_editor
))]
#[cfg_attr(not(feature = "editor"), pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_mesh_asset_path_json,
    deserialize_json_with = deserialize_mesh_asset_path_json
))]
type RegisteredMeshAssetPath = MeshAssetPath;

fn serialize_material_slots_json(
    value: &StaticMeshMaterialSlots,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|error| ReflectError::SerializationFailed(error.to_string()))
}

fn deserialize_material_slots_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<StaticMeshMaterialSlots> {
    serde_json::from_value(value)
        .map_err(|error| ReflectError::DeserializationFailed(error.to_string()))
}

#[cfg(feature = "editor")]
struct MaterialSlotPicker {
    entity: gpui::Entity<ui_common::asset_picker::AssetPicker>,
    _subscription: gpui::Subscription,
}

#[cfg(feature = "editor")]
struct StaticMeshMaterialSlotsEditor {
    label: String,
    id_prefix: String,
    prop_name: String,
    value: StaticMeshMaterialSlots,
    pickers: std::collections::HashMap<usize, MaterialSlotPicker>,
    write_back: pulsar_reflection::PropertyWriteBack,
    wake: ui_common::reflected_list::ListWake,
}

#[cfg(feature = "editor")]
impl StaticMeshMaterialSlotsEditor {
    fn changed(&self, cx: &mut gpui::Context<Self>) {
        cx.notify();
        let wake = self.wake.lock().ok().and_then(|wake| wake.clone());
        if let Some(wake) = wake {
            cx.defer(move |cx| wake(cx));
        }
    }

    fn picker_for(
        &mut self,
        index: usize,
        selected: &str,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> gpui::Entity<ui_common::asset_picker::AssetPicker> {
        use gpui::AppContext as _;
        use ui_common::asset_picker::{AssetPickedEvent, AssetPicker, AssetQuery};

        let entry = self.pickers.entry(index).or_insert_with(|| {
            let project_root = engine_state::get_project_path().map(std::path::PathBuf::from);
            let key = (self.value.slots[index].source_material, index);
            let editor = cx.weak_entity();
            let entity = cx.new(|cx| {
                AssetPicker::new(
                    selected,
                    Vec::new(),
                    project_root,
                    vec![
                        AssetQuery::extension("mat"),
                        AssetQuery::folder_marker(helio_mats::asset::SHADER_GRAPH_FILE),
                    ],
                    window,
                    cx,
                )
                .with_create_action(
                    move |window, cx| {
                        let _ = editor
                            .update(cx, |this, cx| this.create_material_asset(key, window, cx));
                    },
                    cx,
                )
            });
            let subscription = cx.subscribe_in(
                &entity,
                window,
                move |this, picker, _: &AssetPickedEvent, window, cx| {
                    let path = picker.read(cx).selected_path().to_owned();
                    this.set_slot_material(key, path, window, cx);
                },
            );
            MaterialSlotPicker {
                entity,
                _subscription: subscription,
            }
        });
        if entry.entity.read(cx).selected_path() != selected {
            entry
                .entity
                .update(cx, |picker, _| picker.set_selected_path(selected));
        }
        entry.entity.clone()
    }

    fn set_slot_material(
        &mut self,
        key: (Option<u32>, usize),
        path: String,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) {
        if let Some(slot) = self
            .value
            .slots
            .get_mut(key.1)
            .filter(|slot| slot.source_material == key.0)
        {
            if slot.material_asset == path {
                return;
            }
            slot.material_asset = path;
            (self.write_back)(Box::new(self.value.clone()), window, cx);
            self.changed(cx);
        }
    }

    fn create_material_asset(
        &mut self,
        key: (Option<u32>, usize),
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) {
        let Some(project_root) = engine_state::get_project_path().map(std::path::PathBuf::from)
        else {
            return;
        };
        let Some(slot) = self
            .value
            .slots
            .get(key.1)
            .filter(|slot| slot.source_material == key.0)
            .cloned()
        else {
            return;
        };
        let safe_name: String = slot
            .name
            .chars()
            .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
            .collect();
        let directory = project_root.join("materials");
        if let Err(error) = engine_fs::virtual_fs::create_dir_all(&directory) {
            tracing::warn!(%error, path = %directory.display(), "could not create materials directory");
            return;
        }
        let stem = if safe_name.trim_matches('_').is_empty() {
            format!("Material_{}", key.1 + 1)
        } else {
            safe_name
        };
        let (path, relative) = (0..)
            .map(|suffix| {
                let file_name = if suffix == 0 {
                    format!("{stem}.mat")
                } else {
                    format!("{stem}_{suffix}.mat")
                };
                (directory.join(&file_name), format!("materials/{file_name}"))
            })
            .find(|(path, _)| !engine_fs::virtual_fs::exists(path).unwrap_or(false))
            .expect("unbounded unique material filename search");
        let material = helio_mats::asset::SurfaceMaterialDocument::from(slot.imported_surface);
        let Ok(bytes) = serde_json::to_vec_pretty(&material) else {
            return;
        };
        if let Err(error) = engine_fs::virtual_fs::save_file(&path, &bytes) {
            tracing::warn!(%error, path = %path.display(), "could not write surface material asset");
            return;
        }
        self.set_slot_material(key, relative, window, cx);
    }

    fn set_value(&mut self, value: &StaticMeshMaterialSlots, cx: &mut gpui::Context<Self>) {
        if self.value == *value {
            return;
        }
        self.pickers.retain(|&index, _| {
            self.value
                .slots
                .get(index)
                .zip(value.slots.get(index))
                .is_some_and(|(old, new)| {
                    old.source_material == new.source_material && old.name == new.name
                })
        });
        self.value = value.clone();
        self.changed(cx);
    }

    fn render_slot(
        &mut self,
        index: usize,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> gpui::AnyElement {
        use gpui::prelude::*;
        use ui::Sizable as _;
        use ui::button::{Button, ButtonVariants as _};
        use ui_common::asset_picker::AssetPicker;

        let Some(slot) = self.value.slots.get(index) else {
            return gpui::div().into_any_element();
        };
        let name = if slot.name.is_empty() {
            format!("Material Slot {}", index + 1)
        } else {
            slot.name.clone()
        };
        let inherited = slot.material_asset.is_empty();
        let selected = if inherited {
            &slot.mesh_default_material
        } else {
            &slot.material_asset
        }
        .clone();
        let file_name = std::path::Path::new(&selected)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(&selected);
        let display = match (inherited, selected.is_empty()) {
            (true, true) => "Use imported material".to_owned(),
            (true, false) => format!("{file_name} (mesh default)"),
            _ => file_name.to_owned(),
        };
        let picker = self.picker_for(index, &selected, window, cx);
        let control = AssetPicker::control(
            picker,
            format!(
                "material-slot-picker-{}-{}-{index}",
                self.id_prefix, self.prop_name
            ),
            gpui::Corner::BottomRight,
            Button::new("select-material")
                .small()
                .compact()
                .ghost()
                .tooltip(display.clone()),
            display,
        );
        pulsar_reflection::prims::style::property_row(&name, control, cx)
    }
}

#[cfg(feature = "editor")]
impl gpui::Render for StaticMeshMaterialSlotsEditor {
    fn render(
        &mut self,
        _window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        use gpui::prelude::*;
        let control = self
            .value
            .slots
            .is_empty()
            .then_some("Select a mesh to load its material slots");
        pulsar_reflection::prims::style::property_row(
            &self.label,
            gpui::div().children(control),
            cx,
        )
    }
}

#[cfg(feature = "editor")]
struct MaterialSlotRows {
    editor: gpui::Entity<StaticMeshMaterialSlotsEditor>,
    wake: ui_common::reflected_list::ListWake,
}

#[cfg(feature = "editor")]
impl pulsar_reflection::VirtualRows for MaterialSlotRows {
    fn row_count(&self, cx: &gpui::App) -> usize {
        self.editor.read(cx).value.slots.len()
    }

    fn render_row(
        &self,
        index: usize,
        window: &mut gpui::Window,
        cx: &mut gpui::App,
    ) -> gpui::AnyElement {
        self.editor
            .update(cx, |editor, cx| editor.render_slot(index, window, cx))
    }

    fn on_change(&self, wake: std::sync::Arc<dyn Fn(&mut gpui::App) + Send + Sync>) {
        if let Ok(mut slot) = self.wake.lock() {
            *slot = Some(wake);
        }
    }
}

#[cfg(feature = "editor")]
fn material_slots_editor(
    args: &pulsar_reflection::PropertyEditorArgs<'_>,
    _window: &mut gpui::Window,
    cx: &mut gpui::App,
) -> pulsar_reflection::BoundPropertyEditor {
    use gpui::AppContext as _;
    let wake = ui_common::reflected_list::ListWake::default();
    let editor = cx.new(|_| StaticMeshMaterialSlotsEditor {
        label: args.display_name.to_owned(),
        id_prefix: args.id_prefix.to_owned(),
        prop_name: args.prop_name.to_owned(),
        value: args
            .current_value
            .downcast_ref::<StaticMeshMaterialSlots>()
            .cloned()
            .unwrap_or_default(),
        pickers: Default::default(),
        write_back: args.write_back.clone(),
        wake: wake.clone(),
    });
    pulsar_reflection::BoundPropertyEditor::new(
        editor.clone(),
        |editor, value: &StaticMeshMaterialSlots, _, cx| {
            editor.set_value(value, cx);
        },
    )
    .with_rows(std::sync::Arc::new(MaterialSlotRows { editor, wake }))
}

#[cfg_attr(feature = "editor", pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_material_slots_json,
    deserialize_json_with = deserialize_material_slots_json,
    editor = material_slots_editor
))]
#[cfg_attr(not(feature = "editor"), pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_material_slots_json,
    deserialize_json_with = deserialize_material_slots_json
))]
type RegisteredStaticMeshMaterialSlots = StaticMeshMaterialSlots;

// ── StaticMeshComponent ───────────────────────────────────────────────────────

/// Attaches a mesh asset to a scene object.
///
/// `scene_store` (Pulsar-Native#561 Phase D): opts this struct into
/// `#[gpu]`-mirrored fields via `#[engine_class]`'s delegation to
/// `pulsar_scenedb::SceneStore` -- see `vertices`/`indices` below, and
/// `decode_static_mesh_component`'s doc for how they get populated. A
/// `#[gpu] Vec<T>` field routes through SceneDB's variable-length codegen
/// path, which implies no `Copy`/`Pod` requirement on this struct (see
/// `engine_class_derive`'s `struct_has_gpu_vec_field` check) -- unlike
/// every OTHER `scene_store` struct so far, which are all plain fixed-size
/// `Pod` rows.
#[engine_class(
    category = "Rendering",
    clone,
    debug,
    serialize,
    deserialize,
    scene_store
)]
#[category("Cut Away", category_color = "#D98A3A")]
pub struct StaticMeshComponent {
    /// Relative asset path to the mesh file (e.g. "meshes/primitives/SM_Cube.fbx").
    ///
    /// Typed as [`MeshAssetPath`] so the property inspector renders a mesh-asset
    /// search browser instead of a plain text input.
    #[property]
    pub mesh_asset: MeshAssetPath,

    /// Material assets assigned to the imported mesh's named material slots.
    /// Empty assignments use the mesh's imported/default material.
    #[property]
    #[serde(default)]
    pub material_slots: StaticMeshMaterialSlots,

    /// One-load migration field; old levels store these surface values in a
    /// separate component record. Hydration fans them out over the imported
    /// slots, then clears this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_material_override: Option<LegacyMaterialOverrideData>,

    /// What may change about this mesh at runtime (Pulsar-Native#837). It
    /// sets the movable flag of the mesh's draw rows ([`super::StaticMeshDraw`])
    /// and the object's [`helio_component::components::object_movability`]; levels saved before it
    /// load as Static, which is how their rows were already flagged.
    #[property]
    #[serde(default)]
    pub movability: helio_component::components::ObjectMovability,

    /// Render this instance through virtual geometry (cluster LOD streaming)
    /// instead of the classic mesh path. Taken from the mesh asset's own
    /// setting when the component is placed for it or pointed at another
    /// mesh, then edited per instance. It sets the instance's
    /// `INSTANCE_FLAG_VIRTUAL_GEOMETRY` draw flag; the instance draws
    /// classically until the mesh's cluster data is built and resident, and
    /// whenever the project's virtual geometry mode is Off. Levels saved
    /// before it load with it off. Tuning (tier, error scale) is the owner's
    /// optional `VirtualGeometryComponent`.
    #[property]
    #[serde(default)]
    pub virtual_geometry: bool,

    /// Draw this mesh as an impostor where it is small on screen: a baked
    /// atlas of it from a set of views, marched per pixel. An asset-level
    /// default like [`Self::virtual_geometry`]. The atlas is baked once, in
    /// the background, and kept in the project's cache
    /// (`crate::impostor_host`); until it is resident the mesh draws its
    /// geometry. Rigid, opaque meshes only.
    #[property]
    #[serde(default)]
    pub impostor: bool,

    /// Foliage grows on this mesh: the level's foliage placement asks it
    /// where the ground is (a ray down through each blade's spot, answered
    /// against the meshes marked so and no others), so grass lands on a
    /// terrain mesh and never on the crowns or rocks over it. Needs a device
    /// with ray queries; off by default, so levels saved before it load
    /// unchanged.
    #[property]
    #[serde(default)]
    pub foliage_ground: bool,

    /// Decals paint this object. Off: a decal whose box reaches it leaves it as it is, for a
    /// surface with a look of its own (moss, a plant, glass) among surfaces that take them.
    #[property]
    #[serde(default = "yes")]
    pub receives_decals: bool,

    /// Cut away: this mesh's surface inside the box [`Self::cut_away_center`],
    /// [`Self::cut_away_size`] is not drawn, so a camera above sees into a
    /// ship or a house (Pulsar-Native#2464). Tick it on the meshes that can
    /// be cut, then move or clear the box from a script (`set_cut_away`,
    /// `clear_cut_away`): the box alone changes no draw batch. Shadows, ray
    /// traced effects and picking keep the whole mesh, and no cap closes the
    /// cut. While ticked the mesh draws classically (no virtual geometry, no
    /// impostor). Blended surfaces (glass) are not cut. Off by default, so
    /// levels saved before it load unchanged.
    #[property(category = "Cut Away")]
    #[serde(default)]
    pub cut_away: bool,

    /// Centre of the cut-away box, in the mesh's own space (the space of its
    /// vertices: before the object's position, rotation and scale).
    #[property(category = "Cut Away")]
    #[serde(default)]
    pub cut_away_center: [f32; 3],

    /// Full size of the cut-away box along the mesh's axes. A box with no size
    /// along some axis cuts nothing.
    #[property(category = "Cut Away")]
    #[serde(default)]
    pub cut_away_size: [f32; 3],

    /// The mesh asset `mesh_asset` names, as the world resolves it
    /// (SceneDB#84): set from `mesh_asset` when a value is decoded or
    /// `mesh_asset` is written, never authored or saved. The world loads it
    /// off the write path and binds its geometry into the fields below.
    #[serde(skip)]
    pub mesh: AssetId,

    /// Which loaded geometry `vertices`/`indices` hold, the id their GPU copy
    /// is interned under (see [`MeshGeometryKey`]). Set by the binding.
    #[serde(skip)]
    pub geometry_key: MeshGeometryKey,

    /// The mesh's actual vertex/index data -- not an indirect handle into a
    /// separate asset registry, the payload itself (per the governing rule:
    /// "it doesn't hold an int32 that points to the mesh, it holds the
    /// mesh"). Written by the mesh asset's binding when the world has loaded
    /// `mesh` -- never authored directly. Never round-tripped through JSON:
    /// mesh geometry lives in the asset file `mesh_asset` names, not
    /// duplicated into every saved scene.
    ///
    /// `content_id = "geometry_key"` (Pulsar-Native#632/#659): SceneDB routes
    /// this field's GPU allocation through its content-id-interned pool
    /// instead of one private allocation per entity -- ten components
    /// showing the same loaded mesh store the geometry ONCE, freed
    /// automatically when the last reference despawns/removes.
    /// `..._gpu_handle` accessors resolve to the shared range. `shared`
    /// (SceneDB#90): every scene on one device uses one pool, so scenes
    /// showing one mesh hold one copy between them.
    #[gpu(buffer = "builtin_mesh_vertex", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    ///
    /// Held shared (`Arc<[T]>`): the CPU copy is the loaded asset's own
    /// ([`LoadedMesh`]), an `Arc` clone per instance, as the GPU copy is one
    /// interned range per content id. SceneDB's derive reads the elements
    /// only when a content id first reaches the pool.
    pub vertices: SharedSlice<PackedVertex>,
    /// See [`Self::vertices`] -- same rules, the index half of the same
    /// upload, interned under the SAME `geometry_key` content id (a separate
    /// pool from `vertices`' own -- see `gpu::interned_pool`'s module doc
    /// on why sharing an id across two pools needs no coordination between
    /// them).
    #[gpu(buffer = "builtin_mesh_index", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub indices: SharedSlice<u32>,

    /// Names and source material indices discovered while loading the mesh.
    /// These are asset metadata, not authored per-instance overrides.
    #[serde(skip)]
    pub material_slot_metadata: Vec<MeshMaterialSlot>,

    /// Index ranges that route imported geometry to material slots.
    #[serde(skip)]
    pub mesh_sections: Vec<MeshSection>,

    /// Conservative local-space bounding sphere (xyz = center, w = radius),
    /// derived from the mesh asset's canonical AABB. Uploaded with the derived draw rows
    /// ([`super::StaticMeshDraw`]); the renderer's scene join transforms it
    /// by the owner's transform for culling. Not derived from
    /// `transform.scale` -- a thin mesh at scale 1.0 and a cube at scale 1.0
    /// have different real extents and must not collapse to the same bound.
    #[serde(skip)]
    pub bounds_local: [f32; 4],

    /// The mesh's full geometry while `vertices`/`indices`/`mesh_sections`
    /// hold its virtual-geometry fallback instead, `None` otherwise. The
    /// virtual-geometry host swaps the fallback in once it is cut, so the
    /// full geometry leaves the GPU (the interned ranges are freed with
    /// their last reference) and only the fallback stays for what draws
    /// classic geometry: the instance until its clusters are ready, shadows,
    /// rays. Turning `virtual_geometry` off shows the full geometry again
    /// from here; a binding of the mesh asset replaces both. Picking and the
    /// cluster build read the full geometry ([`Self::source_vertices`]).
    #[serde(skip)]
    pub full_geometry: Option<FullGeometry>,

    /// The mesh's own geometry while `vertices`/`indices` hold it with another
    /// lightmap layout ([`Self::lay_out`]).
    #[serde(skip)]
    pub laid_out_from: Option<LaidOutGeometry>,

    /// The shown fallback's [`MeshGeometry::surface_error`]; read it with
    /// [`Self::surface_error`].
    #[serde(skip)]
    pub fallback_error: f32,
}

fn yes() -> bool {
    true
}

impl Default for StaticMeshComponent {
    fn default() -> Self {
        Self {
            mesh_asset: Default::default(),
            material_slots: Default::default(),
            legacy_material_override: None,
            movability: Default::default(),
            virtual_geometry: false,
            impostor: false,
            foliage_ground: false,
            receives_decals: true,
            cut_away: false,
            cut_away_center: [0.0; 3],
            cut_away_size: [0.0; 3],
            mesh: Default::default(),
            geometry_key: Default::default(),
            vertices: Default::default(),
            indices: Default::default(),
            material_slot_metadata: Vec::new(),
            mesh_sections: Vec::new(),
            bounds_local: [0.0; 4],
            full_geometry: None,
            laid_out_from: None,
            fallback_error: 0.0,
        }
    }
}

impl StaticMeshComponent {
    /// How far the geometry `vertices`/`indices` hold may be off the mesh's
    /// surface, in the mesh's units: 0 unless the instance shows its fallback.
    pub fn surface_error(&self) -> f32 {
        if self.full_geometry.is_some() {
            self.fallback_error
        } else {
            0.0
        }
    }

    /// The content key of the mesh's full geometry: [`Self::geometry_key`],
    /// or while the instance shows its fallback, the full geometry's, and
    /// with another lightmap layout, the mesh's own. The identity of the
    /// mesh's virtual-geometry asset.
    pub fn source_key(&self) -> MeshGeometryKey {
        if let Some(full) = &self.full_geometry {
            return full.key();
        }
        self.laid_out_from
            .as_ref()
            .map_or(self.geometry_key, |own| own.key)
    }

    /// The mesh's full vertices (not the fallback's).
    pub fn source_vertices(&self) -> &[PackedVertex] {
        self.full_geometry
            .as_ref()
            .map_or(&self.vertices, FullGeometry::vertices)
    }

    /// The mesh's full indices (not the fallback's).
    pub fn source_indices(&self) -> &[u32] {
        self.full_geometry
            .as_ref()
            .map_or(&self.indices, FullGeometry::indices)
    }

    /// The mesh's full material sections (not the fallback's).
    pub fn source_sections(&self) -> &[MeshSection] {
        self.full_geometry
            .as_ref()
            .map_or(&self.mesh_sections, FullGeometry::sections)
    }

    /// [`Self::source_vertices`], shared rather than copied.
    pub fn source_shared_vertices(&self) -> SharedSlice<PackedVertex> {
        self.full_geometry
            .as_ref()
            .map_or_else(|| self.vertices.clone(), FullGeometry::shared_vertices)
    }

    /// [`Self::source_indices`], shared rather than copied.
    pub fn source_shared_indices(&self) -> SharedSlice<u32> {
        self.full_geometry
            .as_ref()
            .map_or_else(|| self.indices.clone(), FullGeometry::shared_indices)
    }

    /// Draw `laid_out`: the mesh's own geometry with another lightmap layout
    /// (UV1), the same triangles in the same order, so its sections and bounds
    /// stay. A binding of the mesh asset takes its own back.
    pub fn lay_out(&mut self, laid_out: &LaidOutGeometry) {
        #[cfg(feature = "gpu")]
        crate::mesh_tiling::share(self.source_key().0, laid_out.key.0);
        let own = self.show(laid_out.clone());
        self.laid_out_from.get_or_insert(own);
    }

    /// Show `geometry`, and give what showed.
    fn show(&mut self, geometry: LaidOutGeometry) -> LaidOutGeometry {
        LaidOutGeometry {
            key: std::mem::replace(&mut self.geometry_key, geometry.key),
            vertices: std::mem::replace(&mut self.vertices, geometry.vertices),
            indices: std::mem::replace(&mut self.indices, geometry.indices),
        }
    }

    /// Show `fallback` in place of the full geometry, keeping the full one in
    /// [`Self::full_geometry`] (`full` gives it the first time).
    pub fn show_fallback(
        &mut self,
        fallback: &MeshGeometry,
        full: impl FnOnce(&mut Self) -> FullGeometry,
    ) {
        if self.full_geometry.is_none() {
            if let Some(own) = self.laid_out_from.take() {
                self.show(own);
            }
            let kept = full(self);
            self.full_geometry = Some(kept);
        }
        self.vertices = fallback.vertices.clone();
        self.indices = fallback.indices.clone();
        self.mesh_sections = fallback.sections.clone();
        self.geometry_key = fallback.key;
        self.fallback_error = fallback.surface_error;
    }

    /// Show the full geometry again (a no-op unless the fallback shows).
    pub fn show_full_geometry(&mut self) {
        let Some(full) = self.full_geometry.take() else {
            return;
        };
        self.vertices = full.shared_vertices();
        self.indices = full.shared_indices();
        self.mesh_sections = full.sections().to_vec();
        self.geometry_key = full.key();
    }
}

/// The meshes' script methods.
#[pulsar_scenedb::component_methods]
impl StaticMeshComponent {
    /// Cut away this mesh's surface inside the box of `size` around `center`,
    /// both in the mesh's own space. Turns `cut_away` on, which moves the mesh
    /// to its own draw batch the first time: tick it in the level to avoid
    /// that on the first call.
    #[world_method(category = "Cut Away")]
    pub fn set_cut_away(
        world: &mut pulsar_scenedb::World,
        entity: pulsar_scenedb::Entity,
        center: [f32; 3],
        size: [f32; 3],
    ) -> Result<(), String> {
        let mut mesh = world
            .get_mut::<StaticMeshComponent>(entity)
            .ok_or("the object has no static mesh")?;
        mesh.cut_away = true;
        mesh.cut_away_center = center;
        mesh.cut_away_size = size;
        Ok(())
    }

    /// Draw the whole mesh again: the cut-away box gets no size.
    #[world_method(category = "Cut Away")]
    pub fn clear_cut_away(
        world: &mut pulsar_scenedb::World,
        entity: pulsar_scenedb::Entity,
    ) -> Result<(), String> {
        let mut mesh = world
            .get_mut::<StaticMeshComponent>(entity)
            .ok_or("the object has no static mesh")?;
        mesh.cut_away_size = [0.0; 3];
        Ok(())
    }
}

#[register_scene_props_applier]
impl ScenePropsProjector for StaticMeshComponent {
    const CLASS_NAME: &'static str = "StaticMeshComponent";

    /// Clears the keys this class's values once occupied in an object's
    /// props (the level-file migration); the values live in the component.
    fn apply_scene_props(props: &mut HashMap<String, Value>, _component_data: Option<&Value>) {
        props.remove("mesh_asset");
    }
}

/// The slots of the mesh as loaded, each with what `existing` assigned to it: a
/// slot is the same one as on a reimport (`previous_slot`). Doing it again
/// changes nothing, for a mesh is bound to a component more than once.
fn reconcile_material_slots(
    existing: &StaticMeshMaterialSlots,
    asset_slots: &[MeshMaterialSlot],
) -> StaticMeshMaterialSlots {
    let slots = asset_slots
        .iter()
        .enumerate()
        .map(|(index, source)| {
            let name = if source.name.is_empty() {
                format!("Material Slot {}", index + 1)
            } else {
                source.name.clone()
            };
            let previous = crate::mesh_cache::previous_slot(
                &existing.slots,
                source.source_material,
                &name,
                |slot| (slot.source_material, &slot.name),
            );
            StaticMeshMaterialSlot {
                source_material: source.source_material,
                name,
                material_asset: previous
                    .map(|slot| slot.material_asset.clone())
                    .unwrap_or_default(),
                imported_surface: source.surface,
                surface_override: previous.and_then(|slot| slot.surface_override),
                mesh_default_material: source.material_asset.clone(),
            }
        })
        .collect();
    StaticMeshMaterialSlots { slots }
}

fn apply_legacy_material_override(component: &mut StaticMeshComponent) {
    let Some(legacy) = component.legacy_material_override.take() else {
        return;
    };
    let surface = legacy.into_surface();
    for slot in &mut component.material_slots.slots {
        slot.surface_override = Some(surface);
    }
}

impl StaticMeshComponent {
    /// What this component shows on each slot of its mesh, whose slots are
    /// `mesh`: for a reader that binds no mesh.
    pub fn slots_over(&self, mesh: &[MeshMaterialSlot]) -> Vec<StaticMeshMaterialSlot> {
        let mut slots = reconcile_material_slots(&self.material_slots, mesh).slots;
        if let Some(legacy) = self.legacy_material_override.clone() {
            let surface = legacy.into_surface();
            for slot in &mut slots {
                slot.surface_override = Some(surface);
            }
        }
        slots
    }

    /// The material slots that binding the mesh `loaded` shows gives this one.
    /// Nothing changes while `loaded` has no mesh yet.
    pub(crate) fn take_slots_as_loaded(&mut self, loaded: &Self) {
        if loaded.material_slot_metadata.is_empty() {
            return;
        }
        self.material_slots =
            reconcile_material_slots(&self.material_slots, &loaded.material_slot_metadata);
        apply_legacy_material_override(self);
    }

    /// A component showing the mesh asset at the project-relative `path`, as
    /// decoding `{"mesh_asset": path}` would give. Its geometry is bound once
    /// it is in a world and the world has loaded the mesh.
    /// Its asset-level settings (virtual geometry) are taken from the mesh
    /// file now, as when the mesh is placed in a level.
    pub fn for_mesh_asset(path: &str) -> Self {
        let mut component = Self {
            mesh_asset: MeshAssetPath::new(path),
            ..Default::default()
        };
        attach_mesh_asset(&mut component);
        seed_from_asset_settings(&mut component);
        component
    }

    /// A component no object places, for the asset at the project-relative `path` with
    /// `materials` (the JSON of its `material_slots`; empty: the mesh's own): what a world holds
    /// for an owner that draws the mesh without an object (stored foliage), so the mesh and its
    /// materials are bound and resident in the shared pools while it is drawn by that owner.
    /// Neither an impostor nor virtual geometry: it is never drawn itself.
    pub fn unplaced(path: &str, materials: &str) -> Self {
        let mut component = Self {
            mesh_asset: MeshAssetPath::new(path),
            impostor: false,
            virtual_geometry: false,
            ..Default::default()
        };
        if !matches!(materials.trim(), "" | "null") {
            match serde_json::from_str(materials) {
                Ok(slots) => component.material_slots = slots,
                Err(error) => {
                    tracing::warn!("the material slots of '{path}' do not parse: {error}");
                }
            }
        }
        component.mesh = mesh_asset_id(&component.mesh_asset);
        component
    }

    /// A component outside any world showing the loaded `mesh` of the asset at `path` with
    /// `materials` ([`Self::unplaced`]) and an impostor asked for: what an owner with no mesh
    /// object is keyed and baked from. Bound as a world binds the asset, so it has the key an
    /// object of that mesh and materials has. Never drawn.
    pub fn for_loaded_mesh(path: &str, materials: &str, mesh: Arc<LoadedMesh>) -> Self {
        let mut component = Self::unplaced(path, materials);
        component.impostor = true;
        let id = component.mesh;
        bind_loaded_mesh(&mut component, mesh, id, 0);
        component
    }
}

/// The asset-level defaults of the mesh `mesh_asset` names (a header and
/// metadata read, never the geometry). Defaults for no mesh, a generated
/// mesh, or no project.
pub fn mesh_asset_settings(mesh_asset: &MeshAssetPath) -> crate::mesh_cache::MeshAssetSettings {
    let path = mesh_asset.as_str().trim();
    if path.is_empty() || mesh_asset.generated_content_id().is_some() {
        return Default::default();
    }
    let Some(project_root) = engine_state::get_project_path() else {
        return Default::default();
    };
    crate::mesh_cache::read_asset_settings(std::path::Path::new(&mesh_source(&project_root, path)))
}

/// Take the per-instance properties the mesh asset provides defaults for.
/// Done when the component is placed for a mesh or pointed at another one,
/// never when a saved component loads (its own values win).
fn seed_from_asset_settings(component: &mut StaticMeshComponent) {
    let settings = mesh_asset_settings(&component.mesh_asset);
    component.virtual_geometry = settings.virtual_geometry;
    component.impostor = settings.impostor;
}

/// `StaticMeshComponent`'s JSON boundary decoder (Pulsar-Native#561 Phase
/// D). The serialized form references its mesh by `mesh_asset`; decoding
/// points the value at that mesh asset, which the world loads and binds
/// (SceneDB#84). Nothing is read from disk here.
pub(crate) fn decode_static_mesh_component(
    data: &serde_json::Value,
) -> Result<StaticMeshComponent, String> {
    let mut component: StaticMeshComponent = pulsar_world_registry::decode_json(data)?;
    attach_mesh_asset(&mut component);
    Ok(component)
}

/// The static mesh a saved component places, for preparing what its own
/// settings ask for: `None` unless `placed` is a `StaticMeshComponent` that
/// `wants` something and draws a `.mesh` file of the open project. Other
/// meshes keep what is derived from them outside what ships, as for
/// preparation by asset.
#[cfg(feature = "prepare")]
pub(crate) fn placed_static_mesh(
    placed: &asset_preparation::Placed,
    wants: fn(&StaticMeshComponent) -> bool,
) -> Result<Option<StaticMeshComponent>, String> {
    if placed.class_name != "StaticMeshComponent" {
        return Ok(None);
    }
    let component = decode_static_mesh_component(&placed.data)?;
    let path = component.mesh_asset.as_str().trim();
    if !wants(&component)
        || path.is_empty()
        || component.mesh_asset.generated_content_id().is_some()
    {
        return Ok(None);
    }
    let root = engine_state::get_project_path().ok_or("no project is open")?;
    let file = std::path::PathBuf::from(mesh_source(&root, path));
    // A missing file is the cook's unresolved asset to report.
    let ships = file.extension().and_then(|e| e.to_str()) == Some("mesh")
        && engine_fs::virtual_fs::is_file(&file);
    Ok(ships.then_some(component))
}

/// `property_written` hook: a reflected write that changed `mesh_asset`
/// (the properties panel's mesh picker, a script) points the component at
/// the newly named mesh asset, which the world loads and binds, and takes
/// that asset's defaults (virtual geometry). A whole-value write (`None`)
/// rebinds but keeps the value's own settings. Turning `virtual_geometry`
/// off shows the full geometry again at once, from the copy kept while the
/// fallback showed (only its GPU residency changes). Writes to any other
/// property change nothing here.
fn static_mesh_property_written(component: &mut StaticMeshComponent, property: Option<&str>) {
    match property {
        None => attach_mesh_asset(component),
        Some("mesh_asset") => {
            attach_mesh_asset(component);
            seed_from_asset_settings(component);
        }
        Some("virtual_geometry") if !component.virtual_geometry => {
            component.show_full_geometry();
        }
        _ => {}
    }
}

/// Derive the legacy GPU sphere from the mesh asset's authoritative AABB.
/// PMSH v5 stores this metadata; older formats have the same AABB derived
/// once by `decode_asset`, so hydration never rescans the vertex payload.
pub(crate) fn local_bounding_sphere_from_bounds(bounds: crate::mesh_cache::MeshLocalBounds) -> [f32; 4] {
    if bounds.is_empty || !bounds.is_valid() {
        return [0.0, 0.0, 0.0, 0.5];
    }
    let center = [
        (bounds.min[0] + bounds.max[0]) * 0.5,
        (bounds.min[1] + bounds.max[1]) * 0.5,
        (bounds.min[2] + bounds.max[2]) * 0.5,
    ];
    let extent = [
        bounds.max[0] - center[0],
        bounds.max[1] - center[1],
        bounds.max[2] - center[2],
    ];
    let radius = extent[0].hypot(extent[1]).hypot(extent[2]);
    [center[0], center[1], center[2], radius.max(0.001)]
}

// Phase B4 (Pulsar-Native#555): the first component migrated onto
// pulsar_world_registry's World bridge.
#[world_component(
    decode = decode_static_mesh_component,
    property_written = static_mesh_property_written
)]
impl StaticMeshComponent {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unnamed_slot_keeps_its_material_when_the_mesh_is_bound_again() {
        // What a `.mesh` of version 1 or 2 has: one slot, no name, no source.
        let of_mesh = [MeshMaterialSlot::default()];
        let mut assigned = reconcile_material_slots(&Default::default(), &of_mesh);
        assert_eq!(assigned.slots[0].name, "Material Slot 1");
        let limestone = crate::mesh_cache::ImportedSurfaceMaterial {
            roughness: 0.9,
            ..Default::default()
        };
        assigned.slots[0].surface_override = Some(limestone);
        assigned.slots[0].material_asset = "materials/limestone.mat".into();
        assert_eq!(reconcile_material_slots(&assigned, &of_mesh), assigned);
    }

    /// For streaming: what binding did to the one in the world is done to the
    /// level's, and what play assigned still differs.
    #[test]
    fn a_level_without_slots_is_what_loading_makes_of_it() {
        let slots_of = |component: &StaticMeshComponent| component.material_slots.clone();
        let level = StaticMeshComponent::default();
        let mut loaded = StaticMeshComponent::default();
        let same = |level: &StaticMeshComponent, loaded: &StaticMeshComponent| {
            let mut level = level.clone();
            level.take_slots_as_loaded(loaded);
            slots_of(&level) == slots_of(loaded)
        };
        assert!(same(&level, &loaded), "nothing is loaded yet");
        loaded.material_slot_metadata = vec![MeshMaterialSlot::default()];
        loaded.take_slots_as_loaded(&loaded.clone());
        assert_eq!(loaded.material_slots.slots.len(), 1);
        assert!(same(&level, &loaded));
        loaded.material_slots.slots[0].material_asset = "materials/limestone.mat".into();
        assert!(!same(&level, &loaded), "play gave it a material");
    }

    #[cfg(unix)]
    #[test]
    fn a_missing_mesh_of_a_linked_project_is_named_as_it_will_be() {
        let real = tempfile::tempdir().unwrap();
        let links = tempfile::tempdir().unwrap();
        let project = links.path().join("project");
        std::os::unix::fs::symlink(real.path(), &project).unwrap();
        let missing = mesh_source(project.to_str().unwrap(), "meshes/late.mesh");
        let file = real.path().join("meshes/late.mesh");
        engine_fs::virtual_fs::create_dir_all(file.parent().unwrap()).unwrap();
        engine_fs::virtual_fs::write_file(&file, b"mesh").unwrap();
        assert_eq!(missing, mesh_source_for_file(&file));
    }

    #[test]
    fn a_mesh_file_is_found_again_and_a_file_of_the_project_goes_first() {
        let project = tempfile::tempdir().unwrap();
        let root = project.path().to_str().unwrap();
        let own = |path: &str| {
            let file = project.path().join(path);
            engine_fs::virtual_fs::create_dir_all(file.parent().unwrap()).unwrap();
            engine_fs::virtual_fs::write_file(&file, b"mesh").unwrap();
            mesh_source_for_file(&file)
        };

        // Not there yet, nor its folder: nothing is remembered, and it is named
        // as it will be, which is how what waits for it hears of it.
        let missing = mesh_source(root, "meshes/a.mesh");
        let a = own("meshes/a.mesh");
        assert_eq!(missing, a);
        for _ in 0..2 {
            assert_eq!(mesh_source(root, "meshes/a.mesh"), a);
        }

        // The engine's own, until the project has one of that name.
        let cube = "meshes/primitives/SM_Cube.fbx";
        let engines = mesh_source(root, cube);
        assert!(!engines.starts_with(&mesh_source_for_file(project.path())));
        assert_eq!(mesh_source(root, cube), engines);
        let projects = own(cube);
        for _ in 0..2 {
            assert_eq!(mesh_source(root, cube), projects);
        }

        // Another project, another file.
        let other = tempfile::tempdir().unwrap();
        assert_eq!(mesh_source(other.path().to_str().unwrap(), cube), engines);
    }
}

#[cfg(test)]
mod warmth_tests {
    use super::*;

    #[test]
    fn a_dead_read_is_given_up_and_not_started_again() {
        let mesh = Arc::new(LoadedMesh {
            vertices: vec![PackedVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            sections: Vec::new(),
            material_slots: Vec::new(),
            bounds_local: [0.0; 4],
            content_id: 1,
            tiled_key: 0,
            fallback: None,
            warmth: Warmth::default(),
        });
        let state = &mesh.warmth.0;
        state.store(Warmth::READING, Ordering::Release);
        drop(Read(Arc::clone(&mesh)));
        assert!(mesh.read_failed());

        // A read that got through is left as read.
        state.store(Warmth::READING, Ordering::Release);
        let read = Read(Arc::clone(&mesh));
        read.0.read_geometry();
        drop(read);
        assert!(!mesh.read_failed());
    }
}
