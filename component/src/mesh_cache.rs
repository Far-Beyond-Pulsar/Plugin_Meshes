//! Engine-native baked mesh assets (issues #391 / #409).
//!
//! Model import happens **at copy time**: a dropped source model
//! (fbx/obj/gltf/usd) is converted with the chosen import options into an
//! engine-native `.mesh` asset written into the project. **The source file
//! itself is not brought into the project** — only the native asset. Components
//! reference the `.mesh` asset and [`crate::mesh_files::load_mesh_upload`] loads
//! it directly, with no per-load conversion or import options.
//!
//! Format (`PMSH`): a small header (magic + version + vertex/index counts)
//! followed by the bytemuck-packed [`PackedVertex`] and `u32` index arrays.
//!
//! The v3 format also stores mesh sections and imported scalar PBR material
//! values. Source texture payloads are still not copied into native assets.
//!
//! v4 adds an optional length-delimited VG chunk after the metadata. v5 adds
//! validated local-space bounds in the header before geometry; neither changes
//! the source-geometry content id or discards the classic mesh.
//!
//! # v2: content-id provenance (Pulsar-Native#632/#658)
//!
//! v2 appends a 16-byte `content_id: u128` to the header — the xxh3-128
//! hash of the decoded vertex+index bytes, computed once at import time
//! (see [`content_id_for_bytes`]) and stored so every later load reads it
//! directly instead of re-hashing. This is what
//! [`crate::components::static_mesh_component::MeshAssetPath::content_id`]
//! feeds into SceneDB's `ContentAddressed`/interned-var-len mechanism —
//! `helio-component` and `pulsar_scenedb` both stay opaque to what the id
//! MEANS; it's just a stable identity two components can compare.
//!
//! v1 files (no id in the header) decode fine — [`decode`] computes the
//! same hash on the fly and [`crate::mesh_files::load_mesh_upload`]
//! opportunistically rewrites the file as the current format (v5) so the NEXT
//! load reads the content id and local bounds directly. A failed rewrite (read-only project
//! dir, etc.) never fails the load itself; the in-memory id from that one
//! call is still correct, just not persisted.

#[cfg(feature = "gpu")]
mod model_import;
#[cfg(feature = "gpu")]
pub use model_import::*;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use helio_mesh_api::{MeshUpload, PackedVertex};
const MAGIC: &[u8; 4] = b"PMSH";
/// Current WRITE version — every fresh `encode` call produces this.
const VERSION: u32 = 2;
/// Version 3 adds JSON-encoded section/material-slot metadata after the
/// geometry payload. The geometry content id deliberately remains based on
/// vertex/index bytes so identical geometry can still share GPU allocations
/// even when its material assignment differs.
const VERSION_WITH_SECTIONS: u32 = 3;
/// Version 4 adds an optional, length-delimited baked virtual-geometry image
/// after the original geometry and metadata. Geometry identity remains based
/// only on the classic vertex/index bytes, so adding VG is non-destructive.
const VERSION_WITH_VGEO: u32 = 4;
/// Version 5 adds the authoritative local-space AABB after the v4 lengths.
const VERSION_WITH_BOUNDS: u32 = 5;
const HEADER: usize = 4 + 4 + 8 + 8; // magic + version + vertex_count + index_count
/// v2 only: `HEADER` bytes plus a trailing 16-byte `content_id: u128`,
/// BEFORE the vertex/index payload (so a v1 reader that somehow ignored the
/// version check would still fail the length check rather than misread
/// content-id bytes as geometry).
const HEADER_V2: usize = HEADER + 16;
const HEADER_V3: usize = HEADER_V2 + 8; // metadata byte length
const HEADER_V4: usize = HEADER_V3 + 8; // embedded vgeo byte length
const BOUNDS_BYTES: usize = 1 + 6 * 4; // empty flag, min xyz, max xyz
const HEADER_V5: usize = HEADER_V4 + BOUNDS_BYTES;

/// One imported material slot on a static mesh asset. `source_material` is
/// the material index assigned by the source format (for example FBX); the
/// authored component may override that slot with a project material asset.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MeshMaterialSlot {
    pub source_material: Option<u32>,
    pub name: String,
    #[serde(default)]
    pub surface: ImportedSurfaceMaterial,
    /// Default material assigned to this slot on the asset itself (a `.mat`
    /// file or shader-graph folder, project-relative). Placed
    /// `StaticMeshComponent`s inherit it for every slot they do not
    /// override; empty means "use the imported surface". Authored in the
    /// mesh viewer via [`set_default_materials`].
    #[serde(default)]
    pub material_asset: String,
}

/// FBX/OBJ/glTF scalar material data retained by native mesh imports: the
/// materials' surface values. Texture payloads remain separate assets; these
/// values provide a deterministic PBR surface when a slot has no authored
/// material assignment.
pub use helio_mats::asset::SurfaceValues as ImportedSurfaceMaterial;

/// An indexed section in the mesh's shared index buffer. Its `material_slot`
/// selects the matching entry in [`MeshAssetUpload::material_slots`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MeshSection {
    pub first_index: u32,
    pub index_count: u32,
    pub material_slot: u32,
}

/// Full static-mesh payload used by import, hydration, and rendering.
#[derive(Debug, Clone)]
pub struct MeshAssetUpload {
    pub geometry: MeshUpload,
    pub sections: Vec<MeshSection>,
    pub material_slots: Vec<MeshMaterialSlot>,
    /// Authoritative local-space bounds. Imports derive this from final geometry;
    /// legacy files derive it once during decode.
    pub bounds: MeshLocalBounds,
    /// Asset-level defaults a placed mesh is seeded from.
    pub settings: MeshAssetSettings,
}

/// Defaults authored on the mesh asset itself (in the mesh viewer, through
/// [`set_asset_settings`]). `virtual_geometry` is a default: a
/// `StaticMeshComponent` takes it when it is
/// spawned for the asset or pointed at it; after that it is the instance's
/// own property, edited per instance. `vg_fallback_error` stays the asset's:
/// the virtual-geometry host cuts the mesh's fallback with it.
///
/// Stored as the third element of the v3+ metadata. Files written before it
/// existed have none, and read as [`MeshAssetSettings::default`].
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MeshAssetSettings {
    /// Whether instances of this mesh render through virtual geometry.
    #[serde(default)]
    pub virtual_geometry: bool,
    /// Whether instances of this mesh draw as impostors where they are small
    /// on screen.
    #[serde(default)]
    pub impostor: bool,
    /// Error bound of the mesh's virtual-geometry fallback (the classic
    /// stand-in kept on the GPU while its full geometry is released), as a
    /// fraction of its bounding radius; `None` takes the project's
    /// (`project.virtual_geometry.fallback_relative_error`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vg_fallback_error: Option<f32>,
}

/// A validated local-space axis-aligned bound. Empty geometry is represented
/// explicitly and has no meaningful min/max values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshLocalBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub is_empty: bool,
}

/// The fewest triangles an import turns virtual geometry on for: one full
/// simplification group. A mesh within one group has its detail chosen as a
/// whole, so clusters would add their cost and choose nothing.
const VG_IMPORT_MIN_TRIANGLES: usize =
    (helio_vg_format::CLUSTER_MAX_TRIS * helio_vg_format::GROUP_MAX_CLUSTERS_LARGE) as usize;

/// Whether virtual geometry may draw `surface`: a blended one never can.
pub(crate) fn vg_can_draw(surface: &ImportedSurfaceMaterial) -> bool {
    surface.alpha >= 0.999
}

impl MeshAssetSettings {
    /// What a mesh imported for the first time starts with: virtual geometry
    /// on where it can draw every slot and has detail to choose from.
    fn for_import(asset: &MeshAssetUpload) -> Self {
        Self {
            virtual_geometry: asset.geometry.indices.len() / 3 >= VG_IMPORT_MIN_TRIANGLES
                && asset.material_slots.iter().all(|slot| vg_can_draw(&slot.surface)),
            ..Self::default()
        }
    }
}

impl MeshLocalBounds {
    pub const EMPTY: Self = Self {
        min: [0.0; 3],
        max: [0.0; 3],
        is_empty: true,
    };

    pub fn from_geometry(geometry: &MeshUpload) -> Option<Self> {
        Self::EMPTY.with(geometry.vertices.iter().map(|vertex| vertex.position))
    }

    /// These bounds grown to hold `positions`; `None` when one is not finite.
    fn with(self, positions: impl Iterator<Item = [f32; 3]>) -> Option<Self> {
        let mut bounds = self;
        for p in positions {
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            if bounds.is_empty {
                bounds = Self {
                    min: p,
                    max: p,
                    is_empty: false,
                };
            } else {
                for axis in 0..3 {
                    bounds.min[axis] = bounds.min[axis].min(p[axis]);
                    bounds.max[axis] = bounds.max[axis].max(p[axis]);
                }
            }
        }
        Some(bounds)
    }

    pub fn is_valid(self) -> bool {
        (self.is_empty && self.min == [0.0; 3] && self.max == [0.0; 3])
            || (!self.is_empty
                && self
                    .min
                    .iter()
                    .chain(self.max.iter())
                    .all(|v| v.is_finite())
                && (0..3).all(|i| self.min[i] <= self.max[i]))
    }
}

impl Default for MeshAssetUpload {
    fn default() -> Self {
        Self {
            geometry: MeshUpload {
                vertices: Vec::new(),
                indices: Vec::new(),
            },
            sections: Vec::new(),
            material_slots: Vec::new(),
            bounds: MeshLocalBounds::EMPTY,
            settings: MeshAssetSettings::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Engine-native import-schema types (bridge from solid_rs::configurator).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Conversion from solid_rs schema types
// ---------------------------------------------------------------------------

/// Path → content id memoization, canonical-path-keyed so two different
/// spellings of the SAME file (`a.png` vs `A/../a.png`, a hardlink/second
/// copy resolving through a symlink, etc.) converge on one cache entry and
/// therefore one id (Pulsar-Native#661's path-aliasing test). Value is
/// `(mtime, len, id)`: a stale entry (file's current mtime/len disagree
/// with what's cached) is treated as a miss, so an edited file mints a new
/// id on its next resolve rather than serving a stale one forever.
static CONTENT_ID_CACHE: std::sync::OnceLock<
    std::sync::Mutex<HashMap<PathBuf, (u128, u64, u128)>>,
> = std::sync::OnceLock::new();
const MAX_CONTENT_ID_CACHE_ENTRIES: usize = 4096;

fn content_id_cache() -> &'static std::sync::Mutex<HashMap<PathBuf, (u128, u64, u128)>> {
    CONTENT_ID_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Resolve a stable content id for the mesh asset at `abs_path` (an
/// already-resolved absolute path — see `subsystems::resolve_asset_path`).
///
/// - A native `.mesh` file: reads the id straight out of its v2 header (a
///   `HEADER_V2`-byte read, not a full geometry decode) when present; a v1
///   file with no stored id falls through to the memoization path below
///   (it'll be upgraded to v3 on the next load,
///   see that fn's doc, but this call itself doesn't write anything).
/// - Anything else (a v1 file with nothing to read yet, or a non-native
///   source path pre-import): canonicalizes `abs_path` (this is what makes
///   two spellings of the same file converge — symlinks and `..` segments
///   both resolve here) and checks the mtime/len-validated memoization
///   cache; on a miss/staleness, hashes the file's raw bytes once
///   (xxh3-128) and caches the result.
///
/// `None` only if `abs_path` can't be read/canonicalized at all (a
/// dangling reference) — mirrors `MeshAssetPath::content_id`'s own
/// `HandleId::ZERO`-on-failure convention at its call site.
pub fn content_id_for_path(abs_path: &Path) -> Option<u128> {
    if abs_path.extension().and_then(|e| e.to_str()) == Some("mesh") {
        if let Ok(bytes) = engine_fs::virtual_fs::read_file(abs_path) {
            if bytes.len() >= HEADER_V2 && &bytes[0..4] == MAGIC {
                if let Ok(version) = bytes[4..8].try_into().map(u32::from_le_bytes) {
                    if version == VERSION
                        || version == VERSION_WITH_SECTIONS
                        || version == VERSION_WITH_VGEO
                        || version == VERSION_WITH_BOUNDS
                    {
                        if let Ok(id_bytes) = bytes[HEADER..HEADER_V2].try_into() {
                            return Some(u128::from_le_bytes(id_bytes));
                        }
                    }
                }
            }
        }
    }

    let canonical = engine_fs::virtual_fs::canonicalize(abs_path).ok()?;
    let meta = engine_fs::virtual_fs::metadata(&canonical).ok()?;
    let mtime = meta.modified_nanos()?;
    let len = meta.size;

    {
        let cache = content_id_cache()
            .lock()
            .expect("content id cache mutex poisoned");
        if let Some(&(cached_mtime, cached_len, id)) = cache.get(&canonical) {
            if cached_mtime == mtime && cached_len == len {
                return Some(id);
            }
        }
    }

    let bytes = engine_fs::virtual_fs::read_file(&canonical).ok()?;
    let id = twox_hash::XxHash3_128::oneshot(&bytes);
    let mut cache = content_id_cache()
        .lock()
        .expect("content id cache mutex poisoned");
    cache.insert(canonical, (mtime, len, id));
    while cache.len() > MAX_CONTENT_ID_CACHE_ENTRIES {
        if let Some(oldest) = cache.keys().next().cloned() {
            cache.remove(&oldest);
        } else {
            break;
        }
    }
    Some(id)
}

/// Primes the memoization cache directly from an id [`decode`] already
/// computed (or read) during a hydrate-time load — so the write-path's
/// later [`content_id_for_path`] call (from
/// `MeshAssetPath::content_id`, driven by SceneDB's derive-generated GPU
/// mirror dispatch) is a warm cache hit, not a second cold hash of the same
/// file. A no-op if `abs_path` can't be canonicalized or stat'd (matches
/// [`content_id_for_path`]'s own silent-`None` tolerance — priming is an
/// optimization, never load-bearing for correctness).
pub fn prime_content_id_cache(abs_path: &Path, id: u128) {
    let Ok(canonical) = engine_fs::virtual_fs::canonicalize(abs_path) else {
        return;
    };
    let Ok(meta) = engine_fs::virtual_fs::metadata(&canonical) else {
        return;
    };
    let Some(mtime) = meta.modified_nanos() else {
        return;
    };
    let mut cache = content_id_cache()
        .lock()
        .expect("content id cache mutex poisoned");
    cache.insert(canonical, (mtime, meta.size, id));
    while cache.len() > MAX_CONTENT_ID_CACHE_ENTRIES {
        if let Some(oldest) = cache.keys().next().cloned() {
            cache.remove(&oldest);
        } else {
            break;
        }
    }
}

/// xxh3-128 over the SAME bytes [`encode`] writes for the geometry payload
/// (vertices then indices, both in their native `Pod` byte representation)
/// — the content identity for a mesh whose header doesn't already carry one
/// (v1 backfill) or that was never a native `.mesh` file at all (a source
/// format, hashed post-conversion). Two calls with byte-identical geometry
/// always produce the same id; this crate never claims anything stronger
/// (e.g. semantic equivalence of differently-tessellated meshes).
pub fn content_id_for_bytes(mesh: &MeshUpload) -> u128 {
    let mut buf =
        Vec::with_capacity(mesh.vertices.len() * DISK_VERTEX_BYTES + mesh.indices.len() * 4);
    buf.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
    buf.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    twox_hash::XxHash3_128::oneshot(&buf)
}

/// A vertex as every `.mesh` version stores it. A native asset may be a
/// mesh's only copy, so the file keeps this layout whatever the GPU's
/// [`PackedVertex`] becomes, and content ids are hashes of these bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DiskVertex {
    position: [f32; 3],
    bitangent_sign: f32,
    tex_coords0: [f32; 2],
    tex_coords1: [f32; 2],
    /// snorm8x4, w zero.
    normal: u32,
    /// snorm8x4, w zero.
    tangent: u32,
}

const DISK_VERTEX_BYTES: usize = std::mem::size_of::<DiskVertex>();

impl From<&PackedVertex> for DiskVertex {
    fn from(v: &PackedVertex) -> Self {
        Self {
            position: v.position,
            bitangent_sign: v.bitangent_sign(),
            tex_coords0: v.tex_coords0,
            tex_coords1: v.lightmap_uv(),
            normal: v.normal,
            tangent: v.tangent & 0x00ff_ffff,
        }
    }
}

impl From<DiskVertex> for PackedVertex {
    fn from(v: DiskVertex) -> Self {
        let mut packed = Self {
            position: v.position,
            tex_coords0: v.tex_coords0,
            tex_coords1: [0, 0],
            normal: v.normal,
            tangent: v.tangent,
        };
        packed.set_lightmap_uv(v.tex_coords1);
        packed.set_bitangent_sign(v.bitangent_sign);
        packed
    }
}

fn disk_vertex_bytes(vertices: &[PackedVertex]) -> Vec<u8> {
    let disk: Vec<DiskVertex> = vertices.iter().map(DiskVertex::from).collect();
    bytemuck::cast_slice(&disk).to_vec()
}

/// `bytes` holds whole [`DiskVertex`]es, at any alignment.
fn read_disk_vertices(bytes: &[u8]) -> Vec<PackedVertex> {
    bytes
        .chunks_exact(DISK_VERTEX_BYTES)
        .map(|chunk| PackedVertex::from(bytemuck::pod_read_unaligned::<DiskVertex>(chunk)))
        .collect()
}

fn write_bounds(out: &mut Vec<u8>, bounds: MeshLocalBounds) {
    out.push(u8::from(bounds.is_empty));
    for value in bounds.min.into_iter().chain(bounds.max) {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn read_bounds(bytes: &[u8]) -> Option<MeshLocalBounds> {
    if bytes.len() != BOUNDS_BYTES {
        return None;
    }
    let is_empty = match bytes[0] {
        0 => false,
        1 => true,
        _ => return None,
    };
    let mut values = [0.0f32; 6];
    for (i, chunk) in bytes[1..].chunks_exact(4).enumerate() {
        values[i] = f32::from_le_bytes(chunk.try_into().ok()?);
    }
    Some(MeshLocalBounds {
        min: [values[0], values[1], values[2]],
        max: [values[3], values[4], values[5]],
        is_empty,
    })
}

/// Serialise a [`MeshUpload`] into the native `.mesh` byte format (always
/// v2 — see the module doc). `content_id` is the identity to store in the
/// header; callers that don't already have one on hand (a fresh import)
/// should compute it via [`content_id_for_bytes`] first.
pub fn encode(mesh: &MeshUpload, content_id: u128) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        HEADER_V2 + mesh.vertices.len() * DISK_VERTEX_BYTES + mesh.indices.len() * 4,
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u64).to_le_bytes());
    out.extend_from_slice(&content_id.to_le_bytes());
    out.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
    out.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    out
}

/// Serialize a full mesh asset with section and imported material-slot
/// metadata. Older `.mesh` files remain readable through [`decode_asset`].
pub fn encode_asset(asset: &MeshAssetUpload, content_id: u128) -> Vec<u8> {
    let metadata = serde_json::to_vec(&(
        asset.sections.as_slice(),
        asset.material_slots.as_slice(),
        asset.settings,
    ))
    .expect("mesh section metadata is serializable");
    let mesh = &asset.geometry;
    let geometry_is_empty = asset.geometry.vertices.is_empty();
    let bounds = if asset.bounds.is_valid() && asset.bounds.is_empty == geometry_is_empty {
        asset.bounds
    } else {
        MeshLocalBounds::from_geometry(&asset.geometry).unwrap_or(MeshLocalBounds::EMPTY)
    };
    let mut out = Vec::with_capacity(
        HEADER_V5
            + mesh.vertices.len() * DISK_VERTEX_BYTES
            + mesh.indices.len() * 4
            + metadata.len(),
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION_WITH_BOUNDS.to_le_bytes());
    out.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u64).to_le_bytes());
    out.extend_from_slice(&content_id.to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // optional vgeo length, populated by vgeo writer
    write_bounds(&mut out, bounds);
    out.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
    out.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    out.extend_from_slice(&metadata);
    out
}

/// Parse a [`MeshUpload`] plus its content id from native `.mesh` bytes, or
/// `None` if invalid / an unsupported version / a size mismatch (callers
/// may fall back to converting a source). v1 files (no stored id) get one
/// computed on the fly via [`content_id_for_bytes`] — identical to what a
/// fresh v2 write of the same geometry would store, so a later backfill
/// write produces a byte-stable upgrade, not a new identity.
pub fn decode(bytes: &[u8]) -> Option<(MeshUpload, u128)> {
    let (asset, id) = decode_asset(bytes)?;
    Some((asset.geometry, id))
}

/// Decode legacy geometry-only assets (v1/v2), sectioned v3 assets, v4 assets
/// with an optional trailing VG chunk, and v5 assets with bounds. Legacy assets become a single
/// section and one unnamed material slot so downstream has one representation.
pub fn decode_asset(bytes: &[u8]) -> Option<(MeshAssetUpload, u128)> {
    if bytes.len() < HEADER || &bytes[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != 1
        && version != VERSION
        && version != VERSION_WITH_SECTIONS
        && version != VERSION_WITH_VGEO
        && version != VERSION_WITH_BOUNDS
    {
        return None;
    }
    let vcount = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().ok()?)).ok()?;
    let icount = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().ok()?)).ok()?;
    let vbytes = vcount.checked_mul(DISK_VERTEX_BYTES)?;
    let ibytes = icount.checked_mul(4)?;
    let (vstart, stored_id, metadata_len) = match version {
        1 => (HEADER, None, 0usize),
        VERSION => (
            HEADER_V2,
            Some(u128::from_le_bytes(
                bytes[HEADER..HEADER_V2].try_into().ok()?,
            )),
            0,
        ),
        VERSION_WITH_SECTIONS => {
            if bytes.len() < HEADER_V3 {
                return None;
            }
            (
                HEADER_V3,
                Some(u128::from_le_bytes(
                    bytes[HEADER..HEADER_V2].try_into().ok()?,
                )),
                usize::try_from(u64::from_le_bytes(
                    bytes[HEADER_V2..HEADER_V3].try_into().ok()?,
                ))
                .ok()?,
            )
        }
        VERSION_WITH_VGEO | VERSION_WITH_BOUNDS => {
            if bytes.len() < HEADER_V4 {
                return None;
            }
            (
                if version == VERSION_WITH_BOUNDS {
                    HEADER_V5
                } else {
                    HEADER_V4
                },
                Some(u128::from_le_bytes(
                    bytes[HEADER..HEADER_V2].try_into().ok()?,
                )),
                usize::try_from(u64::from_le_bytes(
                    bytes[HEADER_V2..HEADER_V3].try_into().ok()?,
                ))
                .ok()?,
            )
        }
        _ => return None,
    };
    let istart = vstart.checked_add(vbytes)?;
    let geometry_end = istart.checked_add(ibytes)?;
    let end = geometry_end.checked_add(metadata_len)?;
    let end = if version == VERSION_WITH_VGEO || version == VERSION_WITH_BOUNDS {
        end.checked_add(
            usize::try_from(u64::from_le_bytes(
                bytes[HEADER_V3..HEADER_V4].try_into().ok()?,
            ))
            .ok()?,
        )?
    } else {
        end
    };
    if bytes.len() != end {
        return None;
    }

    // Read into properly-aligned Vecs: the source byte slice may be at any
    // alignment.
    let vertices = read_disk_vertices(&bytes[vstart..istart]);
    let mut indices = vec![0u32; icount];
    bytemuck::cast_slice_mut(&mut indices).copy_from_slice(&bytes[istart..geometry_end]);

    let geometry = MeshUpload { vertices, indices };
    let id = match stored_id {
        Some(id) => id,
        // The file's own bytes: what `content_id_for_bytes` hashed.
        None => twox_hash::XxHash3_128::oneshot(&bytes[vstart..geometry_end]),
    };
    let metadata_end = geometry_end.checked_add(metadata_len)?;
    let (sections, material_slots, settings) = if version == VERSION_WITH_SECTIONS
        || version == VERSION_WITH_VGEO
        || version == VERSION_WITH_BOUNDS
    {
        decode_metadata(&bytes[geometry_end..metadata_end])?
    } else if geometry.indices.is_empty() {
        (Vec::new(), Vec::new(), MeshAssetSettings::default())
    } else {
        (
            vec![MeshSection {
                first_index: 0,
                index_count: geometry.indices.len() as u32,
                material_slot: 0,
            }],
            vec![MeshMaterialSlot::default()],
            MeshAssetSettings::default(),
        )
    };
    let bounds = if version == VERSION_WITH_BOUNDS {
        let bounds = read_bounds(bytes.get(HEADER_V4..HEADER_V5)?)?;
        if !bounds.is_valid() || bounds.is_empty != geometry.vertices.is_empty() {
            return None;
        }
        bounds
    } else {
        MeshLocalBounds::from_geometry(&geometry)?
    };
    Some((
        MeshAssetUpload {
            geometry,
            sections,
            material_slots,
            bounds,
            settings,
        },
        id,
    ))
}

type MeshMetadata = (Vec<MeshSection>, Vec<MeshMaterialSlot>, MeshAssetSettings);

/// The v3+ metadata block: `[sections, material_slots, settings]`, or the
/// two-element form written before [`MeshAssetSettings`] existed.
fn decode_metadata(bytes: &[u8]) -> Option<MeshMetadata> {
    serde_json::from_slice::<MeshMetadata>(bytes)
        .ok()
        .or_else(|| {
            serde_json::from_slice::<(Vec<MeshSection>, Vec<MeshMaterialSlot>)>(bytes)
                .ok()
                .map(|(sections, slots)| (sections, slots, MeshAssetSettings::default()))
        })
}

/// The [`MeshAssetSettings`] of the native `.mesh` at `path`, read from its
/// header and metadata block only (the geometry is seeked over, so this is
/// cheap enough for the moment a mesh is placed). Defaults for a file that is
/// missing, not a native mesh, or older than the settings.
pub fn read_asset_settings(path: &Path) -> MeshAssetSettings {
    read_asset_settings_inner(path).unwrap_or_default()
}

fn read_asset_settings_inner(path: &Path) -> Option<MeshAssetSettings> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
    let mut header = [0u8; HEADER_V5];
    let read = read_up_to(&mut file, &mut header)?;
    if read < HEADER_V3 || &header[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(header[4..8].try_into().ok()?);
    let vstart = match version {
        VERSION_WITH_SECTIONS => HEADER_V3,
        VERSION_WITH_VGEO => HEADER_V4,
        VERSION_WITH_BOUNDS => HEADER_V5,
        _ => return None,
    };
    if read < vstart {
        return None;
    }
    let vcount = u64::from_le_bytes(header[8..16].try_into().ok()?);
    let icount = u64::from_le_bytes(header[16..24].try_into().ok()?);
    let metadata_len = u64::from_le_bytes(header[HEADER_V2..HEADER_V3].try_into().ok()?);
    let geometry_end = (vstart as u64)
        .checked_add(vcount.checked_mul(DISK_VERTEX_BYTES as u64)?)?
        .checked_add(icount.checked_mul(4)?)?;
    // Metadata is a few KB of JSON; anything far larger is a corrupt header.
    if metadata_len > 64 << 20 {
        return None;
    }
    file.seek(SeekFrom::Start(geometry_end)).ok()?;
    let mut metadata = vec![0u8; usize::try_from(metadata_len).ok()?];
    file.read_exact(&mut metadata).ok()?;
    decode_metadata(&metadata).map(|(_, _, settings)| settings)
}

/// The local bounds of a native `.mesh` file, without loading it: v5 states them
/// in its header, and an older file's vertices are read through once. `None` for
/// another format or a broken file.
pub fn read_local_bounds(path: &Path) -> Option<MeshLocalBounds> {
    let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
    let mut header = [0u8; HEADER_V5];
    let read = read_up_to(&mut file, &mut header)?;
    if read < HEADER || &header[0..4] != MAGIC {
        return None;
    }
    let vertices_start = match u32::from_le_bytes(header[4..8].try_into().ok()?) {
        1 => HEADER,
        VERSION => HEADER_V2,
        VERSION_WITH_SECTIONS => HEADER_V3,
        VERSION_WITH_VGEO => HEADER_V4,
        VERSION_WITH_BOUNDS if read == HEADER_V5 => {
            return read_bounds(&header[HEADER_V4..]).filter(|bounds| bounds.is_valid());
        }
        _ => return None,
    };
    let vertices = u64::from_le_bytes(header[8..16].try_into().ok()?);
    file.seek(std::io::SeekFrom::Start(vertices_start as u64))
        .ok()?;
    let mut left = usize::try_from(vertices).ok()?;
    let mut chunk = vec![0u8; left.min(VERTICES_AT_ONCE) * DISK_VERTEX_BYTES];
    let mut bounds = MeshLocalBounds::EMPTY;
    while left > 0 {
        let now = left.min(VERTICES_AT_ONCE);
        let bytes = &mut chunk[..now * DISK_VERTEX_BYTES];
        if read_up_to(&mut file, bytes)? < bytes.len() {
            return None;
        }
        bounds = bounds.with(
            bytes
                .chunks_exact(DISK_VERTEX_BYTES)
                .map(|vertex| bytemuck::pod_read_unaligned::<DiskVertex>(vertex).position),
        )?;
        left -= now;
    }
    Some(bounds)
}

/// How many vertices [`read_local_bounds`] holds in memory while it reads.
const VERTICES_AT_ONCE: usize = 16 * 1024;

fn read_up_to(reader: &mut impl std::io::Read, buf: &mut [u8]) -> Option<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    Some(filled)
}

fn unpack_snorm4x8(packed: u32) -> [f32; 3] {
    let channel = |shift: u32| ((packed >> shift) as u8 as i8 as f32 / 127.0).max(-1.0);
    [channel(0), channel(8), channel(16)]
}

/// Give a mesh that carries no UV layer a deterministic box projection.
///
/// Source models without UVs import with every `tex_coords0` at (0, 0), so
/// any UV-driven material (a shader graph's texture or `rainbow` node)
/// evaluates at a single point and paints the whole mesh one flat colour.
/// Each vertex projects onto the plane its normal faces most, in object-space
/// units, so such meshes still show their materials (tiling once per unit).
/// Meshes with real UVs are untouched. Idempotent.
pub fn ensure_uv0(mesh: &mut MeshUpload) {
    if mesh.vertices.is_empty() || mesh.vertices.iter().any(|v| v.tex_coords0 != [0.0, 0.0]) {
        return;
    }
    for vertex in &mut mesh.vertices {
        let n = unpack_snorm4x8(vertex.normal);
        let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
        let p = vertex.position;
        vertex.tex_coords0 = if ax >= ay && ax >= az {
            [p[2], p[1]]
        } else if ay >= az {
            [p[0], p[2]]
        } else {
            [p[0], p[1]]
        };
    }
}
