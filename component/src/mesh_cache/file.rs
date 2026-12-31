//! The `.mesh` file as laid out on disk: reading its header, reading the asset
//! into memory a piece at a time, mapping it, and writing it.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use helio_mesh_api::{MeshUpload, PackedVertex};
use pulsar_scenedb::{MappedFile, SharedSlice};

use super::*;

/// A v7 file stores [`PackedVertex`] itself. A change to it must give the file
/// a new version and convert this one, as versions up to 6 are.
const _: () = {
    use std::mem::offset_of;
    assert!(std::mem::size_of::<PackedVertex>() == 36);
    assert!(offset_of!(PackedVertex, position) == 0);
    assert!(offset_of!(PackedVertex, tex_coords0) == 12);
    assert!(offset_of!(PackedVertex, tex_coords1) == 20);
    assert!(offset_of!(PackedVertex, normal) == 24);
    assert!(offset_of!(PackedVertex, tangent) == 28);
    assert!(offset_of!(PackedVertex, color) == 32);
    assert!(std::mem::size_of::<UncoloredVertex>() == 32);
    assert!(HEADER_V6.is_multiple_of(64));
};

/// What a `.mesh` header says, and where each part of the file lies.
pub(super) struct Layout {
    pub version: u32,
    pub vertices: usize,
    pub indices: usize,
    /// None in a v1 file.
    pub content_id: Option<u128>,
    /// None before v5.
    pub bounds: Option<MeshLocalBounds>,
    pub vertex_start: u64,
    pub index_start: u64,
    pub metadata_start: u64,
    pub vgeo_start: u64,
    pub end: u64,
}

impl Layout {
    /// The layout the file starting with `prefix` (at least its header) says it
    /// has; `None` for another format, an unknown version or a bad header.
    pub fn parse(prefix: &[u8]) -> Option<Self> {
        let word = |at: usize| -> Option<u64> {
            Some(u64::from_le_bytes(prefix.get(at..at + 8)?.try_into().ok()?))
        };
        if prefix.get(0..4)? != MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(prefix.get(4..8)?.try_into().ok()?);
        let header = match version {
            1 => HEADER,
            VERSION => HEADER_V2,
            VERSION_WITH_SECTIONS => HEADER_V3,
            VERSION_WITH_VGEO => HEADER_V4,
            VERSION_WITH_BOUNDS => HEADER_V5,
            VERSION_WITHOUT_COLORS | VERSION_MAPPABLE => HEADER_V6,
            _ => return None,
        };
        if prefix.len() < header {
            return None;
        }
        let (vertices, indices) = (word(8)?, word(16)?);
        let content_id = match version {
            1 => None,
            _ => Some(u128::from_le_bytes(
                prefix[HEADER..HEADER_V2].try_into().ok()?,
            )),
        };
        let metadata = if version >= VERSION_WITH_SECTIONS {
            word(HEADER_V2)?
        } else {
            0
        };
        let vgeo = if version >= VERSION_WITH_VGEO {
            word(HEADER_V3)?
        } else {
            0
        };
        let bounds = if version >= VERSION_WITH_BOUNDS {
            let bounds = read_bounds(&prefix[HEADER_V4..HEADER_V5])?;
            if !bounds.is_valid() || bounds.is_empty != (vertices == 0) {
                return None;
            }
            Some(bounds)
        } else {
            None
        };
        let vertex_bytes = match version {
            VERSION_MAPPABLE => std::mem::size_of::<PackedVertex>(),
            VERSION_WITHOUT_COLORS => std::mem::size_of::<UncoloredVertex>(),
            _ => DISK_VERTEX_BYTES,
        };
        let vertex_start = header as u64;
        let index_start = vertex_start.checked_add(vertices.checked_mul(vertex_bytes as u64)?)?;
        let metadata_start = index_start.checked_add(indices.checked_mul(4)?)?;
        let vgeo_start = metadata_start.checked_add(metadata)?;
        Some(Self {
            version,
            vertices: usize::try_from(vertices).ok()?,
            indices: usize::try_from(indices).ok()?,
            content_id,
            bounds,
            vertex_start,
            index_start,
            metadata_start,
            vgeo_start,
            end: vgeo_start.checked_add(vgeo)?,
        })
    }

    /// The layout of `file`; `None` unless the file is as long as it says.
    pub fn read(file: &mut (impl Read + Seek + ?Sized)) -> Option<Self> {
        let length = file.seek(SeekFrom::End(0)).ok()?;
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut prefix = vec![0u8; length.min(HEADER_V6 as u64) as usize];
        file.read_exact(&mut prefix).ok()?;
        Self::parse(&prefix).filter(|layout| layout.end == length)
    }

    fn read_metadata(&self, file: &mut (impl Read + Seek + ?Sized)) -> Option<MeshMetadata> {
        if self.version < VERSION_WITH_SECTIONS {
            return Some(self.legacy_metadata());
        }
        file.seek(SeekFrom::Start(self.metadata_start)).ok()?;
        let mut metadata = vec![0u8; (self.vgeo_start - self.metadata_start) as usize];
        file.read_exact(&mut metadata).ok()?;
        decode_metadata(&metadata)
    }

    /// A v1/v2 file has geometry only: one section, one slot.
    fn legacy_metadata(&self) -> MeshMetadata {
        if self.indices == 0 {
            return (Vec::new(), Vec::new(), MeshAssetSettings::default());
        }
        let section = MeshSection {
            first_index: 0,
            index_count: self.indices as u32,
            material_slot: 0,
        };
        (
            vec![section],
            vec![MeshMaterialSlot::default()],
            MeshAssetSettings::default(),
        )
    }
}

/// The sections, material slots and settings of the `.mesh` at `path`: its
/// header and metadata are read, the geometry is seeked over.
pub fn read_metadata(path: &Path) -> Option<MeshMetadata> {
    let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
    Layout::read(&mut *file)?.read_metadata(&mut *file)
}

/// The asset in `file`, its content id and its version, read a piece at a time
/// into the vectors it stays in. The virtual-geometry chunk is not read.
pub(super) fn read_asset(
    file: &mut (impl Read + Seek + ?Sized),
) -> Option<(MeshAssetUpload, u128, u32)> {
    let layout = Layout::read(file)?;
    // A v1 file's id is the hash of its geometry as stored.
    let mut hash = match layout.content_id {
        Some(_) => None,
        None => Some(twox_hash::XxHash3_128::new()),
    };
    file.seek(SeekFrom::Start(layout.vertex_start)).ok()?;
    let vertices = match layout.version {
        VERSION_MAPPABLE => {
            let mut vertices = vec![PackedVertex::default(); layout.vertices];
            file.read_exact(bytemuck::cast_slice_mut(&mut vertices))
                .ok()?;
            vertices
        }
        VERSION_WITHOUT_COLORS => {
            read_old_vertices::<UncoloredVertex>(file, layout.vertices, |_| {})?
        }
        _ => read_old_vertices::<DiskVertex>(file, layout.vertices, |bytes| {
            if let Some(hash) = &mut hash {
                hash.write(bytes);
            }
        })?,
    };
    let mut indices = vec![0u32; layout.indices];
    file.read_exact(bytemuck::cast_slice_mut(&mut indices))
        .ok()?;
    if let Some(hash) = &mut hash {
        hash.write(bytemuck::cast_slice(&indices));
    }
    let content_id = match hash {
        Some(hash) => hash.finish_128(),
        None => layout.content_id?,
    };
    let (sections, material_slots, settings) = layout.read_metadata(file)?;
    let bounds = match layout.bounds {
        Some(bounds) => bounds,
        None => MeshLocalBounds::from_vertices(&vertices)?,
    };
    let mut geometry = MeshUpload { vertices, indices };
    if layout.version < VERSION_MAPPABLE {
        helio_mesh_api::mark_facets(&mut geometry);
    }
    let asset = MeshAssetUpload {
        geometry,
        sections,
        material_slots,
        bounds,
        settings,
    };
    Some((asset, content_id, layout.version))
}

/// The next `count` vertices of `file`, stored as `Old`, a piece at a time.
/// `read` sees each piece's bytes.
fn read_old_vertices<Old: bytemuck::Pod + Into<PackedVertex>>(
    file: &mut (impl Read + ?Sized),
    count: usize,
    mut read: impl FnMut(&[u8]),
) -> Option<Vec<PackedVertex>> {
    let mut vertices = Vec::with_capacity(count);
    let mut disk = vec![Old::zeroed(); count.min(VERTEX_CHUNK)];
    while vertices.len() < count {
        let piece = (count - vertices.len()).min(VERTEX_CHUNK);
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut disk[..piece]);
        file.read_exact(bytes).ok()?;
        read(bytes);
        vertices.extend(disk[..piece].iter().copied().map(Into::into));
    }
    Some(vertices)
}

/// The `.mesh` at `path` read into memory, its content id and its version.
pub fn read_asset_file(path: &Path) -> Option<(MeshAssetUpload, u128, u32)> {
    read_asset(&mut *engine_fs::virtual_fs::open_read(path).ok()?)
}

/// A mesh asset whose geometry is shared: the `.mesh` file mapped, or a copy
/// in memory where it cannot be (an older version, a packed file).
#[derive(Clone, Debug)]
pub struct MeshAssetFile {
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
    pub sections: Vec<MeshSection>,
    pub material_slots: Vec<MeshMaterialSlot>,
    pub bounds: MeshLocalBounds,
    pub settings: MeshAssetSettings,
}

impl From<MeshAssetUpload> for MeshAssetFile {
    fn from(asset: MeshAssetUpload) -> Self {
        Self {
            vertices: asset.geometry.vertices.into(),
            indices: asset.geometry.indices.into(),
            sections: asset.sections,
            material_slots: asset.material_slots,
            bounds: asset.bounds,
            settings: asset.settings,
        }
    }
}

/// The `.mesh` at `path` and its content id: mapped where it can be, so its
/// geometry takes no memory until it is read, and only what is read of it.
pub fn open_asset(path: &Path) -> Option<(MeshAssetFile, u128)> {
    if let Some(mapped) = map_asset(path) {
        return Some(mapped);
    }
    let (asset, id, _) = read_asset_file(path)?;
    Some((asset.into(), id))
}

/// The converted geometry of the `.mesh` at `path` in the derived-data cache.
fn converted(path: &Path) -> pulsar_scenedb::DerivedRequest<'_> {
    pulsar_scenedb::DerivedRequest {
        kind: "mesh_geometry",
        source: path,
        settings: "",
        // 2: a vertex has a colour and its facet.
        version: 2,
    }
}

/// Whether [`open_converted`] finds the `.mesh` at `path` converted already.
pub(crate) fn is_converted(path: &Path) -> bool {
    pulsar_scenedb::derived_ranges(&converted(path), &[]).is_some()
}

/// The `.mesh` at `path`, whose geometry is not in the file as it is used (an
/// older version, or vertices without a UV), converted once into the project's
/// derived-data cache and mapped from there (`stored_geometry`): the file stays
/// as it is. `None` for a small mesh, a v1 file (it is rewritten, for its id)
/// and one that is no file on the disk.
pub fn open_converted(path: &Path) -> Option<(MeshAssetFile, u128)> {
    /// Less geometry than this is not worth a cache file.
    const WORTH_A_FILE: u64 = 1 << 20;
    let mut disk = engine_fs::virtual_fs::open_disk_file(path)?;
    let layout = Layout::read(&mut disk)?;
    let id = layout.content_id?;
    if layout.metadata_start - layout.vertex_start < WORTH_A_FILE {
        return None;
    }
    let stored = crate::stored_geometry::derive(&converted(path), || {
        let (mut asset, ..) = read_asset_file(path)?;
        ensure_uv0(&mut asset.geometry);
        Some(crate::stored_geometry::Made {
            vertices: asset.geometry.vertices,
            indices: asset.geometry.indices,
            ranges: Vec::new(),
        })
    })?;
    // The file was replaced between the two reads.
    if (stored.vertices.len(), stored.indices.len()) != (layout.vertices, layout.indices) {
        return None;
    }
    let (sections, material_slots, settings) = layout.read_metadata(&mut disk)?;
    let bounds = match layout.bounds {
        Some(bounds) => bounds,
        None => MeshLocalBounds::from_vertices(&stored.vertices)?,
    };
    let asset = MeshAssetFile {
        vertices: stored.vertices,
        indices: stored.indices,
        sections,
        material_slots,
        bounds,
        settings,
    };
    Some((asset, id))
}

/// The `.mesh` at `path` mapped; `None` where it must be read instead.
pub fn map_asset(path: &Path) -> Option<(MeshAssetFile, u128)> {
    let mut disk = engine_fs::virtual_fs::open_disk_file(path)?;
    let layout = Layout::read(&mut disk).filter(|layout| layout.version == VERSION_MAPPABLE)?;
    let map = MappedFile::map(&disk)?;
    if map.len() as u64 != layout.end {
        return None;
    }
    let range = |start: u64, end: u64| start as usize..end as usize;
    // SAFETY: `PackedVertex` and `u32` are plain data, valid for any bytes.
    let (vertices, indices) = unsafe {
        (
            map.slice(range(layout.vertex_start, layout.index_start))?,
            map.slice(range(layout.index_start, layout.metadata_start))?,
        )
    };
    let (sections, material_slots, settings) = layout.read_metadata(&mut disk)?;
    let asset = MeshAssetFile {
        vertices,
        indices,
        sections,
        material_slots,
        bounds: layout.bounds?,
        settings,
    };
    Some((asset, layout.content_id?))
}

/// Whether `path` is a file on the disk in a version that cannot be mapped.
#[cfg(feature = "prepare")]
pub(crate) fn is_old_file(path: &Path) -> bool {
    engine_fs::virtual_fs::open_disk_file(path)
        .and_then(|mut file| Layout::read(&mut file))
        .is_some_and(|layout| layout.version < VERSION_MAPPABLE)
}

/// What a `.mesh` header says of the geometry it holds.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct GeometryCounts {
    pub vertices: usize,
    pub indices: usize,
    pub content_id: u128,
    pub bounds: Option<MeshLocalBounds>,
    /// It is in the form it is used in.
    pub mappable: bool,
    /// It stores virtual-geometry clusters.
    pub has_clusters: bool,
    pub settings: MeshAssetSettings,
}

/// The size of the geometry in the `.mesh` at `path`: its header and metadata
/// are read. `None` for another file, or a v1 one, which has no id.
pub(crate) fn geometry_counts(path: &Path) -> Option<GeometryCounts> {
    let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
    let layout = Layout::read(&mut *file)?;
    let (_, _, settings) = layout.read_metadata(&mut *file)?;
    Some(GeometryCounts {
        vertices: layout.vertices,
        indices: layout.indices,
        content_id: layout.content_id?,
        bounds: layout.bounds,
        mappable: layout.version == VERSION_MAPPABLE,
        has_clusters: layout.end > layout.vgeo_start,
        settings,
    })
}

/// What a `.mesh` is written from.
pub(super) struct Parts<'a> {
    pub vertices: &'a [PackedVertex],
    pub indices: &'a [u32],
    pub sections: &'a [MeshSection],
    pub material_slots: &'a [MeshMaterialSlot],
    pub bounds: MeshLocalBounds,
    pub settings: MeshAssetSettings,
}

impl<'a> From<&'a MeshAssetUpload> for Parts<'a> {
    fn from(asset: &'a MeshAssetUpload) -> Self {
        Self {
            vertices: &asset.geometry.vertices,
            indices: &asset.geometry.indices,
            sections: &asset.sections,
            material_slots: &asset.material_slots,
            bounds: asset.bounds,
            settings: asset.settings,
        }
    }
}

impl<'a> From<&'a MeshAssetFile> for Parts<'a> {
    fn from(asset: &'a MeshAssetFile) -> Self {
        Self {
            vertices: &asset.vertices,
            indices: &asset.indices,
            sections: &asset.sections,
            material_slots: &asset.material_slots,
            bounds: asset.bounds,
            settings: asset.settings,
        }
    }
}

/// Writes everything of a v7 `.mesh` but the virtual-geometry chunk, whose
/// `vgeo_len` bytes the caller writes next.
pub(super) fn write(
    out: &mut impl Write,
    asset: &Parts,
    content_id: u128,
    vgeo_len: u64,
) -> std::io::Result<()> {
    let metadata = serde_json::to_vec(&(asset.sections, asset.material_slots, asset.settings))?;
    let bounds = if asset.bounds.is_valid() && asset.bounds.is_empty == asset.vertices.is_empty() {
        asset.bounds
    } else {
        MeshLocalBounds::from_vertices(asset.vertices).unwrap_or(MeshLocalBounds::EMPTY)
    };
    let mut header = Vec::with_capacity(HEADER_V6);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&VERSION_MAPPABLE.to_le_bytes());
    header.extend_from_slice(&(asset.vertices.len() as u64).to_le_bytes());
    header.extend_from_slice(&(asset.indices.len() as u64).to_le_bytes());
    header.extend_from_slice(&content_id.to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    header.extend_from_slice(&vgeo_len.to_le_bytes());
    put_bounds(&mut header, bounds);
    header.resize(HEADER_V6, 0);
    out.write_all(&header)?;
    out.write_all(bytemuck::cast_slice(asset.vertices))?;
    out.write_all(bytemuck::cast_slice(asset.indices))?;
    out.write_all(&metadata)
}

/// A whole v7 `.mesh` in memory.
pub(super) fn encode(asset: &Parts, content_id: u128, vgeo: &[u8]) -> Vec<u8> {
    let geometry = std::mem::size_of_val(asset.vertices) + std::mem::size_of_val(asset.indices);
    let mut out = Vec::with_capacity(HEADER_V6 + geometry + vgeo.len() + 4096);
    write(&mut out, asset, content_id, vgeo.len() as u64)
        .expect("writing to memory; the metadata is serializable");
    out.extend_from_slice(vgeo);
    out
}

/// Rewrites the `.mesh` at `path` as the current version, keeping its
/// geometry, content id, metadata and virtual-geometry chunk. `Ok(false)` when
/// it is that already.
pub fn upgrade_asset(path: &Path) -> Result<bool, String> {
    let open = || engine_fs::virtual_fs::open_read(path).map_err(|e| e.to_string());
    let mut old = open()?;
    let layout = Layout::read(&mut *old)
        .ok_or_else(|| format!("{} is not a valid native mesh", path.display()))?;
    if layout.version == VERSION_MAPPABLE {
        return Ok(false);
    }
    let (asset, id, _) = read_asset(&mut *old)
        .ok_or_else(|| format!("{} is not a valid native mesh", path.display()))?;
    old.seek(SeekFrom::Start(layout.vgeo_start))
        .map_err(|e| e.to_string())?;
    let len = layout.end - layout.vgeo_start;
    replace(path, &(&asset).into(), id, &mut old.take(len), len)?;
    Ok(true)
}

/// Replaces the `.mesh` at `path` with `asset` followed by the
/// virtual-geometry chunk `vgeo` reads, `vgeo_len` bytes: written beside it and
/// renamed over it, so a mapping of the old file keeps reading that.
pub(super) fn replace(
    path: &Path,
    asset: &Parts,
    content_id: u128,
    vgeo: &mut dyn Read,
    vgeo_len: u64,
) -> Result<(), String> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("mesh.{}.{number}.tmp", std::process::id()));
    let written = (|| {
        let mut out = engine_fs::virtual_fs::open_write(&tmp).map_err(|e| e.to_string())?;
        write(&mut out, asset, content_id, vgeo_len).map_err(|e| e.to_string())?;
        let copied = std::io::copy(vgeo, &mut out).map_err(|e| e.to_string())?;
        if copied != vgeo_len {
            return Err("the cluster data ended early".to_owned());
        }
        out.finish().map_err(|e| e.to_string())?;
        engine_fs::virtual_fs::rename(&tmp, path).map_err(|e| e.to_string())
    })();
    written.map_err(|error| {
        let _ = engine_fs::virtual_fs::delete_path(&tmp);
        format!("replace {}: {error}", path.display())
    })
}
