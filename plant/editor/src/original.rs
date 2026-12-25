//! The mesh a plant stands for: the source model beside it (`beech_B.gltf`), else the `.mesh` imported from it, read
//! with the meshes' own import and drawn with the plant's materials, so that a comparison shows the shape alone.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use helio_clade_build::fidelity::{Material, Plant, Proto, Vertex};
use helio_mesh_api::PackedVertex;
use meshes_component::import::gltf_extras::GltfDocument;
use meshes_component::{mesh_cache, mesh_files};

use crate::document::Document;

/// The files that may stand beside a plant, the source model first: it is what the plant was built from.
pub(crate) const EXTENSIONS: [&str; 9] = [
    "gltf", "glb", "fbx", "obj", "usd", "usda", "usdc", "usdz", "mesh",
];

pub struct Original {
    pub path: PathBuf,
    /// One placement; its triangles index `slots`.
    pub plant: Plant,
    pub slots: Vec<Slot>,
}

/// A material slot of the mesh.
pub struct Slot {
    pub name: String,
    /// What it draws when the plant has no material of its name.
    pub plain: Material,
}

impl Original {
    pub fn triangles(&self) -> u64 {
        self.plant.triangles()
    }

    /// Per slot, the plant's material ([`same_materials`]; `of`, named by `doc`), else the slot's own colour.
    pub fn materials<'a>(&'a self, doc: &Document, of: &'a [Material]) -> Vec<&'a Material> {
        let slots: Vec<&str> = self.slots.iter().map(|s| s.name.as_str()).collect();
        let plant: Vec<&str> = doc.materials().iter().map(|m| m.name.as_str()).collect();
        same_materials(&slots, &plant)
            .into_iter()
            .zip(&self.slots)
            .map(|(k, slot)| k.and_then(|k| of.get(k)).unwrap_or(&slot.plain))
            .collect()
    }
}

/// Per material of `of`, the one of `among` it is: of the same name, or, when no name of either is the other's (a
/// plant's "leaf" is its model's "beech_leaf"), the one at the same place, if there are as many.
pub fn same_materials(of: &[&str], among: &[&str]) -> Vec<Option<usize>> {
    let named: Vec<Option<usize>> = of
        .iter()
        .map(|name| {
            among
                .iter()
                .position(|other| other.eq_ignore_ascii_case(name))
        })
        .collect();
    if of.len() == among.len() && named.iter().all(Option::is_none) {
        (0..of.len()).map(Some).collect()
    } else {
        named
    }
}

/// The files beside the plant that may be its original, best first.
pub fn candidates(doc: &Document) -> impl Iterator<Item = PathBuf> + '_ {
    EXTENSIONS
        .iter()
        .map(|e| doc.path.with_extension(e))
        .filter(|p| engine_fs::virtual_fs::exists(p).unwrap_or(false))
}

/// The last one read, while something still draws it: the model, the measure and the pictures ask for the same file.
/// Holds no geometry of its own.
static SHARED: Mutex<Option<(PathBuf, Stamp, Weak<Original>)>> = Mutex::new(None);

/// A file's size and time.
type Stamp = (u64, Option<u128>);

pub fn stamp(path: &Path) -> Option<Stamp> {
    engine_fs::virtual_fs::metadata(path)
        .ok()
        .map(|m| (m.size, m.modified_nanos()))
}

/// The source model's own document, for what it says without its geometry (textures, counts). glTF only.
pub fn document(doc: &Document) -> Option<GltfDocument> {
    candidates(doc)
        .find(|p| p.extension().is_some_and(|e| e == "gltf" || e == "glb"))
        .and_then(|p| GltfDocument::read(&p))
}

/// The original's file and its triangles, without reading its geometry when the file says them.
pub fn count(doc: &Document) -> Option<(PathBuf, u64)> {
    let path = candidates(doc).next()?;
    match GltfDocument::read(&path).and_then(|d| d.triangles()) {
        Some(triangles) => Some((path, triangles)),
        None => load(doc).map(|o| (o.path.clone(), o.triangles())),
    }
}

/// The plant's original, read once however many ask at a time. Slow (up to seconds): in an editor task.
pub fn load(doc: &Document) -> Option<Arc<Original>> {
    candidates(doc).find_map(|path| {
        let now = stamp(&path)?;
        let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((p, s, held)) = &*shared
            && *p == path
            && *s == now
            && let Some(held) = held.upgrade()
        {
            return Some(held);
        }
        let read = Arc::new(read(&path)?);
        *shared = Some((path, now, Arc::downgrade(&read)));
        Some(read)
    })
}

fn read(path: &Path) -> Option<Original> {
    let extension = path.extension()?.to_str()?;
    if extension == "mesh" {
        let asset = mesh_files::load_mesh_asset_upload(path)?;
        let sections = asset.sections.iter().map(|s| {
            let end = (s.first_index + s.index_count) as usize;
            (
                asset
                    .geometry
                    .indices
                    .get(s.first_index as usize..end)
                    .unwrap_or_default(),
                s.material_slot as usize,
            )
        });
        let slots = asset
            .material_slots
            .iter()
            .map(|slot| {
                // An assigned material is a file or a folder named after the source's material.
                let assigned = Path::new(&slot.material_asset)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned());
                Slot {
                    name: assigned.unwrap_or_else(|| slot.name.clone()),
                    plain: plain(slot.surface.base_color, slot.surface.alpha_cutoff),
                }
            })
            .collect();
        return assemble(path, &asset.geometry.vertices, sections, slots);
    }
    let scene = mesh_cache::load_model_scene(
        path,
        &mesh_cache::resolve_options(&path.with_extension("mesh"), extension),
    )
    .map_err(|error| tracing::warn!("{}: {error}", path.display()))
    .ok()?;
    let mesh = scene.sectioned_mesh.as_ref()?;
    let slots = scene
        .material_sources
        .iter()
        .map(|m| Slot {
            name: m.name.clone(),
            plain: plain(m.factors.base_color, None),
        })
        .collect::<Vec<_>>();
    let none = slots.len();
    let sections = mesh
        .sections
        .iter()
        .map(|s| (s.indices.as_slice(), s.material_index.unwrap_or(none)));
    assemble(path, &mesh.vertices, sections, slots)
}

fn plain(c: [f32; 4], alpha_cutoff: Option<f32>) -> Material {
    Material {
        tint: [c[0], c[1], c[2]],
        alpha_cutoff,
        ..Material::default()
    }
}

fn assemble<'a>(
    path: &Path,
    vertices: &[PackedVertex],
    sections: impl Iterator<Item = (&'a [u32], usize)>,
    slots: Vec<Slot>,
) -> Option<Original> {
    let mut proto = Proto {
        verts: vertices
            .iter()
            .map(|v| Vertex {
                p: v.position,
                n: [0.0; 3],
                uv: v.tex_coords0,
            })
            .collect(),
        ..Proto::default()
    };
    for (indices, slot) in sections {
        let of_it = indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|t| t.iter().all(|&i| (i as usize) < vertices.len()));
        proto.tris.extend(of_it);
        proto.tri_material.resize(proto.tris.len(), slot as u32);
    }
    (!proto.tris.is_empty()).then(|| Original {
        path: path.to_path_buf(),
        plant: Plant::single(proto, Vec::new()),
        slots,
    })
}
