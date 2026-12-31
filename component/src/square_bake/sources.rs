//! Which sources are baked, and in what order.
//!
//! The order is one of what the sources are and where, never of how they were
//! given, so that the same square bakes to the same bytes.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{DMat4, DVec3};
use twox_hash::XxHash3_128;

use super::{BakeSettings, Geometry, Layer, Material, Source, Surface, Why};
use crate::mesh_cache::{MeshAssetUpload, MeshLocalBounds, content_id_for_bytes};

/// No UV or UV transform is as large as this; above it texels are no longer
/// told apart, and none that is not a number is below it.
const FAR: f32 = 1e6;

/// A source that is baked.
pub(super) struct Kept<'a> {
    pub mesh: &'a MeshAssetUpload,
    pub surfaces: Vec<&'a Surface>,
    /// What the mesh with its materials is; equal for instances.
    pub look: u128,
    pub placement: DMat4,
}

impl Kept<'_> {
    /// The longest of the placement's axes.
    pub fn scale(&self) -> f64 {
        let axes = [self.placement.x_axis, self.placement.y_axis];
        axes.into_iter()
            .chain([self.placement.z_axis])
            .map(|axis| axis.truncate().length())
            .fold(0.0, f64::max)
    }
}

pub(super) fn sort_out<'a>(
    sources: &'a [Source],
    settings: &BakeSettings,
) -> (Vec<Kept<'a>>, Vec<(usize, Why)>) {
    let mut hashes = Hashes::default();
    let mut kept = Vec::new();
    let mut left_out = Vec::new();
    for (index, source) in sources.iter().enumerate() {
        match hashes.check(source, settings) {
            Ok(it) => kept.push(it),
            Err(why) => left_out.push((index, why)),
        }
    }
    kept.sort_by_cached_key(|it: &Kept| {
        let place = it.placement.to_cols_array().map(f64::to_bits);
        (it.look, place)
    });
    (kept, left_out)
}

/// What each shared mesh and material is, worked out once.
#[derive(Default)]
struct Hashes {
    meshes: HashMap<*const MeshAssetUpload, Option<(u128, MeshLocalBounds)>>,
    materials: HashMap<*const Material, u128>,
    images: HashMap<*const super::Image, u128>,
}

impl Hashes {
    fn check<'a>(&mut self, source: &'a Source, settings: &BakeSettings) -> Result<Kept<'a>, Why> {
        let Geometry::Static(mesh) = &source.geometry else {
            return Err(Why::Skinned);
        };
        let surfaces = surfaces_of(mesh, &source.materials)?;
        let (mesh_hash, bounds) = (*self
            .meshes
            .entry(Arc::as_ptr(mesh))
            .or_insert_with(|| check_mesh(mesh)))
        .ok_or(Why::BrokenMesh)?;
        let placement = source.placement;
        let determinant = placement.determinant();
        if !placement.is_finite() || determinant.abs() <= 1e-12 {
            return Err(Why::BrokenPlacement);
        }
        if diagonal(placement, bounds) < f64::from(settings.error) {
            return Err(Why::TooSmall);
        }
        let mut look = XxHash3_128::new();
        look.write(&mesh_hash.to_le_bytes());
        for material in &source.materials {
            look.write(&self.material(material).to_le_bytes());
        }
        Ok(Kept {
            mesh,
            surfaces,
            look: look.finish_128(),
            placement,
        })
    }

    fn material(&mut self, material: &Arc<Material>) -> u128 {
        if let Some(hash) = self.materials.get(&Arc::as_ptr(material)) {
            return *hash;
        }
        let Material::Opaque(surface) = &**material else {
            return 0;
        };
        let mut bytes = serde_json::to_vec(&surface.values).unwrap_or_default();
        bytes.extend(surface.normal_scale.to_le_bytes());
        bytes.extend(surface.occlusion_strength.to_le_bytes());
        for layer in [
            &surface.base_color,
            &surface.normal,
            &surface.roughness_metallic,
            &surface.occlusion,
            &surface.emissive,
        ] {
            self.layer(layer.as_ref(), &mut bytes);
        }
        let hash = XxHash3_128::oneshot(&bytes);
        self.materials.insert(Arc::as_ptr(material), hash);
        hash
    }

    fn layer(&mut self, layer: Option<&Layer>, out: &mut Vec<u8>) {
        let Some(Layer { image, transform }) = layer else {
            out.push(0);
            return;
        };
        out.push(1);
        let hash = *self.images.entry(Arc::as_ptr(image)).or_insert_with(|| {
            let mut hash = XxHash3_128::new();
            hash.write(&image.width.to_le_bytes());
            hash.write(&image.height.to_le_bytes());
            hash.write(&image.rgba);
            hash.finish_128()
        });
        out.extend(hash.to_le_bytes());
        let [a, b] = transform.offset;
        let [c, d] = transform.scale;
        for number in [a, b, c, d, transform.rotation_radians] {
            out.extend(number.to_le_bytes());
        }
    }
}

/// The surface of every slot the mesh draws with, or why it is left out.
fn surfaces_of<'a>(
    mesh: &MeshAssetUpload,
    materials: &'a [Arc<Material>],
) -> Result<Vec<&'a Surface>, Why> {
    let slots = mesh.sections.iter().map(|s| s.material_slot as usize + 1);
    if materials.len() < slots.max().unwrap_or(1) {
        return Err(Why::UnknownMaterial);
    }
    materials
        .iter()
        .map(|material| match &**material {
            Material::Opaque(surface) if surface.values.alpha_cutoff.is_some() => Err(Why::Masked),
            Material::Opaque(surface) if surface.values.alpha < 0.999 => Err(Why::Transparent),
            Material::Opaque(surface) if broken(surface) => Err(Why::UnknownMaterial),
            Material::Opaque(surface) => Ok(&**surface),
            Material::Masked => Err(Why::Masked),
            Material::Transparent => Err(Why::Transparent),
            Material::Animated => Err(Why::Animated),
            Material::Unknown => Err(Why::UnknownMaterial),
        })
        .collect()
}

/// Whether an image has not the texels its size says.
fn broken(surface: &Surface) -> bool {
    [
        &surface.base_color,
        &surface.normal,
        &surface.roughness_metallic,
        &surface.occlusion,
        &surface.emissive,
    ]
    .into_iter()
    .flatten()
    .any(|Layer { image, transform }| {
        let texels = u64::from(image.width) * u64::from(image.height);
        let [a, b] = transform.offset;
        let [c, d] = transform.scale;
        let numbers = [a, b, c, d, transform.rotation_radians];
        texels == 0
            || image.rgba.len() as u64 != texels * 4
            || !numbers.iter().all(|it| it.abs() < FAR)
    })
}

/// The mesh's hash and bounds, `None` for one that cannot be drawn.
fn check_mesh(mesh: &MeshAssetUpload) -> Option<(u128, MeshLocalBounds)> {
    let vertices = &mesh.geometry.vertices;
    let indices = &mesh.geometry.indices;
    let count = vertices.len();
    let in_range = indices.iter().all(|&i| (i as usize) < count);
    let sections = mesh
        .sections
        .iter()
        .all(|s| u64::from(s.first_index) + u64::from(s.index_count) <= indices.len() as u64);
    let numbers = vertices
        .iter()
        .all(|v| v.tex_coords0.iter().all(|it| it.abs() < FAR));
    if indices.len() < 3 || !in_range || !sections || !numbers {
        return None;
    }
    let bounds = MeshLocalBounds::from_vertices(vertices)?;
    let mut hash = XxHash3_128::new();
    hash.write(&content_id_for_bytes(&mesh.geometry).to_le_bytes());
    hash.write(&serde_json::to_vec(&mesh.sections).ok()?);
    Some((hash.finish_128(), bounds))
}

/// The diagonal of the placed box around the mesh.
fn diagonal(placement: DMat4, bounds: MeshLocalBounds) -> f64 {
    let size = DVec3::from_array(std::array::from_fn(|axis| {
        f64::from(bounds.max[axis] - bounds.min[axis])
    }));
    let axes = [placement.x_axis, placement.y_axis, placement.z_axis];
    let extent = axes
        .into_iter()
        .zip(size.to_array())
        .map(|(axis, side)| axis.truncate().abs() * side)
        .sum::<DVec3>();
    extent.length()
}
