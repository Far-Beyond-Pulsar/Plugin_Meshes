//! The stand-in of one square of a level, made on the CPU: its static meshes as
//! one simpler mesh with one small texture atlas.
//!
//! [`bake`] places the meshes relative to the square's corner, simplifies them
//! within an error in metres and to a triangle limit, and bakes their
//! materials into the atlas. The result is native mesh data
//! ([`MeshAssetUpload`]) and images, and [`StandIn::as_source`] gives it back
//! as input, so a larger square is made from the ones below it. The same input
//! gives the same bytes, in any order.
//!
//! The atlas holds pieces of each material's textures in the mesh's own UV
//! space (a chart is a rectangle of that space), so no mesh is unwrapped, and
//! meshes and instances that show the same thing share a chart.
//!
//! Every triangle knows the object it is of, so [`without`] can take single
//! objects out again. What has holes, such as leaves, is a section of its own that
//! reads them from the atlas ([`HOLES`]).
//!
//! Where reduction alone cannot meet the triangle limit without losing whole
//! pieces, one surface is made round all of them instead ([`remesh`]), and its
//! atlas is read from theirs.
//!
//! How others do it: UE's HLOD remeshes every cluster of meshes and bakes their
//! materials onto new UVs. That is done here only where it is needed, since
//! keeping the source surfaces is exact for what fits.

mod atlas;
mod geometry;
mod islands;
mod pack;
mod parts;
mod reduce;
mod remesh;
mod sample;
mod shell;
mod sources;
#[cfg(test)]
mod tests;
mod transfer;
mod unwrap;
mod voxels;
mod without;

use std::sync::Arc;

use glam::DMat4;
use helio_mats::TextureTransform;

use geometry::{Merged, Tag};
pub use without::{read_owners, shown_without, without, write_owners};

use crate::mesh_cache::{
    ImportedSurfaceMaterial, MeshAssetUpload, MeshLocalBounds, MeshMaterialSlot, MeshSection,
};

/// Raised when the output changes for the same input.
pub const VERSION: u32 = 3;

/// The alpha below which there is nothing, in the part of a stand-in with holes.
pub const HOLES: f32 = 0.5;

/// How fine a stand-in is. The defaults are guesses.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BakeSettings {
    /// How far the surface may move, and what is smaller is left away, in metres.
    pub error: f32,
    /// The most triangles. It wins over `error`.
    pub max_triangles: u32,
    /// The most texels along a side of the atlas.
    pub max_atlas: u32,
    pub metres_per_texel: f32,
}

impl Default for BakeSettings {
    fn default() -> Self {
        Self {
            error: 2.0,
            max_triangles: 20_000,
            max_atlas: 2048,
            metres_per_texel: 2.0,
        }
    }
}

/// An RGBA image, eight bits a channel, rows from the top.
#[derive(Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A texture as one slot of a material reads it.
#[derive(Clone, Debug)]
pub struct Layer {
    pub image: Arc<Image>,
    pub transform: TextureTransform,
}

/// What a material looks like: its constants, and the textures that multiply
/// them. Base colour and emissive images are sRGB, the others linear. With an
/// [`alpha_cutoff`](ImportedSurfaceMaterial::alpha_cutoff) it has holes where the
/// base colour's alpha is below that; without one, alpha is not read.
#[derive(Clone, Debug)]
pub struct Surface {
    pub values: ImportedSurfaceMaterial,
    pub base_color: Option<Layer>,
    /// Tangent space, green up.
    pub normal: Option<Layer>,
    pub normal_scale: f32,
    /// Green roughness, blue metallic.
    pub roughness_metallic: Option<Layer>,
    /// Red.
    pub occlusion: Option<Layer>,
    pub occlusion_strength: f32,
    pub emissive: Option<Layer>,
}

impl Surface {
    /// A material of constants only.
    pub fn flat(values: ImportedSurfaceMaterial) -> Self {
        Self {
            values,
            base_color: None,
            normal: None,
            normal_scale: 1.0,
            roughness_metallic: None,
            occlusion: None,
            occlusion_strength: 1.0,
            emissive: None,
        }
    }
}

/// What the material system says of one slot.
#[derive(Clone, Debug)]
pub enum Material {
    Known(Box<Surface>),
    Animated,
    Unknown,
}

#[derive(Clone, Debug)]
pub enum Geometry {
    Static(Arc<MeshAssetUpload>),
    Skinned,
}

/// One object of the square.
#[derive(Clone, Debug)]
pub struct Source {
    pub geometry: Geometry,
    /// One for each material slot of the mesh.
    pub materials: Vec<Arc<Material>>,
    /// From the mesh's axes to the square's, from its corner, in metres.
    pub placement: DMat4,
    pub owners: Owners,
}

/// Which objects a source is of, by their numbers in the square.
#[derive(Clone, Debug)]
pub enum Owners {
    One(u32),
    /// Those of a stand-in below: of each triangle, counted from `first`.
    Many {
        first: u32,
        of: Arc<Vec<u32>>,
    },
}

impl Owners {
    fn first(&self) -> u32 {
        match self {
            Self::One(owner) => *owner,
            Self::Many { first, .. } => *first,
        }
    }

    /// Of the triangle `triangle`, from [`Self::first`].
    fn within(&self, triangle: usize) -> u32 {
        match self {
            Self::One(_) => 0,
            Self::Many { of, .. } => of.get(triangle).copied().unwrap_or(0),
        }
    }
}

/// Why a source is not in the stand-in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Animated,
    UnknownMaterial,
    Skinned,
    /// No triangles, an index past the vertices or a number that is none.
    BrokenMesh,
    /// Its placement flattens it, or is not finite.
    BrokenPlacement,
    /// Smaller than the allowed error: nothing has to stand for it.
    TooSmall,
}

/// The textures of a stand-in. They all have one size.
#[derive(Clone, Debug, PartialEq)]
pub struct Atlas {
    pub base_color: Arc<Image>,
    /// `None` where no source has a normal map.
    pub normal: Option<Arc<Image>>,
    /// Red occlusion, green roughness, blue metallic.
    pub orm: Arc<Image>,
    /// `None` where nothing glows.
    pub emissive: Option<Arc<Image>>,
}

#[derive(Debug)]
pub struct StandIn {
    /// A section with a slot for what is solid and one for what has holes, each
    /// where there is some.
    pub mesh: MeshAssetUpload,
    /// The object that each triangle is of, by its number in the square.
    pub owners: Vec<u32>,
    pub atlas: Option<Atlas>,
    /// How far the result is from what it was made of, in metres, as measured
    /// at points of both. More than asked only where the triangle limit
    /// needed it: then also gaps that the merged surface closes count.
    pub error: f32,
    /// The index of each source that is not in it.
    pub left_out: Vec<(usize, Why)>,
}

impl StandIn {
    /// This stand-in as part of a larger square, placed by `placement`.
    /// `None` for an empty one.
    /// Its objects count from `first` there.
    pub fn as_source(&self, placement: DMat4, first: u32) -> Option<Source> {
        let atlas = self.atlas.as_ref()?;
        let layer = |image: &Arc<Image>| Layer {
            image: image.clone(),
            transform: TextureTransform::IDENTITY,
        };
        let material = |slot: &MeshMaterialSlot| Surface {
            base_color: Some(layer(&atlas.base_color)),
            normal: atlas.normal.as_ref().map(layer),
            roughness_metallic: Some(layer(&atlas.orm)),
            occlusion: Some(layer(&atlas.orm)),
            emissive: atlas.emissive.as_ref().map(layer),
            ..Surface::flat(slot.surface)
        };
        Some(Source {
            geometry: Geometry::Static(Arc::new(self.mesh.clone())),
            materials: (self.mesh.material_slots.iter())
                .map(|slot| Arc::new(Material::Known(Box::new(material(slot)))))
                .collect(),
            placement,
            owners: Owners::Many {
                first,
                of: Arc::new(self.owners.clone()),
            },
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BakeError {
    #[error("the materials do not fit an atlas of {0} texels a side")]
    AtlasTooSmall(u32),
}

/// The stand-in of `sources`.
pub fn bake(sources: &[Source], settings: &BakeSettings) -> Result<StandIn, BakeError> {
    profiling::profile_scope!("Meshes::SquareBake");
    let (kept, left_out) = sources::sort_out(sources, settings);
    let (atlas, surface) = atlas::build(&kept, settings)?;
    let textures = atlas.textures.as_ref();
    let merged = geometry::merge(&kept, &atlas, settings);
    let (mesh, tags, textures, error) = match (merged, textures) {
        (Merged::Over(placed, tags, before), Some(sources)) => {
            let made = remesh::merged(&placed, sources, settings)?;
            // The surface round all of them has no holes.
            let tag = |near: &u32| Tag {
                has_holes: false,
                ..tags[placed.indices[*near as usize * 3] as usize]
            };
            let tags = made.nearest.iter().map(tag).collect();
            (made.mesh, tags, Some(made.atlas), before + made.error)
        }
        (Merged::Fits(mesh, tags, error), _) => (mesh, tags, atlas.textures, error),
        (Merged::Over(mesh, tags, error), None) => {
            let tags = geometry::of_triangles(&mesh, &tags);
            (mesh, tags, None, error)
        }
    };
    Ok(finish(mesh, &tags, textures, surface, error, left_out))
}

fn finish(
    mut mesh: helio_mesh_api::MeshUpload,
    tags: &[Tag],
    textures: Option<Atlas>,
    surface: ImportedSurfaceMaterial,
    error: f32,
    left_out: Vec<(usize, Why)>,
) -> StandIn {
    let mut upload = MeshAssetUpload::default();
    let textures = textures.filter(|_| !mesh.indices.is_empty());
    let mut owners = Vec::new();
    if textures.is_some() {
        let mut indices = Vec::with_capacity(mesh.indices.len());
        for (name, cutoff) in [("stand-in", None), ("stand-in with holes", Some(HOLES))] {
            let first_index = indices.len() as u32;
            let triangles = mesh.indices.as_chunks::<3>().0.iter().zip(tags);
            for (triangle, tag) in triangles.filter(|it| it.1.has_holes == cutoff.is_some()) {
                indices.extend(triangle);
                owners.push(tag.owner);
            }
            if indices.len() as u32 == first_index {
                continue;
            }
            upload.sections.push(MeshSection {
                first_index,
                index_count: indices.len() as u32 - first_index,
                material_slot: upload.material_slots.len() as u32,
            });
            upload.material_slots.push(MeshMaterialSlot {
                source_material: None,
                name: name.into(),
                surface: ImportedSurfaceMaterial {
                    alpha_cutoff: cutoff,
                    ..surface
                },
                material_asset: String::new(),
            });
        }
        mesh.indices = indices;
        upload.bounds = MeshLocalBounds::from_geometry(&mesh).unwrap_or(MeshLocalBounds::EMPTY);
        upload.geometry = mesh;
    }
    StandIn {
        mesh: upload,
        owners,
        atlas: textures,
        error,
        left_out,
    }
}
