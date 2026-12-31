//! The stand-ins of the far places of a level, for the engine's squares
//! (`engine_backend`'s `SquareBakerRegistration`): reads the meshes and
//! materials of a square's objects, has
//! [`square_bake`](meshes_component::square_bake) make one mesh of them, and
//! writes that as an import writes one, so that it loads and draws as any other
//! mesh: a `.mesh`, its images, and a material made of them.
//!
//! Skinned meshes, meshes made while the game runs and the parts of a mesh whose
//! material has holes or blends are not in a stand-in.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use engine_backend::scene::level_streaming::squares::bake::{
    BakedSquare, SquareBaker, SquareBakerRegistration, SquareJob,
};
use engine_fs::virtual_fs;
use glam::DMat4;
use helio_component::{image_files, subsystems::resolve_asset_path};
use helio_mats::TextureTransform;
use helio_mats::asset::SHADER_GRAPH_FILE;
use image::RgbaImage;
use image::imageops::{FilterType, resize};
use meshes_component::components::{StaticMeshComponent, StaticMeshMaterialSlot};
use meshes_component::mesh_cache::{self, ImportedSurfaceMaterial, MeshAssetUpload};
use meshes_component::mesh_files;
use meshes_component::square_bake::{
    self, Atlas, BakeSettings, Geometry, Image, Layer, Material, Source, StandIn, Surface,
};
use plugin_editor_api::{SourceAlpha, SourceFactors, SourceImage, SourceImageRole, SourceSurface};
use pulsar_scene_model::ComponentInstance;

/// Raised when the files differ for the same input.
const VERSION: u32 = 1;
/// How large an error and a texel may look, in radians: about a pixel of a
/// screen 1080 high.
const FINENESS: f64 = 0.0008;
/// The longest side a texture is read at: from so far away no more is seen.
const TEXTURE_SIDE: u32 = 1024;
/// How much of the meshes, and of the materials, a run keeps in memory.
const KEPT_BYTES: usize = 1 << 30;
/// Writes a material from images, as for an imported model.
const MATERIAL_WRITER: &str = "pulsar.shader.material_from_images";

const NAME: &str = "square";
const BASE_COLOR: &str = "base_color.png";
const NORMAL: &str = "normal.png";
const ORM: &str = "orm.png";
const EMISSIVE: &str = "emissive.png";

pub fn registration(origin: &'static str) -> SquareBakerRegistration {
    SquareBakerRegistration {
        origin,
        name: "meshes",
        version: VERSION << 16 | square_bake::VERSION,
        quality: || {
            serde_json::json!({
                "fineness": FINENESS,
                "texture_side": TEXTURE_SIDE,
                "bake": BakeSettings::default(),
            })
        },
        open: |project| {
            Box::new(Baker {
                project: project.to_owned(),
                meshes: Kept::default(),
                materials: Kept::default(),
            })
        },
    }
}

struct Baker {
    project: PathBuf,
    meshes: Kept<Arc<MeshAssetUpload>>,
    materials: Kept<Arc<Material>>,
}

impl SquareBaker for Baker {
    fn assets(&self, component: &ComponentInstance) -> Option<Vec<PathBuf>> {
        let shown = shown_mesh(component)?;
        let mesh = self.file(shown.mesh_asset.as_str());
        let mut files = vec![mesh.clone()];
        // A mesh that cannot be read is told of when it is baked.
        let (_, slots, _) = mesh_cache::read_metadata(&mesh).unwrap_or_default();
        for slot in shown.slots_over(&slots) {
            let asset = slot.effective_material_asset().trim();
            if slot.surface_override.is_some() || asset.is_empty() {
                continue;
            }
            let file = self.file(asset);
            files.push(match virtual_fs::is_dir(&file) {
                true => file.join(SHADER_GRAPH_FILE),
                false => file,
            });
            let imported = factors_of(&slot.imported_surface);
            if let Some(Ok(read)) = asset_export::read_surface(&self.project, asset, &imported) {
                files.extend(read.surface.images.into_iter().map(|image| image.path));
            }
        }
        Some(files)
    }

    fn bake(&self, job: &SquareJob) -> Result<BakedSquare, String> {
        let mut sources = Vec::new();
        let mut problems = Vec::new();
        for (mesh, at) in &job.below {
            sources.extend(read_stand_in(mesh)?.as_source(*at));
        }
        for part in &job.objects {
            for component in part.components {
                sources.extend(self.source(component, part.at, &mut problems));
            }
        }
        // Many objects may show the same broken one.
        problems.sort_unstable();
        problems.dedup();
        let fineness = (job.seen_from * FINENESS) as f32;
        let settings = BakeSettings {
            error: fineness,
            metres_per_texel: fineness,
            ..BakeSettings::default()
        };
        let made = square_bake::bake(&sources, &settings).map_err(|error| error.to_string())?;
        Ok(BakedSquare {
            asset: write_stand_in(job, made)?,
            problems,
        })
    }
}

/// The mesh of a file that `component` shows.
fn shown_mesh(component: &ComponentInstance) -> Option<StaticMeshComponent> {
    let decoded = pulsar_world_registry::instances::decode_record(component).ok()??;
    let shown = *decoded.downcast::<StaticMeshComponent>().ok()?;
    let mesh = &shown.mesh_asset;
    let is_file = mesh.generated_content_id().is_none() && !mesh.as_str().trim().is_empty();
    is_file.then_some(shown)
}

impl Baker {
    fn file(&self, asset: &str) -> PathBuf {
        resolve_asset_path(&self.project, asset)
    }

    /// What `component` shows, if it can be read.
    fn source(
        &self,
        component: &ComponentInstance,
        placement: DMat4,
        problems: &mut Vec<String>,
    ) -> Option<Source> {
        let shown = shown_mesh(component)?;
        let asset = shown.mesh_asset.as_str();
        let size = |mesh: &Arc<MeshAssetUpload>| {
            size_of_val(&*mesh.geometry.vertices) + size_of_val(&*mesh.geometry.indices)
        };
        let mesh = self.meshes.get(asset, size, || {
            let mesh = mesh_files::load_mesh_asset_upload(&self.file(asset));
            mesh.map(Arc::new)
                .ok_or_else(|| format!("the mesh `{asset}` could not be read"))
        });
        let mesh = mesh.map_err(|problem| problems.push(problem)).ok()?;
        let slots = shown.slots_over(&mesh.material_slots);
        let material = |slot| {
            self.material(slot).unwrap_or_else(|problem| {
                problems.push(problem);
                // Its shape is worth more than nothing.
                Arc::new(flat(slot.imported_surface))
            })
        };
        let mut materials: Vec<_> = slots.iter().map(material).collect();
        let is_solid = |it: &Arc<Material>| matches!(**it, Material::Opaque(_));
        let mut mesh = mesh;
        if let Some(solid) = materials.iter().find(|it| is_solid(it)).cloned() {
            // A house stays without its panes.
            let left: Vec<bool> = materials.iter().map(is_solid).collect();
            if left.contains(&false) {
                let some = self.meshes.get(&format!("{asset} {left:?}"), size, || {
                    let mut some = (*mesh).clone();
                    let is_left = |slot| left.get(slot as usize) == Some(&true);
                    some.sections.retain(|it| is_left(it.material_slot));
                    Ok(Arc::new(some))
                });
                mesh = some.ok().filter(|some| !some.sections.is_empty())?;
                materials
                    .iter_mut()
                    .filter(|it| !is_solid(it))
                    .for_each(|it| *it = solid.clone());
            }
        }
        Some(Source {
            materials,
            geometry: Geometry::Static(mesh),
            placement,
        })
    }

    fn material(&self, slot: &StaticMeshMaterialSlot) -> Result<Arc<Material>, String> {
        let asset = slot.effective_material_asset().trim();
        let values = slot.surface_override.unwrap_or(slot.imported_surface);
        if slot.surface_override.is_some() || asset.is_empty() {
            return Ok(Arc::new(flat(values)));
        }
        let size = |material: &Arc<Material>| match &**material {
            Material::Opaque(surface) => layers(surface).map(|it| it.image.rgba.len()).sum(),
            _ => 0,
        };
        let key = format!("{asset} {values:?}");
        self.materials.get(&key, size, || {
            read_material(&self.project, asset, values)
                .map(Arc::new)
                .map_err(|error| format!("the material `{asset}` could not be read: {error}"))
        })
    }
}

fn layers(surface: &Surface) -> impl Iterator<Item = &Layer> {
    [
        &surface.base_color,
        &surface.normal,
        &surface.roughness_metallic,
        &surface.occlusion,
        &surface.emissive,
    ]
    .into_iter()
    .flatten()
}

/// What was read, or why it could not be, until it is too much: then all of it
/// is let go.
struct Kept<T>(Mutex<(HashMap<String, Result<T, String>>, usize)>);

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<T: Clone> Kept<T> {
    fn get(
        &self,
        name: &str,
        size: impl Fn(&T) -> usize,
        read: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let lock = || self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = lock().0.get(name) {
            return known.clone();
        }
        let it = read();
        let mut kept = lock();
        let (known, bytes) = &mut *kept;
        let size = it.as_ref().map_or(0, size);
        if *bytes + size > KEPT_BYTES {
            known.clear();
            *bytes = 0;
        }
        *bytes += size;
        known.insert(name.to_owned(), it.clone());
        it
    }
}

/// What a surface of constants is as a description that others read.
fn factors_of(values: &ImportedSurfaceMaterial) -> SourceFactors {
    let [r, g, b, _] = values.base_color;
    SourceFactors {
        base_color: [r, g, b, values.alpha],
        metallic: values.metallic,
        roughness: values.roughness,
        emissive: values.emissive.map(|it| it * values.emissive_intensity),
        double_sided: values.double_sided,
        alpha: match values.alpha_cutoff {
            Some(cutoff) => SourceAlpha::Mask { cutoff },
            None if values.alpha < 1.0 => SourceAlpha::Blend,
            None => SourceAlpha::Opaque,
        },
        ..SourceFactors::default()
    }
}

/// A material of constants only: without a texture it has no holes.
fn flat(values: ImportedSurfaceMaterial) -> Material {
    if values.alpha < 1.0 {
        return Material::Transparent;
    }
    Material::Opaque(Box::new(Surface::flat(ImportedSurfaceMaterial {
        alpha_cutoff: None,
        ..values
    })))
}

/// The material `asset`, on a slot that the mesh was imported with `imported`.
fn read_material(
    project: &Path,
    asset: &str,
    imported: ImportedSurfaceMaterial,
) -> Result<Material, String> {
    let read = asset_export::read_surface(project, asset, &factors_of(&imported))
        .ok_or("no plugin reads that kind of material")??;
    let factors = read.surface.factors.unwrap_or_default();
    match factors.alpha {
        SourceAlpha::Mask { .. } => return Ok(Material::Masked),
        SourceAlpha::Blend => return Ok(Material::Transparent),
        SourceAlpha::Opaque => {}
    }
    // The second set of UVs is the lightmap's, which a stand-in has not.
    let images = &read.surface.images;
    let image = |role| images.iter().find(|it| it.role == role && it.uv_set == 0);
    let strength = |role| image(role).map_or(1.0, |it| it.strength);
    let roughness = image(SourceImageRole::Roughness);
    let metallic = image(SourceImageRole::Metallic);
    let one = |role| image(role).map(read_layer).transpose();
    Ok(Material::Opaque(Box::new(Surface {
        values: ImportedSurfaceMaterial {
            base_color: factors.base_color,
            roughness: factors.roughness,
            metallic: factors.metallic,
            emissive: factors.emissive,
            emissive_intensity: strength(SourceImageRole::Emissive),
            alpha: 1.0,
            double_sided: factors.double_sided,
            alpha_cutoff: None,
            ..imported
        },
        base_color: one(SourceImageRole::BaseColor)?,
        normal: one(SourceImageRole::Normal)?,
        normal_scale: strength(SourceImageRole::Normal),
        roughness_metallic: match one(SourceImageRole::MetallicRoughness)? {
            Some(layer) => Some(layer),
            None => packed(
                roughness.map(|it| (it, read.roughness_channel)),
                metallic.map(|it| (it, read.metallic_channel)),
            )?,
        },
        occlusion: one(SourceImageRole::Occlusion)?,
        occlusion_strength: strength(SourceImageRole::Occlusion).clamp(0.0, 1.0),
        emissive: one(SourceImageRole::Emissive)?,
    })))
}

fn read_image(path: &Path, longest: u32) -> Result<RgbaImage, String> {
    let read = || {
        let bytes = virtual_fs::read_file(path).map_err(|error| format!("{error:#}"))?;
        image_files::decode_for(&bytes, longest)
    };
    let decoded = read().map_err(|error| format!("{}: {error}", path.display()))?;
    let image = decoded.image;
    let is_small = longest == 0 || image.width().max(image.height()) <= longest;
    Ok(match is_small {
        true => image.to_rgba8(),
        false => image
            .resize(longest, longest, FilterType::Triangle)
            .to_rgba8(),
    })
}

fn layer(source: &SourceImage, image: RgbaImage) -> Layer {
    Layer {
        image: shared(image),
        transform: TextureTransform {
            offset: source.transform.offset,
            scale: source.transform.scale,
            rotation_radians: source.transform.rotation,
        },
    }
}

fn shared(image: RgbaImage) -> Arc<Image> {
    let (width, height) = image.dimensions();
    Arc::new(Image {
        width,
        height,
        rgba: image.into_raw(),
    })
}

fn read_layer(source: &SourceImage) -> Result<Layer, String> {
    let mut image = read_image(&source.path, TEXTURE_SIDE)?;
    if source.green_down {
        for texel in image.pixels_mut() {
            texel.0[1] = 255 - texel.0[1];
        }
    }
    Ok(layer(source, image))
}

/// One image of a roughness and a metalness map, each with the channel it is
/// read from. A map that lies on the mesh otherwise than the first is left out.
fn packed(
    roughness: Option<(&SourceImage, usize)>,
    metallic: Option<(&SourceImage, usize)>,
) -> Result<Option<Layer>, String> {
    let Some((first, _)) = roughness.or(metallic) else {
        return Ok(None);
    };
    let read = |map: Option<(&SourceImage, usize)>| {
        map.filter(|(it, _)| it.transform == first.transform)
            .map(|(it, channel)| {
                read_image(&it.path, TEXTURE_SIDE).map(|image| (image, channel.min(3)))
            })
            .transpose()
    };
    let mut maps: [Option<(RgbaImage, usize)>; 2] = [read(roughness)?, read(metallic)?];
    let sizes = maps.iter().flatten().map(|(image, _)| image.dimensions());
    let (width, height) = sizes.fold((1, 1), |a, b| (a.0.max(b.0), a.1.max(b.1)));
    for (image, _) in maps.iter_mut().flatten() {
        if image.dimensions() != (width, height) {
            *image = resize(image, width, height, FilterType::Triangle);
        }
    }
    let image = RgbaImage::from_fn(width, height, |x, y| {
        let [roughness, metallic] = maps.each_ref().map(|map| {
            let map = map.as_ref();
            map.map_or(255, |(image, channel)| image.get_pixel(x, y).0[*channel])
        });
        image::Rgba([255, roughness, metallic, 255])
    });
    Ok(Some(layer(first, image)))
}

/// What [`write_stand_in`] wrote.
fn read_stand_in(mesh: &Path) -> Result<StandIn, String> {
    let folder = mesh.parent().unwrap_or(Path::new(""));
    let image = |name: &str| read_image(&folder.join(name), 0).map(shared);
    let there = |name: &str| {
        let is_there = virtual_fs::is_file(&folder.join(name));
        is_there.then(|| image(name)).transpose()
    };
    Ok(StandIn {
        mesh: mesh_files::load_mesh_asset_upload(mesh)
            .ok_or_else(|| format!("{} could not be read", mesh.display()))?,
        atlas: Some(Atlas {
            base_color: image(BASE_COLOR)?,
            normal: there(NORMAL)?,
            orm: image(ORM)?,
            emissive: there(EMISSIVE)?,
        }),
        error: 0.0,
        left_out: Vec::new(),
    })
}

/// Write `made` into the folder of `job`: the name of its mesh there, or
/// nothing for one that shows nothing.
fn write_stand_in(job: &SquareJob, made: StandIn) -> Result<Option<String>, String> {
    let StandIn {
        mut mesh, atlas, ..
    } = made;
    let (Some(atlas), Some(slot)) = (atlas, mesh.material_slots.first_mut()) else {
        return Ok(None);
    };
    let name = format!("{NAME}.mesh");
    let file = job.folder.join(&name);
    let mut images = Vec::new();
    let mut write = |name: &str, image: &Image, roles: &[SourceImageRole]| {
        let path = job.folder.join(name);
        write_png(&path, image)?;
        images.extend(
            roles
                .iter()
                .map(|role| SourceImage::new(*role, path.clone())),
        );
        Ok::<_, String>(())
    };
    write(BASE_COLOR, &atlas.base_color, &[SourceImageRole::BaseColor])?;
    if let Some(normal) = &atlas.normal {
        write(NORMAL, normal, &[SourceImageRole::Normal])?;
    }
    let orm = [
        SourceImageRole::MetallicRoughness,
        SourceImageRole::Occlusion,
    ];
    write(ORM, &atlas.orm, &orm)?;
    if let Some(emissive) = &atlas.emissive {
        write(EMISSIVE, emissive, &[SourceImageRole::Emissive])?;
    }
    let surface = SourceSurface {
        slot: 0,
        name: NAME.to_owned(),
        images,
        factors: Some(factors_of(&slot.surface)),
        double_sided: slot.surface.double_sided,
    };
    let writer = [MATERIAL_WRITER.to_owned()];
    let mut missing = Vec::new();
    let (_, materials) = asset_import::companion::run_companions(
        &writer,
        job.project,
        &file,
        &file,
        &[surface],
        &mut missing,
    );
    let (_, material) = materials
        .into_iter()
        .next()
        .ok_or_else(|| match missing.pop() {
            Some(error) => error,
            None => "no enabled plugin writes materials".to_owned(),
        })?;
    slot.material_asset = material;
    mesh_cache::write_mesh_asset(mesh, &file)?;
    Ok(Some(name))
}

fn write_png(path: &Path, image: &Image) -> Result<(), String> {
    let mut bytes = std::io::Cursor::new(Vec::new());
    image::write_buffer_with_format(
        &mut bytes,
        &image.rgba,
        image.width,
        image.height,
        image::ExtendedColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|error| error.to_string())?;
    virtual_fs::save_file(path, bytes.get_ref()).map_err(|error| format!("{error:#}"))
}
