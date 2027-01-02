//! The meshes' model importer (FBX, OBJ, glTF, ...): a static mesh, one
//! mesh per part when the source holds several, or a rigged model's
//! skeletal asset set ([`rig`]). Registered with the engine's import
//! service (`asset_import::ImporterRegistration`).

pub mod gltf_extras;
pub mod instances;
mod placed;
#[cfg(feature = "prepare")]
mod plant;
mod preview;
#[cfg(test)]
mod reimport_tests;
pub mod rig;
pub mod settings;
mod simpler;
pub mod spec_gloss;

use std::path::{Path, PathBuf};

use asset_import::db::ImportOutput;
use asset_import::options::OptionsSchema;
use asset_import::{Imported, ImportedPart, Importer, OptionValues, Previous};
use plugin_editor_api::{
    SourceAlpha, SourceFactors, SourceImage, SourceImageRole, SourceSurface, SourceUvTransform,
};
use serde_json::Value;

use crate::mesh_cache;
use settings::Settings;

pub struct ModelImporter;

impl Importer for ModelImporter {
    fn id(&self) -> &'static str {
        "mesh"
    }
    fn handles(&self, ext: &str) -> bool {
        mesh_cache::is_importable_model(ext)
    }
    fn options_schema(&self, ext: &str) -> Option<OptionsSchema> {
        mesh_cache::options_schema(ext)
    }
    fn asset_path(&self, dir: &Path, source: &Path) -> PathBuf {
        mesh_cache::native_mesh_path(dir, source)
    }
    fn previews(&self) -> bool {
        true
    }
    fn preview(
        &self,
        source: &Path,
        options: &OptionValues,
    ) -> Result<Vec<(String, String)>, String> {
        // The window previews a new import with `auto`: show it as it will be.
        let mut values = mesh_cache::hashmap_from_option_values(
            &mesh_cache::option_values_from_hashmap(options),
        );
        let dir = source.parent().unwrap_or_else(|| Path::new(""));
        self.settle_options(&mut values, &self.asset_path(dir, source), None);
        let scene = mesh_cache::load_import_scene(source, &values, false)?;
        Ok(preview::lines(&scene, &Settings::read(options)))
    }
    fn settle_options(
        &self,
        options: &mut OptionValues,
        asset: &Path,
        earlier: Option<&asset_import::ImportRecord>,
    ) {
        if settings::units_of(options).as_deref() != Some(settings::FILE_UNITS_AUTO) {
            return;
        }
        let earlier = match earlier {
            Some(record) => Some(
                record
                    .options
                    .as_ref()
                    .and_then(mesh_cache::option_values_from_json)
                    .and_then(|options| settings::units_of(&options)),
            ),
            // No record, and yet its files are there.
            None => asset_import::replaced_file(self, asset).map(|_| None),
        };
        let units = settings::settled_units(earlier.as_ref().map(|units| units.as_deref()));
        options.insert(
            helio_asset_compat::FILE_UNITS.to_string(),
            Box::new(units.to_string()),
        );
    }
    fn remedy(&self, problem: &str) -> Option<String> {
        if problem.contains("no sectioned mesh geometry") || problem.contains("no geometry") {
            return Some(
                "The file holds no triangles to import: export the meshes themselves, not only \
                 cameras, lights or empties, and apply modifiers that make the geometry"
                    .into(),
            );
        }
        None
    }
    fn may_write(&self, asset: &Path, file: &Path) -> bool {
        may_write(asset, file)
    }
    fn stored_options(&self, asset: &Path, ext: &str, saved: Option<&Value>) -> OptionValues {
        saved
            .and_then(mesh_cache::option_values_from_json)
            .unwrap_or_else(|| mesh_cache::resolve_options(asset, ext))
    }
    fn serialize_options(&self, options: &OptionValues) -> Value {
        mesh_cache::option_values_to_json(options)
    }
    fn import(
        &self,
        source: &Path,
        asset: &Path,
        options: &OptionValues,
        previous: &Previous,
    ) -> Result<Imported, String> {
        let settings = Settings::read(options);
        // A USD source says which meshes are instances of one another. Keeping
        // that is opt-in, since no level can place the list yet.
        let usd = source
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.to_ascii_lowercase().starts_with("usd"));
        let plant = usd && settings.plant;
        let keep = plant || (usd && settings.keep_instances && !settings.combine_meshes);
        let scene = mesh_cache::load_import_scene(source, options, keep)?;
        let lamps = placed::lamps(&scene);
        let scene_warnings = scene.source_warnings.clone();
        let (surfaces, missing) = surfaces_of(&scene, source, asset, Settings::read(options));
        let skins: Vec<_> = scene.rigs.iter().map(|rig| rig.source_skin).collect();
        let animations = match scene.rigs.is_empty() {
            true => scene.unrigged_animations.join(", "),
            false => String::new(),
        };
        let mut imported = self.write(scene, source, asset, options, previous, plant, surfaces)?;
        imported.missing = missing;
        imported.missing.extend(scene_warnings);
        if !animations.is_empty() {
            imported.missing.push(format!(
                "animations {animations} (turn on \"Node animations\" to keep them)"
            ));
        }
        imported.model = placed::meshes(&imported, &skins, previous.project_root);
        imported.lamps = lamps;
        Ok(imported)
    }
    fn assign_default_materials(
        &self,
        asset: &Path,
        assignments: &[(u32, String)],
    ) -> Result<(), String> {
        assign_default_materials(asset, assignments)
    }
}

impl ModelImporter {
    /// Write the native assets of `scene`, whose materials are `surfaces`.
    fn write(
        &self,
        scene: helio_asset_compat::ConvertedScene,
        source: &Path,
        asset: &Path,
        options: &OptionValues,
        previous: &Previous,
        plant: bool,
        surfaces: Vec<SourceSurface>,
    ) -> Result<Imported, String> {
        let settings = Settings::read(options);
        // A rigged model becomes a linked skeleton, skeletal mesh and
        // animations; anything else is the static mesh it always was.
        if !scene.rigs.is_empty() {
            rig::import_rigs(&scene, asset, previous, surfaces)
        } else {
            if plant && !scene.instances.is_empty() {
                #[cfg(feature = "prepare")]
                return plant::import(&scene, source, asset, options, previous, surfaces);
                #[cfg(not(feature = "prepare"))]
                return Err("a plant is imported by the editor, which this build is not".into());
            }
            if plant {
                tracing::warn!(
                    source = %source.display(),
                    "no mesh of this plant is drawn twice: it has no plant source, and is \
                     cooked from the mesh like any other"
                );
                return mesh_cache::write_static_mesh(scene, asset).map(|asset| Imported {
                    asset,
                    surfaces,
                    ..Default::default()
                });
            }
            if !scene.instances.is_empty() || (scene.parts.len() > 1 && !settings.combine_meshes) {
                return import_parts(&scene, source, asset, previous, surfaces);
            }
            mesh_cache::write_static_mesh(scene, asset).map(|asset| Imported {
                asset,
                surfaces,
                ..Default::default()
            })
        }
    }
}

/// The files an import into `asset` writes without looking whether they are
/// there: the mesh, one `<stem>_<mesh>.mesh` for each mesh of a source with
/// several, and the list of their instances or the plant source. A rigged model's set takes free
/// names. Case is ignored, as some file systems do.
fn may_write(asset: &Path, file: &Path) -> bool {
    let lower = |part: Option<&std::ffi::OsStr>| {
        part.map(|part| part.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    };
    let stem = lower(asset.file_stem());
    let name = lower(file.file_stem());
    let ext = lower(file.extension());
    asset.parent() == file.parent()
        && (ext == "mesh"
            || ext == instances::EXTENSION
            || (ext == helio_clade_format::source::EXTENSION && name == stem))
        && (name == stem || name.starts_with(&format!("{stem}_")))
}

/// Write an image the source holds inside itself into `dir`, as a file a
/// material can name. `None` for a kind of image nothing reads, or a file that
/// cannot be written.
fn write_embedded(
    image: &helio_asset_compat::EmbeddedImage,
    dir: &Path,
    stem: &str,
) -> Option<PathBuf> {
    let extension = match image.data.get(..4)? {
        [0x89, b'P', b'N', b'G'] => "png",
        [0xff, 0xd8, 0xff, _] => "jpg",
        _ => return None,
    };
    engine_fs::virtual_fs::create_dir_all(dir).ok()?;
    let path = dir.join(format!("{stem}_image{}.{extension}", image.image));
    if engine_fs::virtual_fs::read_file(&path).ok().as_deref() != Some(&*image.data) {
        engine_fs::virtual_fs::save_file(&path, &image.data).ok()?;
    }
    Some(path)
}

/// Make each `(slot, material)` the native mesh's default for that slot, for
/// slots that have none: what the user assigned stays.
pub fn assign_default_materials(
    native_asset: &Path,
    assignments: &[(u32, String)],
) -> Result<(), String> {
    if assignments.is_empty() {
        return Ok(());
    }
    match native_asset.extension().and_then(|ext| ext.to_str()) {
        Some("mesh") => {}
        Some(skeletal_assets::skmesh::SKMESH_EXTENSION) => {
            return rig::assign_default_materials(native_asset, assignments);
        }
        _ => return Ok(()),
    }
    let bytes =
        engine_fs::virtual_fs::read_file(native_asset).map_err(|error| error.to_string())?;
    let (decoded, _) = mesh_cache::decode_asset(&bytes)
        .ok_or_else(|| format!("{} is not a valid .mesh", native_asset.display()))?;
    let mut materials: Vec<String> = decoded
        .material_slots
        .iter()
        .map(|slot| slot.material_asset.clone())
        .collect();
    let mut changed = false;
    for (slot, material) in assignments {
        if let Some(current) = materials.get_mut(*slot as usize)
            && current.is_empty()
        {
            *current = material.clone();
            changed = true;
        }
    }
    if changed {
        mesh_cache::set_default_materials(native_asset, &materials)?;
    }
    Ok(())
}

/// A source with several meshes becomes one `.mesh` per mesh, named
/// `<model>_<mesh>.mesh` beside where the single mesh would have gone. The
/// first is the import's primary asset, and every one is recorded as an output
/// named for the mesh it came from, which the next import writes to where
/// that file is by then. A source with instances also gets the
/// list of their placements ([`instances`]).
fn import_parts(
    scene: &helio_asset_compat::ConvertedScene,
    source: &Path,
    asset: &Path,
    previous: &Previous,
    surfaces: Vec<SourceSurface>,
) -> Result<Imported, String> {
    let dir = asset.parent().unwrap_or_else(|| Path::new("."));
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let root = previous.project_root;
    let key = asset_import::db::relative_key(root, source);
    // What other sources made is theirs to write.
    let others: std::collections::HashSet<PathBuf> = asset_import::ImportDb::load(root)
        .records
        .into_iter()
        .filter(|record| record.source != key)
        .flat_map(|record| {
            std::iter::once(record.asset).chain(record.outputs.into_iter().map(|o| o.path))
        })
        .map(|path| root.join(path))
        .collect();
    // The list of placements names its meshes by file name, so they stay
    // beside it.
    let list = previous
        .outputs
        .iter()
        .find(|output| output.kind == instances::OUTPUT_KIND)
        .map(|output| root.join(&output.path))
        .filter(|path| !others.contains(path))
        .unwrap_or_else(|| dir.join(format!("{stem}.{}", instances::EXTENSION)));
    let list_dir = list.parent().unwrap_or(dir);
    let placed = !scene.instances.is_empty();
    let earlier: Vec<(String, PathBuf)> = previous
        .outputs
        .iter()
        .filter(|output| output.kind == "mesh")
        .filter_map(|output| Some((output.source_name.clone()?, root.join(&output.path))))
        .filter(|(_, path)| !placed || path.parent() == Some(list_dir))
        .collect();
    let new_dir = if placed { list_dir } else { dir };
    let written = mesh_cache::write_mesh_parts(scene, new_dir, stem, &earlier, &others)?;
    let parts: Vec<ImportedPart> = written
        .iter()
        .map(|part| ImportedPart {
            asset: part.path.clone(),
            slots: part
                .source_materials
                .iter()
                .map(|material| material.map(|index| index as u32))
                .collect(),
        })
        .collect();
    // The first mesh is listed too: the next import finds it by its name.
    let mut outputs: Vec<ImportOutput> = written
        .iter()
        .map(|part| ImportOutput {
            path: asset_import::db::relative_key(previous.project_root, &part.path),
            kind: "mesh".to_string(),
            id: None,
            source_name: Some(part.name.clone()),
            source_skin: None,
        })
        .collect();
    if placed {
        if let Err(error) = instances::write(&list, &written, &scene.instances) {
            mesh_cache::remove_new_parts(&written);
            return Err(error);
        }
        outputs.push(ImportOutput {
            path: asset_import::db::relative_key(root, &list),
            kind: instances::OUTPUT_KIND.to_string(),
            id: None,
            source_name: None,
            source_skin: None,
        });
    }
    Ok(Imported {
        asset: written[0].path.clone(),
        outputs,
        surfaces,
        parts,
        ..Default::default()
    })
}

/// What the image in a source slot is for: nothing the materials import, or
/// one or (a packed map) several roles.
fn roles_of(
    semantic: helio_asset_compat::TextureSemantic,
    settings: Settings,
) -> &'static [SourceImageRole] {
    use helio_asset_compat::TextureSemantic as T;
    match semantic {
        T::BaseColor => &[SourceImageRole::BaseColor],
        T::Normal => &[SourceImageRole::Normal],
        T::MetallicRoughness => &[SourceImageRole::MetallicRoughness],
        T::Occlusion => &[SourceImageRole::Occlusion],
        T::Emissive => &[SourceImageRole::Emissive],
        T::SpecularColor if settings.specular_is_orm => &[
            SourceImageRole::MetallicRoughness,
            SourceImageRole::Occlusion,
        ],
        T::SpecularColor | T::SpecularWeight => &[],
    }
}

/// The constants of a glTF material, which says all there is to say.
fn factors_of(
    factors: helio_asset_compat::MaterialFactors,
    extras: &helio_asset_compat::gltf_materials::MaterialExtras,
) -> SourceFactors {
    use helio_asset_compat::MaterialCoverage as C;
    SourceFactors {
        // A glass volume's absorption is the renderer's (by the thickness
        // the light crosses), not baked into the colour.
        base_color: factors.base_color,
        metallic: factors.metallic,
        roughness: factors.roughness,
        // The emissive strength extension multiplies the factor.
        emissive: factors.emissive.map(|c| c * extras.emissive_strength),
        transmission: extras.transmission,
        specular_transmission: extras.specular_transmission,
        ior: extras.ior,
        thickness: extras.thickness,
        attenuation_color: extras.attenuation_color,
        attenuation_distance: extras.attenuation_distance,
        double_sided: extras.double_sided,
        sheen_color: extras.sheen_color,
        sheen_roughness: extras.sheen_roughness,
        unlit: extras.unlit,
        specular_color: extras.specular_color,
        specular_weight: extras.specular_weight,
        clearcoat: extras.clearcoat,
        clearcoat_roughness: extras.clearcoat_roughness,
        // The surface says it for every format.
        vertex_colors: false,
        alpha: match factors.coverage {
            C::Opaque => SourceAlpha::Opaque,
            C::Mask { cutoff } => SourceAlpha::Mask { cutoff },
            C::Blend => SourceAlpha::Blend,
        },
    }
}

/// The source's materials as neutral surfaces: the images their texture
/// slots name, each with its slot's UV set and UV transform. A glTF material
/// is complete as written, so it carries its constants too; for other
/// formats, images next to the model named after the material fill the roles
/// the file leaves empty. Slot `i` is source material `i` (the native mesh's
/// slot `i` where the source became one mesh). Also what of them the import does
/// without, for the user to read.
fn surfaces_of(
    scene: &helio_asset_compat::ConvertedScene,
    source: &Path,
    asset: &Path,
    settings: Settings,
) -> (Vec<SourceSurface>, Vec<String>) {
    let mut missing: Vec<String> = Vec::new();
    // What the loader leaves of a glTF: the extensions a surface keeps and
    // the images the document holds itself.
    let document = gltf_extras::GltfDocument::read(source);
    let complete = source
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gltf") || ext.eq_ignore_ascii_case("glb"));
    let nearby = if complete {
        Vec::new()
    } else {
        asset_import::companion::nearby_images(source)
    };
    let model_stem = source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default();
    let only_surface = scene.material_sources.len() == 1;
    // A USD says sidedness on the mesh, which the loader gives the material
    // that mesh draws. FBX and OBJ cannot say it, and a glTF's is among its
    // constants.
    let states_sidedness = source
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.to_ascii_lowercase().starts_with("usd"));
    let surfaces = scene
        .material_sources
        .iter()
        .enumerate()
        .map(|(slot, material)| {
            let of_material = match material.name.is_empty() {
                true => format!("material {}", slot + 1),
                false => format!("material {}", material.name),
            };
            let mut surface = SourceSurface {
                slot: slot as u32,
                name: material.name.clone(),
                images: material
                    .images
                    .iter()
                    .flat_map(|image| {
                        roles_of(image.semantic, settings)
                            .iter()
                            .map(move |&role| SourceImage {
                                role,
                                path: image.path.clone(),
                                uv_set: image.uv_channel,
                                // The slot's `KHR_texture_transform`, in the
                                // convention the import contract shares.
                                transform: SourceUvTransform {
                                    offset: image.transform.offset,
                                    scale: image.transform.scale,
                                    rotation: image.transform.rotation_radians,
                                },
                                green_down: false,
                                strength: 1.0,
                            })
                    })
                    .collect(),
                factors: None,
                double_sided: states_sidedness
                    && scene.materials.get(slot).is_some_and(|material| {
                        material.gpu.flags & helio_mats::FLAG_DOUBLE_SIDED != 0
                    }),
                vertex_colors: scene.materials.get(slot).is_some_and(|material| {
                    material.gpu.flags & helio_mats::FLAG_VERTEX_COLOR != 0
                }),
            };
            // A glTF's own images are read from the document, below.
            if !complete {
                let images_dir = asset
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("{model_stem}_images"));
                for image in scene.embedded_images.iter().filter(|i| i.material == slot) {
                    let Some(path) = write_embedded(image, &images_dir, model_stem) else {
                        continue;
                    };
                    for &role in roles_of(image.semantic, settings) {
                        surface.images.push(SourceImage {
                            role,
                            path: path.clone(),
                            uv_set: image.uv_channel,
                            transform: SourceUvTransform {
                                offset: image.transform.offset,
                                scale: image.transform.scale,
                                rotation: image.transform.rotation_radians,
                            },
                            green_down: false,
                            strength: 1.0,
                        });
                    }
                }
            }
            if complete {
                let extras = document
                    .as_ref()
                    .map(|document| document.material(slot))
                    .unwrap_or_default();
                if !extras.unsupported.is_empty() {
                    let layers = extras.unsupported.join(", ");
                    missing.push(format!(
                        "{layers} of {of_material}, which has no counterpart"
                    ));
                }
                let mut factors = factors_of(material.factors, &extras);
                // A specular-glossiness material (the loader reads none of it):
                // converted to metallic-roughness, per texel where it has
                // textures (`spec_gloss`).
                if let Some(sg) = document.as_ref().and_then(|d| d.spec_gloss(slot)) {
                    let dir = asset.parent().unwrap_or_else(|| Path::new("."));
                    let images_dir = dir.join(format!("{model_stem}_images"));
                    let resolve = |t: &Option<gltf_extras::SpecGlossTexture>| -> Option<PathBuf> {
                        let t = t.as_ref()?;
                        match (&t.file, &document) {
                            (Some(file), _) => {
                                Some(source.parent().unwrap_or_else(|| Path::new(".")).join(file))
                            }
                            (None, Some(document)) => gltf_extras::write_embedded_image(
                                document,
                                t.image,
                                &images_dir,
                                model_stem,
                            ),
                            _ => None,
                        }
                    };
                    let diffuse_image = resolve(&sg.texture);
                    let specular_image = resolve(&sg.specular_texture);
                    for (texture, file) in [
                        (&sg.texture, &diffuse_image),
                        (&sg.specular_texture, &specular_image),
                    ] {
                        let Some(texture) = texture else {
                            continue;
                        };
                        let found = file.as_ref().is_some_and(|file| {
                            engine_fs::virtual_fs::exists(file).unwrap_or(false)
                        });
                        if !found {
                            let name = match &texture.file {
                                Some(file) => file.display().to_string(),
                                None => format!("image {}", texture.image + 1),
                            };
                            missing.push(format!("texture {name} of {of_material}"));
                        }
                    }
                    let inputs = spec_gloss::Inputs {
                        diffuse_image: diffuse_image.as_deref(),
                        specular_image: specular_image.as_deref(),
                        diffuse_factor: sg.diffuse,
                        specular_factor: sg.specular,
                        glossiness_factor: sg.glossiness,
                    };
                    let uv_set = sg
                        .texture
                        .as_ref()
                        .or(sg.specular_texture.as_ref())
                        .map_or(0, |t| t.uv_set);
                    let identity = SourceUvTransform {
                        offset: [0.0, 0.0],
                        scale: [1.0, 1.0],
                        rotation: 0.0,
                    };
                    if diffuse_image.is_some() || specular_image.is_some() {
                        let stem = format!("{model_stem}_{}", file_name_safe(&material.name));
                        if let Some((base, orm)) =
                            spec_gloss::write_textures(&inputs, &images_dir, &stem)
                        {
                            surface.images.retain(|i| {
                                i.role != SourceImageRole::BaseColor
                                    && i.role != SourceImageRole::MetallicRoughness
                            });
                            for (role, path) in [
                                (SourceImageRole::BaseColor, base),
                                (SourceImageRole::MetallicRoughness, orm),
                            ] {
                                surface.images.push(SourceImage {
                                    role,
                                    path,
                                    uv_set,
                                    transform: identity,
                                    green_down: false,
                                    strength: 1.0,
                                });
                            }
                            // The textures carry the colour, metal and roughness.
                            factors.base_color = [1.0, 1.0, 1.0, factors.base_color[3]];
                            factors.metallic = 1.0;
                            factors.roughness = 1.0;
                        }
                    } else {
                        let (color, metallic, roughness) = spec_gloss::convert(
                            [sg.diffuse[0], sg.diffuse[1], sg.diffuse[2]],
                            sg.specular,
                            sg.glossiness,
                        );
                        factors.base_color = [color[0], color[1], color[2], sg.diffuse[3]];
                        factors.metallic = metallic;
                        factors.roughness = roughness;
                    }
                }
                // Glass's transmission by texel (`SourceImageRole::Transmission`).
                if factors.specular_transmission > 0.0 {
                    let dir = asset.parent().unwrap_or_else(|| Path::new("."));
                    if let Some(path) = document.as_ref().and_then(|document| {
                        document.transmission_image(
                            slot,
                            &dir.join(format!("{model_stem}_images")),
                            model_stem,
                        )
                    }) {
                        surface.images.push(SourceImage {
                            role: SourceImageRole::Transmission,
                            path,
                            uv_set: 0,
                            transform: SourceUvTransform {
                                offset: [0.0, 0.0],
                                scale: [1.0, 1.0],
                                rotation: 0.0,
                            },
                            green_down: false,
                            strength: 1.0,
                        });
                    }
                }
                surface.factors = Some(factors);
                // Images the document holds itself (a `.glb`'s binary
                // chunk, a data URI) for the roles the loader found no file
                // for: written beside the native asset and wired like files.
                if let Some(document) = &document {
                    for embedded in document.embedded_slots(slot) {
                        let has = surface.images.iter().any(|i| i.role == embedded.role);
                        if has {
                            continue;
                        }
                        let dir = asset.parent().unwrap_or_else(|| Path::new("."));
                        let Some(path) = gltf_extras::write_embedded_image(
                            document,
                            embedded.image,
                            &dir.join(format!("{model_stem}_images")),
                            model_stem,
                        ) else {
                            // Said below, with the others the surface lacks.
                            continue;
                        };
                        surface.images.push(SourceImage {
                            role: embedded.role,
                            path,
                            uv_set: embedded.uv_set,
                            transform: SourceUvTransform {
                                offset: embedded.offset,
                                scale: embedded.scale,
                                rotation: embedded.rotation,
                            },
                            green_down: false,
                            strength: 1.0,
                        });
                    }
                }
            }
            asset_import::companion::complete_from_siblings(
                &mut surface,
                model_stem,
                only_surface,
                &nearby,
            );
            for (semantic, name) in &material.missing {
                let lacks = roles_of(*semantic, settings).iter().any(|&role| {
                    !surface
                        .images
                        .iter()
                        .any(|image| asset_import::companion::covers(image.role, role))
                });
                let text = format!("texture {name} of {of_material}");
                if lacks && !missing.contains(&text) {
                    missing.push(text);
                }
            }
            for image in &mut surface.images {
                image.green_down =
                    settings.normals_green_down && image.role == SourceImageRole::Normal;
                if image.role == SourceImageRole::Emissive {
                    image.strength = settings.emissive_strength;
                }
            }
            surface
        })
        .collect();
    (surfaces, missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A one-triangle `.glb` whose only material states a transmissive,
    /// strongly emissive surface with a base colour image held in the binary
    /// chunk, and whose `extensionsRequired` lists a layer extension the
    /// loader refuses.
    fn glb() -> Vec<u8> {
        let png = [
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, b'I', b'H', b'D', b'R',
            0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 0x1f, 0x15, 0xc4, 0x89, 0, 0, 0, 0x0d, b'I',
            b'D', b'A', b'T', 0x78, 0x9c, 0x63, 0xf8, 0xff, 0xff, 0x3f, 0, 0x05, 0xfe, 0x02, 0xfe,
            0xdc, 0xcc, 0x59, 0xe7, 0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
        ];
        let mut bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let image_at = bin.len();
        bin.extend_from_slice(&png);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_emissive_strength", "KHR_materials_clearcoat"],
            "extensionsRequired": ["KHR_materials_clearcoat"],
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                           "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": image_at, "byteLength": png.len()}
            ],
            "buffers": [{"byteLength": bin.len()}],
            "images": [{"bufferView": 1, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [{
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                "emissiveFactor": [0.5, 0.25, 0.0],
                "extensions": {
                    "KHR_materials_transmission": {"transmissionFactor": 0.5},
                    "KHR_materials_emissive_strength": {"emissiveStrength": 4.0},
                    "KHR_materials_clearcoat": {"clearcoatFactor": 1.0}
                }
            }]
        });
        let mut json = serde_json::to_vec(&json).unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    /// A glTF that requires a layer extension loads, its embedded image is
    /// written beside the native asset and wired as the base colour, and the
    /// emissive strength and transmission reach the surface's constants.
    #[test]
    fn a_glb_with_layers_and_embedded_images_imports_them() {
        let dir = std::env::temp_dir().join(format!("pulsar_import_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("glass.glb");
        std::fs::write(&source, glb()).unwrap();
        let scene = crate::mesh_cache::load_model_scene(&source, &HashMap::new())
            .expect("a layer-only requirement does not fail the load");
        let (surfaces, missing) = surfaces_of(
            &scene,
            &source,
            &dir.join("glass.mesh"),
            Settings::default(),
        );
        assert_eq!(missing, Vec::<String>::new());
        let surface = &surfaces[0];
        let factors = surface.factors.expect("a glTF states its constants");
        assert_eq!(factors.specular_transmission, 0.5);
        assert_eq!(factors.transmission, 0.0);
        assert_eq!(factors.emissive, [2.0, 1.0, 0.0]);
        let base = surface
            .images
            .iter()
            .find(|image| image.role == SourceImageRole::BaseColor)
            .expect("the embedded base colour image is wired");
        assert!(base.path.is_file(), "{}", base.path.display());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod sidedness_tests {
    use super::*;

    /// Two meshes bound to one material, one of them double sided.
    const LEAVES: &str = r#"#usda 1.0
def Material "Leaf" {}
def Mesh "Front" {
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    uniform bool doubleSided = 1
    rel material:binding = </Leaf>
}
def Mesh "Back" {
    point3f[] points = [(0, 0, 1), (1, 0, 1), (0, 1, 1)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    rel material:binding = </Leaf>
}
"#;

    #[test]
    fn a_usd_meshs_sidedness_reaches_its_slot_and_surface() {
        let dir = std::env::temp_dir().join(format!("pulsar_usd_sided_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("leaves.usda");
        std::fs::write(&source, LEAVES).unwrap();
        let previous = Previous {
            project_root: &dir,
            outputs: &[],
        };
        let imported = ModelImporter
            .import(
                &source,
                &dir.join("leaves.mesh"),
                &OptionValues::new(),
                &previous,
            )
            .unwrap();

        assert_eq!(imported.parts.len(), 2);
        for part in &imported.parts {
            let front = part.asset.to_string_lossy().contains("Front");
            let bytes = std::fs::read(&part.asset).unwrap();
            let (mesh, _) = mesh_cache::decode_asset(&bytes).unwrap();
            assert_eq!(mesh.material_slots[0].surface.double_sided, front);
            let slot = part.slots[0].expect("the mesh has a material");
            let surface = imported.surfaces.iter().find(|s| s.slot == slot).unwrap();
            assert_eq!(surface.double_sided, front, "{}", surface.name);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn file_name_safe(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

#[cfg(test)]
mod may_write_tests {
    use super::*;

    #[test]
    fn an_import_may_write_the_mesh_its_parts_and_their_instances() {
        let asset = Path::new("models/Chair.mesh");
        for file in [
            "chair.mesh",
            "Chair_leg.mesh",
            "Chair.meshinstances",
            "Chair.plantsrc",
        ] {
            assert!(may_write(asset, &asset.with_file_name(file)), "{file}");
        }
        for file in [
            "Chair_wood.png",
            "Chairs.mesh",
            "Chair.fbx",
            "Chair.material",
        ] {
            assert!(!may_write(asset, &asset.with_file_name(file)), "{file}");
        }
        assert!(!may_write(asset, Path::new("other/Chair.mesh")));
    }
}
