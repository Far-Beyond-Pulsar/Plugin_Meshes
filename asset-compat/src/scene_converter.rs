//! SolidRS Scene → Helio GPU structures conversion orchestrator.

use std::collections::HashMap;

use helio_mats::TextureUpload;
use helio_mesh_api::PackedVertex;
use solid_rs::Scene;

use crate::material_converter::{ConvertedMaterial, ConvertedTextureRef, convert_material};
use crate::texture_loader::{TextureSemantic, load_texture_upload};
use crate::{CameraData, Result, camera_converter, light_converter, mesh_converter};

/// Build a high-res checkerboard fallback matching the common game-engine style:
///   • 1024×1024, 8×8 grid of 128px tiles, 3px deep grout groove
///   • Tiles curve smoothly down into the groove (cosine easing over 12px)
///   • Normal map encodes the curved depression geometry
///   • Light tiles ~195 (metallic silver), ±3 noise
///   • Dark tiles ~55 (graphite), ±15 fine grain noise
fn fallback_texture(semantic: TextureSemantic) -> helio_mats::TextureUpload {
    let srgb = semantic.is_srgb();

    // Flat neutral for channels that don't need a visual pattern.
    match semantic {
        TextureSemantic::MetallicRoughness
        | TextureSemantic::Occlusion
        | TextureSemantic::SpecularWeight => {
            return helio_mats::TextureUpload::rgba8(
                format!("fallback-{}", semantic.suffix()),
                1,
                1,
                false,
                vec![255, 255, 255, 255],
                helio_mats::TextureSamplerDesc::default(),
            );
        }
        _ => {}
    }

    const SIZE: u32 = 1024;
    const TILE: u32 = 256; // 8×8 grid of 128px tiles
    const GROUT: u32 = 1; // 1px hairline groove (each boundary pixel)
    const CURVE: u32 = 5; // pixels over which tile curves down into groove

    let is_normal = semantic == TextureSemantic::Normal;

    // Deterministic position-keyed hash (no sequential state).
    let hash = |x: u32, y: u32| -> u8 {
        let mut h = x
            .wrapping_mul(2246822519_u32)
            .wrapping_add(y.wrapping_mul(3266489917_u32));
        h ^= h >> 13;
        h = h.wrapping_mul(1274126177_u32);
        h ^= h >> 16;
        (h & 0xFF) as u8
    };

    // Smooth cosine curve: returns 0.0 at groove edge, 1.0 at tile centre.
    // `edge` = pixel distance from nearest tile boundary (clamped to GROUT+CURVE).
    let curve_t = |edge: u32| -> f32 {
        if edge < GROUT {
            return 0.0;
        }
        let d = (edge - GROUT).min(CURVE) as f32 / CURVE as f32;
        // cosine ease-in: starts steep, flattens out
        (1.0 - (d * std::f32::consts::PI).cos()) * 0.5
    };

    // Groove depth factor (0=groove bottom, 1=flat tile centre) used for colour darkening.
    // In the curve zone it follows the same cosine profile.
    let depth_factor = |edge: u32| -> f32 { curve_t(edge) };

    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let tx = x % TILE;
            let ty = y % TILE;
            let checker = ((x / TILE) + (y / TILE)).is_multiple_of(2);

            let edge_x = tx.min(TILE - 1 - tx);
            let edge_y = ty.min(TILE - 1 - ty);
            let edge = edge_x.min(edge_y);

            if is_normal {
                // ── Normal map: curved ramp into groove ───────────────────────
                let pixel: [u8; 4] = if edge < GROUT {
                    // Groove floor — angled strongly downward.
                    [128, 128, 100, 255]
                } else if edge < GROUT + CURVE {
                    // Curved slope: derivative of cosine ease = sin, gives the
                    // tangent angle at this point on the ramp.
                    let d = (edge - GROUT) as f32 / CURVE as f32;
                    // slope steepness: sin(π·d) peaks at midpoint, zero at ends.
                    let slope = (d * std::f32::consts::PI).sin() * 0.85;
                    let (nx, ny) = if edge_x <= edge_y {
                        let sign = if tx < TILE / 2 { 1.0_f32 } else { -1.0 };
                        (sign * slope, 0.0_f32)
                    } else {
                        let sign = if ty < TILE / 2 { 1.0_f32 } else { -1.0 };
                        (0.0_f32, sign * slope)
                    };
                    let nz = (1.0 - nx * nx - ny * ny).max(0.001).sqrt();
                    [
                        (128.0 + nx * 127.0).clamp(0.0, 255.0) as u8,
                        (128.0 + ny * 127.0).clamp(0.0, 255.0) as u8,
                        (nz * 255.0).clamp(0.0, 255.0) as u8,
                        255,
                    ]
                } else {
                    [128, 128, 255, 255] // flat tile centre
                };
                data.extend_from_slice(&pixel);
            } else {
                // ── Base colour / emissive / specular colour ──────────────────
                let df = depth_factor(edge);

                let v: u8 = if edge < GROUT {
                    // Groove — very dark (near-black pit).
                    5
                } else {
                    let flat_v: i16 = if checker {
                        // Light tile: metallic silver, minimal noise.
                        let n = (hash(x, y) & 0x07) as i16 - 3;
                        195 + n
                    } else {
                        // Dark tile: graphite with fine grain.
                        let n = (hash(x ^ 0xA5A5, y ^ 0x5A5A) & 0x1F) as i16 - 15;
                        55 + n
                    };
                    // Darken toward groove by depth factor.
                    let darkened = (flat_v as f32 * df + 5.0 * (1.0 - df)) as i16;
                    darkened.clamp(0, 255) as u8
                };
                data.extend_from_slice(&[v, v, v, 255]);
            }
        }
    }

    helio_mats::TextureUpload::rgba8(
        format!("fallback-{}", semantic.suffix()),
        SIZE,
        SIZE,
        srgb,
        data,
        helio_mats::TextureSamplerDesc::default(),
    )
}

/// An image file one of a source material's texture slots names, located on
/// disk, with how the slot reads it: its UV set and its UV transform (glTF
/// `KHR_texture_transform`, `helio_mats::TextureTransform`), as the
/// material rows take them ([`crate::ConvertedMaterial::texture_data`]).
#[derive(Debug, Clone)]
pub struct MaterialImage {
    pub semantic: TextureSemantic,
    pub path: std::path::PathBuf,
    pub uv_channel: u32,
    pub transform: helio_mats::TextureTransform,
}

/// How a source material covers what is behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaterialCoverage {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// The constants a source material states, as the file states them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialFactors {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub coverage: MaterialCoverage,
}

/// A source material: its name, its constants and the image files its texture
/// slots name.
#[derive(Debug, Clone)]
pub struct MaterialSource {
    pub name: String,
    pub factors: MaterialFactors,
    pub images: Vec<MaterialImage>,
    /// What its texture slots name that is no file here: one that was not found
    /// (as the source names it), or an image inside the source (its name there).
    pub missing: Vec<(TextureSemantic, String)>,
}

fn material_factors(material: &solid_rs::scene::Material) -> MaterialFactors {
    use solid_rs::scene::AlphaMode;
    let color = material.base_color_factor;
    let emissive = material.emissive_factor;
    MaterialFactors {
        base_color: [color.x, color.y, color.z, color.w],
        metallic: material.metallic_factor,
        roughness: material.roughness_factor,
        emissive: [emissive.x, emissive.y, emissive.z],
        coverage: match material.alpha_mode {
            AlphaMode::Opaque => MaterialCoverage::Opaque,
            AlphaMode::Mask => MaterialCoverage::Mask {
                cutoff: material.alpha_cutoff,
            },
            AlphaMode::Blend => MaterialCoverage::Blend,
        },
    }
}

/// The texture slots `material` fills.
fn texture_slots(
    material: &solid_rs::scene::Material,
) -> impl Iterator<Item = (TextureSemantic, &solid_rs::scene::TextureRef)> {
    [
        (TextureSemantic::BaseColor, &material.base_color_texture),
        (TextureSemantic::Normal, &material.normal_texture),
        (
            TextureSemantic::MetallicRoughness,
            &material.metallic_roughness_texture,
        ),
        (TextureSemantic::Occlusion, &material.occlusion_texture),
        (TextureSemantic::Emissive, &material.emissive_texture),
        (
            TextureSemantic::SpecularColor,
            &material.specular_color_texture,
        ),
    ]
    .into_iter()
    .filter_map(|(semantic, slot)| Some((semantic, slot.as_ref()?)))
}

/// The name and located image files of each source material, parallel to
/// `scene.materials`.
fn collect_material_sources(scene: &Scene, base_dir: &std::path::Path) -> Vec<MaterialSource> {
    scene
        .materials
        .iter()
        .map(|material| {
            let mut source = MaterialSource {
                name: material.name.clone(),
                factors: material_factors(material),
                images: Vec::new(),
                missing: Vec::new(),
            };
            for (semantic, texture) in texture_slots(material) {
                let index = texture.texture_index;
                let Some(path) = crate::texture_loader::locate_texture_file(scene, index, base_dir)
                else {
                    let name = crate::texture_loader::texture_name(scene, index);
                    source.missing.push((semantic, name));
                    continue;
                };
                let read = crate::material_converter::convert_texture_ref(texture, semantic);
                source.images.push(MaterialImage {
                    semantic,
                    path,
                    uv_channel: read.uv_channel,
                    transform: read.transform,
                });
            }
            source
        })
        .collect()
}

/// An image a source holds inside itself (a `.usdz` or a binary FBX), which a
/// material slot draws. [`MaterialSource::images`] names only files.
#[derive(Debug, Clone)]
pub struct EmbeddedImage {
    /// The index in [`ConvertedScene::material_sources`].
    pub material: usize,
    pub semantic: TextureSemantic,
    /// The image's place in the source: slots that share it have the same one.
    pub image: usize,
    pub mime_type: String,
    pub data: std::sync::Arc<[u8]>,
    pub uv_channel: u32,
    pub transform: helio_mats::TextureTransform,
}

fn embedded_images(scene: &Scene, base_dir: &std::path::Path) -> Vec<EmbeddedImage> {
    let mut found = Vec::new();
    let mut read: std::collections::HashMap<usize, std::sync::Arc<[u8]>> = Default::default();
    for (material, source) in scene.materials.iter().enumerate() {
        for (semantic, texture) in texture_slots(source) {
            let index = texture.texture_index;
            if crate::texture_loader::locate_texture_file(scene, index, base_dir).is_some() {
                continue;
            }
            let Some(image) = scene.textures.get(index).map(|texture| texture.image_index) else {
                continue;
            };
            let Some(solid_rs::scene::ImageSource::Embedded { mime_type, data }) =
                scene.images.get(image).map(|image| &image.source)
            else {
                continue;
            };
            if data.is_empty() {
                continue;
            }
            let read_ref = crate::material_converter::convert_texture_ref(texture, semantic);
            found.push(EmbeddedImage {
                material,
                semantic,
                image,
                mime_type: mime_type.clone(),
                data: read
                    .entry(image)
                    .or_insert_with(|| data.as_slice().into())
                    .clone(),
                uv_channel: read_ref.uv_channel,
                transform: read_ref.transform,
            });
        }
    }
    found
}

/// What the loader says it left out of a source (a USD stage's warnings).
fn source_warnings(scene: &Scene) -> Vec<String> {
    let warnings = scene.metadata.extra.get("usd.warnings");
    warnings
        .and_then(|warnings| warnings.as_str())
        .map(|text| text.split("; ").map(str::to_string).collect())
        .unwrap_or_default()
}

/// Converted scene data ready for GPU upload.
pub struct ConvertedScene {
    pub name: String,
    pub meshes: Vec<ConvertedMesh>,
    pub textures: Vec<TextureUpload>,
    pub materials: Vec<ConvertedMaterial>,
    /// The source name and image files of each of `materials`.
    pub material_sources: Vec<MaterialSource>,
    pub lights: Vec<helio_light_api::GpuLight>,
    /// What the source says of each of `lights` that its row cannot.
    pub light_sources: Vec<LightSource>,
    pub cameras: Vec<CameraData>,
    /// Populated instead of `meshes` when [`crate::LoadConfig::merge_meshes`] is true.
    /// One section per unique material; all sections share one vertex buffer.
    pub sectioned_mesh: Option<ConvertedSectionedMesh>,
    /// Populated alongside `sectioned_mesh` when merging: the same geometry
    /// split by source mesh and node instance, each part with its node
    /// transform baked in and its own sections. A scene with several meshes
    /// has several parts; their sections index the shared `materials`.
    pub parts: Vec<ConvertedSectionedMesh>,
    /// The skeleton, skin weights and animations, when the source has a skinned
    /// mesh, or moving nodes and [`crate::LoadConfig::rig_node_animations`].
    /// The static `meshes` / `sectioned_mesh` above are produced as before
    /// either way.
    pub rigs: Vec<crate::ImportedRig>,
    /// The images held inside the source that its materials draw.
    pub embedded_images: Vec<EmbeddedImage>,
    /// What of the source the loader left out, for the user to read.
    pub source_warnings: Vec<String>,
    /// The animations that move what a source without a rig draws.
    pub unrigged_animations: Vec<String>,
    /// Where each of `parts` is drawn, when [`crate::LoadConfig::keep_instances`]
    /// kept instances: the parts are then each mesh once, in its own space,
    /// and `meshes` and `sectioned_mesh` are empty. Empty otherwise.
    pub instances: Vec<MeshInstance>,
}

/// What a source says of one of [`ConvertedScene::lights`] beside its row.
#[derive(Debug, Clone, PartialEq)]
pub struct LightSource {
    /// The names of the nodes from the scene's root to the light's own, with
    /// `/` between them: the same each time the source is read, and unlike any
    /// other light's.
    pub key: String,
    /// The range the source gives, in the import's units. The row has a
    /// default where it gives none.
    pub range: Option<f32>,
}

/// One placement of a mesh of [`ConvertedScene::parts`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshInstance {
    /// Index into [`ConvertedScene::parts`].
    pub part: usize,
    /// Part space to scene space, in the import's units.
    pub transform: glam::Mat4,
}

/// Most placements [`crate::LoadConfig::keep_instances`] returns.
pub const MAX_INSTANCES: usize = 1_000_000;

/// The world transform and skin of every node drawing each mesh.
fn mesh_placements(scene: &Scene) -> HashMap<usize, Vec<(glam::Mat4, Option<usize>)>> {
    placements(scene, |node| Some((node.mesh?, node.skin)))
}

/// The scene's lights, one for each node that has one, and what the source
/// says of each. A light on no node stands at the origin, unturned.
fn placed_lights(
    scene: &Scene,
    config: &crate::LoadConfig,
) -> (Vec<helio_light_api::GpuLight>, Vec<LightSource>) {
    let placed = placements(scene, |node| Some((node.light?, Some(node.id))));
    let scale = glam::Mat4::from_scale(config.import_scale);
    let unit = config.import_scale.abs().max_element();
    let fbx = scene.extensions.contains::<light_converter::FbxLights>();
    let mut keys = std::collections::HashSet::new();
    let mut rows = Vec::with_capacity(scene.lights.len());
    let mut sources = Vec::with_capacity(scene.lights.len());
    for (index, light) in scene.lights.iter().enumerate() {
        let at = placed
            .get(&index)
            .map(|v| v.as_slice())
            .unwrap_or(&[(glam::Mat4::IDENTITY, None)]);
        for &(world, node) in at {
            let world = scale * world;
            let place = light_converter::LightPlace { world, unit, fbx };
            rows.push(light_converter::convert_light(light, &place));
            let path = node
                .map(|node| node_path(scene, node))
                .unwrap_or_else(|| light_converter::base(light).name.clone());
            let mut key = path.clone();
            let mut number = 1;
            while !keys.insert(key.clone()) {
                number += 1;
                key = format!("{path}#{number}");
            }
            sources.push(LightSource {
                key,
                range: light_converter::range(light).map(|range| range * unit),
            });
        }
    }
    (rows, sources)
}

/// The names of the nodes from the root to `node`, with `/` between them.
fn node_path(scene: &Scene, node: solid_rs::scene::NodeId) -> String {
    let mut names = Vec::new();
    let mut next = Some(node);
    // A malformed source may name a node as its own ancestor.
    while let Some(node) = next.filter(|_| names.len() <= scene.nodes.len()) {
        let Some(node) = scene.node(node) else { break };
        names.push(node.name.as_str());
        next = node.parent;
    }
    names.reverse();
    names.join("/")
}

/// The world transform of every node `of` gives an index for, under that index
/// with what else `of` gives. A node the source hides shows nothing, so what
/// only hidden nodes name has an entry with no placement.
fn placements<T>(
    scene: &Scene,
    of: impl Fn(&solid_rs::scene::Node) -> Option<(usize, T)>,
) -> HashMap<usize, Vec<(glam::Mat4, T)>> {
    let mut placements: HashMap<usize, Vec<(glam::Mat4, T)>> = HashMap::new();
    // Iterative DFS: (node_id, parent_world_mat, hidden by an ancestor)
    let mut stack: Vec<(solid_rs::scene::NodeId, glam::Mat4, bool)> = scene
        .roots
        .iter()
        .map(|&id| (id, glam::Mat4::IDENTITY, false))
        .collect();
    while let Some((node_id, parent_world, parent_hidden)) = stack.pop() {
        let Some(node) = scene.node(node_id) else {
            continue;
        };
        // solid_rs may link a different glam version than the workspace.
        // Convert via the column array (same memory layout across versions).
        let node_mat = node.transform.to_matrix();
        let node_mat_ws = glam::Mat4::from_cols_array(&node_mat.to_cols_array());
        let world = parent_world * node_mat_ws;
        let hidden = parent_hidden || node.extensions.get::<solid_rs::scene::Hidden>().is_some();
        if let Some((index, with)) = of(node) {
            let instances = placements.entry(index).or_default();
            if !hidden {
                instances.push((world, with));
            }
        }
        for &child_id in &node.children {
            stack.push((child_id, world, hidden));
        }
    }
    placements
}

/// The name of mesh `mesh_idx`, without a primitive suffix.
fn source_name(scene: &Scene, mesh_idx: usize) -> String {
    let name = &scene.meshes[mesh_idx].name;
    if name.is_empty() {
        format!("Mesh_{mesh_idx}")
    } else {
        name.clone()
    }
}

/// Each drawn mesh once, in its own space in the import's units, and every
/// placement of it.
fn instanced_parts(
    scene: &Scene,
    placements: &HashMap<usize, Vec<(glam::Mat4, Option<usize>)>>,
    config: &crate::LoadConfig,
) -> Result<(Vec<ConvertedSectionedMesh>, Vec<MeshInstance>)> {
    let scale = config.import_scale;
    if !scale.is_finite() || scale.to_array().contains(&0.0) {
        return Err(crate::AssetError::InvalidData(format!(
            "import scale {scale} cannot place instances"
        )));
    }
    let scale = glam::Mat4::from_scale(scale);
    let unscale = scale.inverse();
    let mut parts = Vec::new();
    let mut instances = Vec::new();
    for (mesh_idx, mesh) in scene.meshes.iter().enumerate() {
        let drawn = placements
            .get(&mesh_idx)
            .map(|v| v.as_slice())
            .unwrap_or(&[(glam::Mat4::IDENTITY, None)]);
        if mesh.primitives.is_empty() || drawn.is_empty() {
            continue;
        }
        let name = source_name(scene, mesh_idx);
        let mut subs = Vec::with_capacity(mesh.primitives.len());
        for primitive in &mesh.primitives {
            let (vertices, indices) = mesh_converter::convert_primitive(mesh, primitive, config)?;
            subs.push(ConvertedMesh {
                skin: None,
                name: name.clone(),
                vertices,
                indices,
                material_index: primitive
                    .material_index
                    .filter(|&index| index < scene.materials.len()),
                source_mesh: mesh_idx,
                instance: 0,
                source_name: name.clone(),
                node_transform: scale,
                tinted: false,
            });
        }
        let part = parts.len();
        parts.push(merge_sectioned(name, &subs.iter().collect::<Vec<_>>()));
        instances.extend(drawn.iter().map(|&(world, _)| MeshInstance {
            part,
            transform: scale * world * unscale,
        }));
    }
    Ok((parts, instances))
}

/// Refuse a scene over its limits before any of it is converted. Returns
/// whether some mesh is drawn more than once.
fn check_budgets(
    scene: &Scene,
    placements: &HashMap<usize, Vec<(glam::Mat4, Option<usize>)>>,
    config: &crate::LoadConfig,
    keeps: bool,
) -> Result<bool> {
    let mut expanded = 0u64;
    let mut placed = 0usize;
    let mut reused = false;
    for (mesh_idx, mesh) in scene.meshes.iter().enumerate() {
        let count = placements.get(&mesh_idx).map_or(1, Vec::len);
        reused |= count > 1;
        placed = placed.saturating_add(count);
        expanded =
            expanded.saturating_add((mesh.total_indices() as u64 / 3).saturating_mul(count as u64));
    }
    if reused && keeps && placed > MAX_INSTANCES {
        return Err(crate::AssetError::InvalidData(format!(
            "the source places meshes {placed} times, over the limit of {MAX_INSTANCES}"
        )));
    }
    if let Some(budget) = config.baked_instance_budget {
        if reused && !keeps && expanded > budget {
            return Err(crate::AssetError::InvalidData(format!(
                "baking a copy of each instance makes {expanded} triangles, over the limit of \
                 {budget}: import with \"Keep instances\" on and \"Combine meshes\" off"
            )));
        }
    }
    Ok(reused)
}

/// One material section of a sectioned (multi-material) merged mesh.
pub struct ConvertedMeshSection {
    /// Triangle indices into the shared vertex buffer.
    pub indices: Vec<u32>,
    /// Index into [`ConvertedScene::materials`], or `None` if the section has no material.
    pub material_index: Option<usize>,
    /// Its vertices' colours multiply its base colour ([`crate::VertexColors`]).
    pub tinted: bool,
}

/// A multi-material merged mesh (produced when [`crate::LoadConfig::merge_meshes`] is true).
///
/// Mirrors static-mesh sections in common game engines: all sections share one vertex buffer.
/// Use [`helio::Scene::insert_sectioned_mesh`] + [`helio::Scene::insert_sectioned_object`]
/// to submit this to the GPU.
pub struct ConvertedSectionedMesh {
    /// Skin on the source mesh node; `None` for unskinned instances.
    pub skin: Option<usize>,
    pub name: String,
    /// Shared vertex array — all sections index into this.
    pub vertices: Vec<PackedVertex>,
    /// Per-material sections (one per unique `material_index` group).
    pub sections: Vec<ConvertedMeshSection>,
}

pub struct ConvertedMesh {
    pub skin: Option<usize>,
    pub name: String,
    pub vertices: Vec<PackedVertex>,
    pub indices: Vec<u32>,
    pub material_index: Option<usize>,
    /// Index of the source mesh this primitive belongs to.
    pub source_mesh: usize,
    /// Which node instance of that mesh this is (0 for the first).
    pub instance: usize,
    /// The source mesh's name (`Mesh_<n>` when it has none), without a
    /// primitive suffix.
    pub source_name: String,
    /// World-space transform accumulated from the scene node hierarchy.
    /// Identity when the source format has no scene graph (or the mesh is
    /// not attached to any node).
    pub node_transform: glam::Mat4,
    /// Its vertices' colours multiply its base colour ([`crate::VertexColors`]).
    pub tinted: bool,
}

pub fn convert_scene(
    scene: &Scene,
    base_dir: &std::path::Path,
    config: &crate::LoadConfig,
) -> Result<ConvertedScene> {
    // Walk the scene node DAG to compute per-mesh world-space transforms. A
    // mesh may be referenced by multiple nodes (instancing).
    let mesh_world_transforms = mesh_placements(scene);
    // Rigged sources keep no instances, and have their own geometry path.
    let rigged =
        !scene.skins.is_empty() || (config.rig_node_animations && !scene.animations.is_empty());
    let may_keep = config.keep_instances && !rigged;
    let reused = check_budgets(scene, &mesh_world_transforms, config, may_keep)?;
    let rigs = crate::extract_rigs(scene, config)?;
    let unrigged_animations = crate::unrigged_animations(scene, &rigs);
    log::info!(
        "Converting SolidRS scene '{}' with {} meshes, {} materials, {} textures",
        scene.name,
        scene.meshes.len(),
        scene.materials.len(),
        scene.textures.len()
    );

    let mut textures = Vec::new();
    let mut texture_cache = HashMap::<(usize, TextureSemantic), usize>::new();
    // Track which uploaded texture indices came from a fallback (missing file).
    let mut fallback_texture_indices = std::collections::HashSet::<usize>::new();
    // Track which material indices used at least one fallback texture.
    let mut used_fallback_for_mat = vec![false; scene.materials.len()];
    let mut materials: Vec<ConvertedMaterial> = Vec::with_capacity(scene.materials.len());
    for (mat_idx, material) in scene.materials.iter().enumerate() {
        if !config.load_textures {
            let mut mat = convert_material(material, |texture_ref, _| Ok(texture_ref))?;
            mat.textures = crate::material_converter::ConvertedMaterialTextures {
                normal_scale: mat.textures.normal_scale,
                occlusion_strength: mat.textures.occlusion_strength,
                alpha_cutoff: mat.textures.alpha_cutoff,
                ..Default::default()
            };
            materials.push(mat);
            continue;
        }
        let mat = convert_material(material, |texture_ref, semantic| {
            let key = (texture_ref.texture_index, semantic);
            let converted_index = if let Some(&index) = texture_cache.get(&key) {
                // A cache hit on a previously-failed texture still counts as a fallback.
                if fallback_texture_indices.contains(&index) {
                    used_fallback_for_mat[mat_idx] = true;
                }
                index
            } else {
                let upload =
                    match load_texture_upload(scene, texture_ref.texture_index, semantic, base_dir)
                    {
                        Ok(u) => u,
                        Err(e) => {
                            log::warn!(
                                "Texture {} ({:?}) not found, using fallback: {}",
                                texture_ref.texture_index,
                                semantic,
                                e
                            );
                            used_fallback_for_mat[mat_idx] = true;
                            fallback_texture_indices.insert(textures.len());
                            fallback_texture(semantic)
                        }
                    };
                let index = textures.len();
                textures.push(upload);
                texture_cache.insert(key, index);
                index
            };

            Ok(ConvertedTextureRef {
                texture_index: converted_index,
                ..texture_ref
            })
        })?;
        materials.push(mat);
    }

    // Inject the checkerboard normal map ONLY for materials that actually used
    // a fallback texture (i.e. their source textures were missing).  Materials
    // whose textures loaded successfully keep their own normals — or no normal
    // at all — rather than getting the debug grid baked on top.
    let fallback_normal_index = textures.len();
    let mut normal_fallback_pushed = false;
    for (idx, mat) in materials.iter_mut().enumerate() {
        if mat.textures.normal.is_none() && used_fallback_for_mat[idx] {
            if !normal_fallback_pushed {
                textures.push(fallback_texture(TextureSemantic::Normal));
                normal_fallback_pushed = true;
            }
            mat.textures.normal = Some(crate::material_converter::ConvertedTextureRef {
                texture_index: fallback_normal_index,
                uv_channel: 0,
                transform: Default::default(),
            });
            mat.textures.normal_scale = 1.0;
        }
    }

    if may_keep && reused && rigs.is_empty() {
        let (parts, instances) = instanced_parts(scene, &mesh_world_transforms, config)?;
        let (lights, light_sources) = placed_lights(scene, config);
        return Ok(ConvertedScene {
            name: scene.name.clone(),
            meshes: Vec::new(),
            textures,
            materials,
            material_sources: collect_material_sources(scene, base_dir),
            lights,
            light_sources,
            cameras: scene
                .cameras
                .iter()
                .map(camera_converter::extract_camera_data)
                .collect(),
            sectioned_mesh: None,
            parts,
            rigs,
            unrigged_animations,
            embedded_images: embedded_images(scene, base_dir),
            source_warnings: source_warnings(scene),
            instances,
        });
    }

    let mut meshes = Vec::new();
    for (mesh_idx, mesh) in scene.meshes.iter().enumerate() {
        if mesh.primitives.is_empty() {
            log::warn!("Mesh '{}' has no primitives, skipping", mesh.name);
            continue;
        }

        // Get the list of world transforms for this mesh (one per node instance).
        // Fall back to identity when the mesh is not attached to any node.
        let world_transforms = mesh_world_transforms
            .get(&mesh_idx)
            .map(|v| v.as_slice())
            .unwrap_or(&[(glam::Mat4::IDENTITY, None)]);

        if world_transforms.is_empty() {
            log::debug!("Mesh '{}' is hidden in the source, skipping", mesh.name);
            continue;
        }

        if world_transforms.len() > 1 {
            log::debug!(
                "Mesh '{}' is instanced {} times via scene nodes",
                mesh.name,
                world_transforms.len()
            );
        } else if !world_transforms[0]
            .0
            .abs_diff_eq(glam::Mat4::IDENTITY, 1e-6)
        {
            log::debug!("Mesh '{}' has non-identity node transform", mesh.name);
        }

        // Pre-multiply each node transform by the import scale so all vertex
        // positions are expressed in the caller's chosen unit system.
        let scale_mat = glam::Mat4::from_scale(config.import_scale);

        let source_name = source_name(scene, mesh_idx);
        for (instance, &(raw_node_transform, skin)) in world_transforms.iter().enumerate() {
            let node_transform = scale_mat * raw_node_transform;
            for (prim_idx, primitive) in mesh.primitives.iter().enumerate() {
                let (vertices, indices) =
                    mesh_converter::convert_primitive(mesh, primitive, config)?;

                let mesh_name = if mesh.name.is_empty() {
                    if mesh.primitives.len() > 1 {
                        format!("Mesh_{}_{}", mesh_idx, prim_idx)
                    } else {
                        format!("Mesh_{}", mesh_idx)
                    }
                } else if mesh.primitives.len() > 1 {
                    format!("{}_{}", mesh.name, prim_idx)
                } else {
                    mesh.name.clone()
                };

                meshes.push(ConvertedMesh {
                    skin,
                    name: mesh_name,
                    vertices,
                    indices,
                    material_index: primitive
                        .material_index
                        .filter(|&index| index < scene.materials.len()),
                    source_mesh: mesh_idx,
                    instance,
                    source_name: source_name.clone(),
                    node_transform,
                    tinted: false,
                });
            }
        }
    }

    let parts = if config.merge_meshes || !rigs.is_empty() {
        // The same geometry per source mesh and node instance, in the order
        // they first appear.
        let mut groups: Vec<Vec<&ConvertedMesh>> = Vec::new();
        let mut group_of: HashMap<(usize, usize), usize> = HashMap::new();
        for sub in &meshes {
            let group = *group_of
                .entry((sub.source_mesh, sub.instance))
                .or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
            groups[group].push(sub);
        }
        groups
            .iter()
            .map(|subs| {
                let first = subs[0];
                let name = if first.instance == 0 {
                    first.source_name.clone()
                } else {
                    format!("{}_{}", first.source_name, first.instance + 1)
                };
                let mut part = merge_sectioned(name, subs);
                part.skin = first.skin;
                part
            })
            .collect()
    } else {
        Vec::new()
    };

    // Merge all sub-meshes into a single flat mesh when requested.
    // Each mesh's node_transform is baked into its vertex positions/normals/
    // tangents so the merged result can live at IDENTITY.
    if config.merge_meshes && !meshes.is_empty() {
        let all: Vec<&ConvertedMesh> = meshes.iter().collect();
        let sectioned = merge_sectioned(scene.name.clone(), &all);

        let (lights, light_sources) = placed_lights(scene, config);
        let cameras = scene
            .cameras
            .iter()
            .map(camera_converter::extract_camera_data)
            .collect::<Vec<_>>();

        return Ok(ConvertedScene {
            name: scene.name.clone(),
            meshes: vec![],
            textures,
            materials,
            material_sources: collect_material_sources(scene, base_dir),
            lights,
            light_sources,
            cameras,
            sectioned_mesh: Some(sectioned),
            parts,
            rigs,
            unrigged_animations,
            embedded_images: embedded_images(scene, base_dir),
            source_warnings: source_warnings(scene),
            instances: Vec::new(),
        });
    }

    let (lights, light_sources) = placed_lights(scene, config);
    let cameras = scene
        .cameras
        .iter()
        .map(camera_converter::extract_camera_data)
        .collect::<Vec<_>>();

    Ok(ConvertedScene {
        name: scene.name.clone(),
        meshes,
        textures,
        materials,
        material_sources: collect_material_sources(scene, base_dir),
        lights,
        light_sources,
        cameras,
        sectioned_mesh: None,
        parts,
        rigs,
        unrigged_animations,
        embedded_images: embedded_images(scene, base_dir),
        source_warnings: source_warnings(scene),
        instances: Vec::new(),
    })
}

/// Weld `subs` into one sectioned mesh: a section per material, in the order
/// materials are first met, with each sub-mesh's node transform baked into its
/// vertex positions, normals and tangents.
fn merge_sectioned(name: String, subs: &[&ConvertedMesh]) -> ConvertedSectionedMesh {
    let mut material_order: Vec<Option<usize>> = Vec::new();
    let mut group_verts: Vec<Vec<PackedVertex>> = Vec::new();
    let mut group_indices: Vec<Vec<u32>> = Vec::new();

    for sub in subs {
        // Find or create the bucket for this material.
        let bucket = material_order
            .iter()
            .position(|&m| m == sub.material_index)
            .unwrap_or_else(|| {
                let idx = material_order.len();
                material_order.push(sub.material_index);
                group_verts.push(Vec::new());
                group_indices.push(Vec::new());
                idx
            });

        let base = group_verts[bucket].len() as u32;
        let xform = sub.node_transform;
        let normal_mat = glam::Mat3::from_mat4(xform.inverse().transpose());
        let tangent_mat = glam::Mat3::from_mat4(xform);
        let handedness_sign = if xform.determinant() < 0.0 {
            -1.0_f32
        } else {
            1.0
        };

        for v in &sub.vertices {
            let pos = xform.transform_point3(glam::Vec3::from(v.position));
            let norm_raw = unpack_snorm4x8(v.normal);
            let tan_raw = unpack_snorm4x8(v.tangent);
            let norm = (normal_mat * glam::Vec3::new(norm_raw[0], norm_raw[1], norm_raw[2]))
                .normalize_or_zero();
            let tan = (tangent_mat * glam::Vec3::new(tan_raw[0], tan_raw[1], tan_raw[2]))
                .normalize_or_zero();
            let mut mv = PackedVertex::from_components(
                pos.into(),
                norm.into(),
                v.tex_coords0,
                tan.into(),
                v.bitangent_sign() * handedness_sign,
            );
            mv.tex_coords1 = v.tex_coords1;
            mv.color = v.color;
            group_verts[bucket].push(mv);
        }
        // A mirroring transform reverses the triangles' winding; reverse
        // their index order with it so each still faces its normal.
        if handedness_sign < 0.0 {
            for tri in sub.indices.chunks_exact(3) {
                group_indices[bucket].extend([base + tri[0], base + tri[2], base + tri[1]]);
            }
        } else {
            group_indices[bucket].extend(sub.indices.iter().map(|&idx| base + idx));
        }
    }

    // One shared vertex buffer (the union of the buckets), with every
    // section's indices absolute into it.
    let mut shared_vertices: Vec<PackedVertex> = Vec::new();
    let mut sections: Vec<ConvertedMeshSection> = Vec::new();
    for (i, mat_idx) in material_order.into_iter().enumerate() {
        let base = shared_vertices.len() as u32;
        let abs_indices: Vec<u32> = group_indices[i].iter().map(|&idx| base + idx).collect();
        shared_vertices.extend_from_slice(&group_verts[i]);
        sections.push(ConvertedMeshSection {
            indices: abs_indices,
            material_index: mat_idx,
            tinted: false,
        });
    }
    ConvertedSectionedMesh {
        skin: None,
        name,
        vertices: shared_vertices,
        sections,
    }
}

/// Unpack a `pack_snorm4x8` value back to four f32 components in [-1, 1].
fn unpack_snorm4x8(packed: u32) -> [f32; 4] {
    let bytes = packed.to_le_bytes();
    [
        bytes[0] as i8 as f32 / 127.0,
        bytes[1] as i8 as f32 / 127.0,
        bytes[2] as i8 as f32 / 127.0,
        bytes[3] as i8 as f32 / 127.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use solid_rs::scene::{Image, Material, Texture, TextureRef, TextureTransform};

    /// The face normal a triangle's winding gives (counter-clockwise is the
    /// front), against its first vertex's authored normal.
    fn winding_agrees_with_normal(mesh: &ConvertedSectionedMesh) -> bool {
        let tri = &mesh.sections[0].indices[..3];
        let p = |i: u32| glam::Vec3::from(mesh.vertices[i as usize].position);
        let face = (p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0]));
        let n = unpack_snorm4x8(mesh.vertices[tri[0] as usize].normal);
        face.dot(glam::Vec3::new(n[0], n[1], n[2])) > 0.0
    }

    /// A node transform with a negative determinant (a mirrored node, or a
    /// negative import scale) baked into the vertices keeps the triangles
    /// facing the way their normals do: the winding is reversed with it.
    #[test]
    fn a_mirrored_node_transform_keeps_triangles_facing_their_normals() {
        let up = [0.0, 0.0, 1.0];
        let tangent = [1.0, 0.0, 0.0];
        let vertices = vec![
            PackedVertex::from_components([0.0, 0.0, 0.0], up, [0.0, 0.0], tangent, 1.0),
            PackedVertex::from_components([1.0, 0.0, 0.0], up, [1.0, 0.0], tangent, 1.0),
            PackedVertex::from_components([0.0, 1.0, 0.0], up, [0.0, 1.0], tangent, 1.0),
        ];
        let mesh = |node_transform| ConvertedMesh {
            skin: None,
            name: "tri".into(),
            vertices: vertices.clone(),
            indices: vec![0, 1, 2],
            material_index: None,
            source_mesh: 0,
            instance: 0,
            source_name: "tri".into(),
            node_transform,
            tinted: false,
        };
        let plain = mesh(glam::Mat4::IDENTITY);
        assert!(winding_agrees_with_normal(&merge_sectioned(
            "tri".into(),
            &[&plain]
        )));
        for scale in [
            glam::Vec3::new(-1.0, 1.0, 1.0),
            glam::Vec3::new(1.0, 1.0, -1.0),
            glam::Vec3::new(-1.0, -1.0, -1.0),
        ] {
            let mirrored = mesh(glam::Mat4::from_scale(scale));
            assert!(
                winding_agrees_with_normal(&merge_sectioned("tri".into(), &[&mirrored])),
                "mirrored by {scale}: the triangle faces away from its normal"
            );
        }
    }

    /// A material source's images keep how their slots read them: the UV
    /// set and `KHR_texture_transform` (the Poly Haven tree's branches),
    /// what the editor's import companion builds its graph from.
    #[test]
    // The converter locates images on the real file system (`texture_loader`
    // has no engine_fs), so the fixture image is a real file, made through the
    // local provider.
    fn material_images_keep_their_slots_uv_set_and_transform() {
        let dir = std::env::temp_dir().join(format!("asset-compat-sources-{}", std::process::id()));
        use engine_fs::FsProvider as _;
        let disk = engine_fs::LocalFsProvider::new();
        disk.create_dir_all(&dir).unwrap();
        disk.write_file(&dir.join("bark.png"), b"png").unwrap();

        let mut scene = Scene::new();
        scene.images.push(Image::from_uri("bark", "bark.png"));
        scene.textures.push(Texture::new("bark", 0));
        let mut material = Material::new("branches");
        material.base_color_texture = Some(TextureRef {
            texture_index: 0,
            uv_channel: 1,
            transform: Some(TextureTransform {
                offset: solid_rs::glam::Vec2::new(0.0, -2.4),
                rotation: 0.25,
                scale: solid_rs::glam::Vec2::new(15.0, 3.4),
            }),
        });
        material.occlusion_texture = Some(TextureRef::new(0));
        scene.materials.push(material);

        let sources = collect_material_sources(&scene, &dir);
        let _ = disk.delete_path(&dir);
        let images = &sources[0].images;
        assert_eq!(images.len(), 2);
        let base = &images[0];
        assert_eq!(base.semantic, TextureSemantic::BaseColor);
        assert_eq!(base.uv_channel, 1);
        assert_eq!(
            base.transform,
            helio_mats::TextureTransform {
                offset: [0.0, -2.4],
                scale: [15.0, 3.4],
                rotation_radians: 0.25,
            }
        );
        assert_eq!(images[1].transform, helio_mats::TextureTransform::IDENTITY);
        assert_eq!(images[1].uv_channel, 0);
    }
}
