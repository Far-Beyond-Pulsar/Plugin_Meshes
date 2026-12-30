//! A `.mesh` as binary glTF (`.glb`), through `asset_export`.
//!
//! The engine keeps meshes in glTF's own conventions (right-handed, Y up, UV
//! origin at the top, counter-clockwise front faces, a tangent whose w is the
//! bitangent's sign), so vertices are written as stored. One glTF primitive
//! per section, one material per material slot. A slot with an assigned
//! material takes the surface its owner describes
//! (`asset_export::read_surface`); another takes the values imported with the
//! mesh. Images are embedded as PNG or JPEG.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use asset_export::{ExportRequest, Exported, Exporter, ReadSurface};
use helio_mesh_api::PackedVertex;
use meshes_component::mesh_cache::{self, MeshAssetUpload, MeshMaterialSlot};
use plugin_editor_api::{SourceAlpha, SourceFactors, SourceImage, SourceImageRole, SourceSurface};
use serde_json::{Map, Value, json};

const FLOAT: u32 = 5126;
const UNSIGNED_INT: u32 = 5125;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const REPEAT: u32 = 10497;

pub struct GlbExporter;

impl Exporter for GlbExporter {
    fn id(&self) -> &'static str {
        "mesh.glb"
    }
    fn format_name(&self) -> &'static str {
        "glTF binary (.glb)"
    }
    fn extension(&self) -> &'static str {
        "glb"
    }
    fn handles(&self, ext: &str) -> bool {
        ext == "mesh"
    }
    fn export(
        &self,
        request: &ExportRequest<'_>,
        progress: &mut dyn FnMut(f32, &str),
    ) -> Result<Exported, String> {
        progress(0.1, "Reading the mesh");
        let bytes = engine_fs::virtual_fs::read_file(request.source)
            .map_err(|error| format!("could not read {}: {error:#}", request.source.display()))?;
        let (asset, _) = mesh_cache::decode_asset(&bytes)
            .ok_or_else(|| "not a mesh this version of the engine reads".to_string())?;
        let name = request
            .source
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("mesh");
        write_glb(&asset, name, request.project_root, progress)
    }
}

/// The binary chunk and the glTF arrays that index it.
#[derive(Default)]
struct Buffer {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Buffer {
    fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        let mut view = json!({
            "buffer": 0,
            "byteOffset": self.bytes.len(),
            "byteLength": data.len(),
        });
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        self.bytes.extend_from_slice(data);
        self.views.push(view);
        self.views.len() - 1
    }

    fn floats<const N: usize>(&mut self, values: &[[f32; N]], kind: &str, bounds: bool) -> usize {
        let data: Vec<u8> = values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = self.view(&data, Some(ARRAY_BUFFER));
        let mut accessor = json!({
            "bufferView": view,
            "componentType": FLOAT,
            "count": values.len(),
            "type": kind,
        });
        if bounds {
            let mut min = [f32::MAX; N];
            let mut max = [f32::MIN; N];
            for value in values {
                for i in 0..N {
                    min[i] = min[i].min(value[i]);
                    max[i] = max[i].max(value[i]);
                }
            }
            accessor["min"] = json!(min.as_slice());
            accessor["max"] = json!(max.as_slice());
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }

    fn indices(&mut self, indices: &[u32]) -> usize {
        let data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let view = self.view(&data, Some(ELEMENT_ARRAY_BUFFER));
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": UNSIGNED_INT,
            "count": indices.len(),
            "type": "SCALAR",
        }));
        self.accessors.len() - 1
    }
}

/// `v` at unit length, or `fallback` where it has none (glTF requires units).
fn unit(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length = v.iter().map(|c| c * c).sum::<f32>().sqrt();
    if length > 1.0e-6 {
        v.map(|c| c / length)
    } else {
        fallback
    }
}

/// One section's primitive, with the vertices it uses and no others.
fn primitive(
    buffer: &mut Buffer,
    vertices: &[PackedVertex],
    indices: &[u32],
    lightmap: bool,
    colors: bool,
) -> Result<Map<String, Value>, String> {
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut used: Vec<&PackedVertex> = Vec::new();
    let mut local = Vec::with_capacity(indices.len());
    for &index in indices {
        let next = used.len() as u32;
        let new = *remap.entry(index).or_insert(next);
        if new == next {
            used.push(
                vertices
                    .get(index as usize)
                    .ok_or("the mesh has an index past its last vertex")?,
            );
        }
        local.push(new);
    }
    let positions: Vec<[f32; 3]> = used.iter().map(|v| v.position).collect();
    let normals: Vec<[f32; 3]> = used
        .iter()
        .map(|v| unit(v.unpacked_normal(), [0.0, 0.0, 1.0]))
        .collect();
    let tangents: Vec<[f32; 4]> = used
        .iter()
        .map(|v| {
            let [x, y, z] = unit(v.unpacked_tangent(), [1.0, 0.0, 0.0]);
            [x, y, z, v.bitangent_sign()]
        })
        .collect();
    let uv0: Vec<[f32; 2]> = used.iter().map(|v| v.tex_coords0).collect();

    let mut attributes = Map::new();
    let mut put = |name: &str, accessor: usize| {
        attributes.insert(name.to_string(), json!(accessor));
    };
    put("POSITION", buffer.floats(&positions, "VEC3", true));
    put("NORMAL", buffer.floats(&normals, "VEC3", false));
    put("TANGENT", buffer.floats(&tangents, "VEC4", false));
    put("TEXCOORD_0", buffer.floats(&uv0, "VEC2", false));
    if lightmap {
        let uv1: Vec<[f32; 2]> = used.iter().map(|v| v.lightmap_uv()).collect();
        put("TEXCOORD_1", buffer.floats(&uv1, "VEC2", false));
    }
    if colors {
        let colors: Vec<[f32; 4]> = used.iter().map(|v| v.linear_color()).collect();
        put("COLOR_0", buffer.floats(&colors, "VEC4", false));
    }
    let indices = buffer.indices(&local);
    let mut primitive = Map::new();
    primitive.insert("attributes".to_string(), Value::Object(attributes));
    primitive.insert("indices".to_string(), json!(indices));
    primitive.insert("mode".to_string(), json!(4));
    Ok(primitive)
}

/// The surface the mesh was imported with: values only.
fn imported_surface(slot: &MeshMaterialSlot) -> ReadSurface {
    let surface = &slot.surface;
    let [r, g, b, _] = surface.base_color;
    let alpha = surface.alpha.clamp(0.0, 1.0);
    ReadSurface {
        surface: SourceSurface {
            slot: 0,
            name: slot.name.clone(),
            images: Vec::new(),
            factors: Some(SourceFactors {
                base_color: [r, g, b, alpha],
                metallic: surface.metallic,
                roughness: surface.roughness,
                emissive: surface.emissive.map(|c| c * surface.emissive_intensity),
                double_sided: surface.double_sided,
                alpha: match surface.alpha_cutoff {
                    Some(cutoff) => SourceAlpha::Mask { cutoff },
                    None if alpha < 1.0 => SourceAlpha::Blend,
                    None => SourceAlpha::Opaque,
                },
                vertex_colors: surface.vertex_colors,
                ..SourceFactors::default()
            }),
            double_sided: false,
            vertex_colors: false,
        },
        roughness_channel: 0,
        metallic_channel: 0,
        lost: Vec::new(),
    }
}

fn surface_of(slot: &MeshMaterialSlot, project_root: &Path, lost: &mut Vec<String>) -> ReadSurface {
    let imported = imported_surface(slot);
    if slot.material_asset.trim().is_empty() {
        return imported;
    }
    let fallback = imported.surface.factors.expect("set above");
    let reason = match asset_export::read_surface(project_root, &slot.material_asset, &fallback) {
        Some(Ok(mut read)) => {
            read.surface.name = slot.name.clone();
            lost.append(&mut read.lost);
            return read;
        }
        Some(Err(error)) => error,
        None => "nothing here reads that kind of asset".to_string(),
    };
    lost.push(format!(
        "Slot `{}`: `{}` could not be read ({reason}), so the imported values are written.",
        slot.name, slot.material_asset
    ));
    imported
}

/// The images and textures of the file, each written once.
#[derive(Default)]
struct Textures {
    images: Vec<Value>,
    textures: Vec<Value>,
    /// By source file and whether its green channel was inverted.
    written: HashMap<(PathBuf, bool), usize>,
}

fn read_image(path: &Path) -> Result<Vec<u8>, String> {
    engine_fs::virtual_fs::read_file(path)
        .map_err(|error| format!("could not read {}: {error:#}", path.display()))
}

fn encode_png(image: image::RgbaImage) -> Result<Vec<u8>, String> {
    let mut out = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut out, image::ImageFormat::Png)
        .map_err(|error| format!("could not encode PNG: {error}"))?;
    Ok(out.into_inner())
}

/// The bytes glTF embeds for `path`, and their type: PNG and JPEG as the file
/// is, anything else (and a flipped normal map) as a new PNG.
fn embeddable(path: &Path, flip_green: bool) -> Result<(Vec<u8>, &'static str), String> {
    let bytes = read_image(path)?;
    if !flip_green {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            return Ok((bytes, "image/png"));
        }
        if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            return Ok((bytes, "image/jpeg"));
        }
    }
    let mut image = helio_component::image_files::decode(&bytes)?.to_rgba8();
    if flip_green {
        for pixel in image.pixels_mut() {
            pixel.0[1] = 255 - pixel.0[1];
        }
    }
    Ok((encode_png(image)?, "image/png"))
}

/// One metallic-roughness image (G roughness, B metalness) from separate
/// maps; a missing one is white, so its factor alone stands.
fn packed_metallic_roughness(
    roughness: Option<(&Path, usize)>,
    metallic: Option<(&Path, usize)>,
) -> Result<Vec<u8>, String> {
    let open =
        |source: Option<(&Path, usize)>| -> Result<Option<(image::RgbaImage, usize)>, String> {
            source
                .map(
                    |(path, channel)| -> Result<(image::RgbaImage, usize), String> {
                        let image = helio_component::image_files::decode(&read_image(path)?)?;
                        Ok((image.to_rgba8(), channel.min(3)))
                    },
                )
                .transpose()
        };
    let mut maps = [open(roughness)?, open(metallic)?];
    let (width, height) = maps.iter().flatten().fold((1, 1), |(w, h), (image, _)| {
        (w.max(image.width()), h.max(image.height()))
    });
    for (image, _) in maps.iter_mut().flatten() {
        if image.dimensions() != (width, height) {
            *image = image::imageops::resize(
                &*image,
                width,
                height,
                image::imageops::FilterType::Triangle,
            );
        }
    }
    let [roughness, metallic] = maps;
    let out = image::RgbaImage::from_fn(width, height, |x, y| {
        let channel = |map: &Option<(image::RgbaImage, usize)>| {
            map.as_ref()
                .map_or(255, |(image, channel)| image.get_pixel(x, y).0[*channel])
        };
        image::Rgba([255, channel(&roughness), channel(&metallic), 255])
    });
    encode_png(out)
}

impl Textures {
    fn add(&mut self, buffer: &mut Buffer, data: &[u8], mime: &str) -> usize {
        let view = buffer.view(data, None);
        self.images
            .push(json!({"bufferView": view, "mimeType": mime}));
        self.textures
            .push(json!({"source": self.images.len() - 1, "sampler": 0}));
        self.textures.len() - 1
    }

    fn file(
        &mut self,
        buffer: &mut Buffer,
        path: &Path,
        flip_green: bool,
    ) -> Result<usize, String> {
        let key = (path.to_path_buf(), flip_green);
        if let Some(&texture) = self.written.get(&key) {
            return Ok(texture);
        }
        let (data, mime) = embeddable(path, flip_green)?;
        let texture = self.add(buffer, &data, mime);
        self.written.insert(key, texture);
        Ok(texture)
    }
}

/// A glTF texture reference for `texture`, sampled as `image` was.
fn texture_info(texture: usize, image: &SourceImage, extensions: &mut Vec<&'static str>) -> Value {
    let mut info = json!({"index": texture, "texCoord": image.uv_set.min(1)});
    if !image.transform.is_identity() {
        extensions.push("KHR_texture_transform");
        info["extensions"] = json!({"KHR_texture_transform": {
            "offset": image.transform.offset,
            "scale": image.transform.scale,
            "rotation": image.transform.rotation,
        }});
    }
    info
}

fn material(
    read: &ReadSurface,
    buffer: &mut Buffer,
    textures: &mut Textures,
    extensions: &mut Vec<&'static str>,
    lost: &mut Vec<String>,
) -> Value {
    let surface = &read.surface;
    let factors = surface.factors.expect("surfaces carry their values here");
    let image = |role: SourceImageRole| surface.images.iter().find(|i| i.role == role);
    let name = &surface.name;
    // A texture reference for `source`, or none with the reason noted.
    let mut reference = |source: &SourceImage, flip: bool, lost: &mut Vec<String>| match textures
        .file(buffer, &source.path, flip)
    {
        Ok(texture) => Some(texture_info(texture, source, extensions)),
        Err(error) => {
            lost.push(format!("Slot `{name}`: a texture is left out ({error})."));
            None
        }
    };

    let mut pbr = json!({
        "baseColorFactor": factors.base_color,
        "metallicFactor": factors.metallic.clamp(0.0, 1.0),
        "roughnessFactor": factors.roughness.clamp(0.0, 1.0),
    });
    let mut material = json!({"name": name, "doubleSided": factors.double_sided});

    if let Some(source) = image(SourceImageRole::BaseColor) {
        if let Some(info) = reference(source, false, lost) {
            pbr["baseColorTexture"] = info;
        }
    }
    if let Some(source) = image(SourceImageRole::Normal) {
        if let Some(mut info) = reference(source, source.green_down, lost) {
            info["scale"] = json!(source.strength);
            material["normalTexture"] = info;
        }
    }
    if let Some(source) = image(SourceImageRole::Occlusion) {
        if let Some(mut info) = reference(source, false, lost) {
            info["strength"] = json!(source.strength.clamp(0.0, 1.0));
            material["occlusionTexture"] = info;
        }
    }
    let emissive_image = image(SourceImageRole::Emissive);
    if let Some(source) = emissive_image {
        if let Some(info) = reference(source, false, lost) {
            material["emissiveTexture"] = info;
        }
    }
    let packed = image(SourceImageRole::MetallicRoughness);
    if let Some(source) = packed {
        if let Some(info) = reference(source, false, lost) {
            pbr["metallicRoughnessTexture"] = info;
        }
    }

    // Separate maps: glTF has one image for both.
    let roughness = image(SourceImageRole::Roughness);
    let metallic = image(SourceImageRole::Metallic);
    if let (None, Some(first)) = (packed, roughness.or(metallic)) {
        let same_sampling = |other: &SourceImage| {
            other.uv_set == first.uv_set && other.transform == first.transform
        };
        let metallic = metallic.filter(|m| {
            let same = same_sampling(m);
            if !same {
                lost.push(format!(
                    "Slot `{name}`: the metalness map is sampled differently from the \
                     roughness map, so it is left out."
                ));
            }
            same
        });
        // Already laid out as glTF reads it.
        let as_it_is = match (roughness, metallic) {
            (Some(r), Some(m)) => {
                r.path == m.path && read.roughness_channel == 1 && read.metallic_channel == 2
            }
            _ => false,
        };
        let texture = if as_it_is {
            textures.file(buffer, &first.path, false)
        } else {
            packed_metallic_roughness(
                roughness.map(|i| (i.path.as_path(), read.roughness_channel)),
                metallic.map(|i| (i.path.as_path(), read.metallic_channel)),
            )
            .map(|data| textures.add(buffer, &data, "image/png"))
        };
        match texture {
            Ok(texture) => {
                pbr["metallicRoughnessTexture"] = texture_info(texture, first, extensions);
            }
            Err(error) => lost.push(format!("Slot `{name}`: a texture is left out ({error}).")),
        }
    }
    if image(SourceImageRole::Transmission).is_some() {
        lost.push(format!(
            "Slot `{name}`: the transmission map is not written."
        ));
    }
    material["pbrMetallicRoughness"] = pbr;

    let strength = factors.emissive.iter().copied().fold(1.0f32, f32::max);
    material["emissiveFactor"] = json!(factors.emissive.map(|c| (c / strength).clamp(0.0, 1.0)));
    if strength > 1.0 {
        extensions.push("KHR_materials_emissive_strength");
        material["extensions"] =
            json!({"KHR_materials_emissive_strength": {"emissiveStrength": strength}});
    }
    match factors.alpha {
        SourceAlpha::Opaque => {}
        SourceAlpha::Mask { cutoff } => {
            material["alphaMode"] = json!("MASK");
            material["alphaCutoff"] = json!(cutoff);
        }
        SourceAlpha::Blend => material["alphaMode"] = json!("BLEND"),
    }
    material
}

fn write_glb(
    asset: &MeshAssetUpload,
    name: &str,
    project_root: &Path,
    progress: &mut dyn FnMut(f32, &str),
) -> Result<Exported, String> {
    let geometry = &asset.geometry;
    let lightmap = geometry.vertices.iter().any(|v| v.tex_coords1 != [0, 0]);
    let mut lost = Vec::new();
    let mut buffer = Buffer::default();
    let mut textures = Textures::default();
    let mut extensions = Vec::new();

    progress(0.2, "Writing geometry");
    let mut primitives = Vec::new();
    // Each slot in use: its surface, and its material in the file.
    let mut slots: BTreeMap<u32, (ReadSurface, usize)> = BTreeMap::new();
    let mut unused_colors = false;
    for section in &asset.sections {
        if section.index_count == 0 {
            continue;
        }
        let start = section.first_index as usize;
        let indices = geometry
            .indices
            .get(start..start + section.index_count as usize)
            .ok_or("the mesh has a section past its last index")?;
        if let Some(slot) = asset.material_slots.get(section.material_slot as usize) {
            slots
                .entry(section.material_slot)
                .or_insert_with(|| (surface_of(slot, project_root, &mut lost), 0));
        }
        // A glTF's colours always multiply the base colour: only what draws them
        // so has them in the file.
        let painted = indices.iter().any(|&i| {
            let vertex = geometry.vertices.get(i as usize);
            vertex.is_some_and(|v| v.color != PackedVertex::WHITE)
        });
        let shown = slots
            .get(&section.material_slot)
            .and_then(|(read, _)| read.surface.factors)
            .is_some_and(|factors| factors.vertex_colors);
        unused_colors |= painted && !shown;
        let primitive = primitive(
            &mut buffer,
            &geometry.vertices,
            indices,
            lightmap,
            painted && shown,
        )?;
        primitives.push((section.material_slot, primitive));
    }
    if primitives.is_empty() {
        return Err("the mesh has no triangles".to_string());
    }
    if unused_colors {
        lost.push(
            "The mesh has vertex colours that its material does not multiply its base colour by, \
             which glTF cannot say, so they are left out."
                .to_string(),
        );
    }

    progress(0.4, "Writing materials");
    let mut materials = Vec::new();
    let count = slots.len().max(1);
    for (read, index) in slots.values_mut() {
        progress(
            0.4 + 0.4 * materials.len() as f32 / count as f32,
            "Writing materials",
        );
        *index = materials.len();
        materials.push(material(
            read,
            &mut buffer,
            &mut textures,
            &mut extensions,
            &mut lost,
        ));
    }
    let primitives: Vec<Value> = primitives
        .into_iter()
        .map(|(slot, mut primitive)| {
            if let Some((_, material)) = slots.get(&slot) {
                primitive.insert("material".to_string(), json!(material));
            }
            Value::Object(primitive)
        })
        .collect();

    buffer
        .bytes
        .resize(buffer.bytes.len().next_multiple_of(4), 0);
    let mut document = json!({
        "asset": {"version": "2.0", "generator": "Pulsar"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": primitives}],
        "buffers": [{"byteLength": buffer.bytes.len()}],
        "bufferViews": buffer.views,
        "accessors": buffer.accessors,
    });
    // glTF has no empty arrays.
    if !materials.is_empty() {
        document["materials"] = Value::Array(materials);
    }
    if !textures.images.is_empty() {
        document["images"] = Value::Array(textures.images);
        document["textures"] = Value::Array(textures.textures);
        document["samplers"] = json!([{"wrapS": REPEAT, "wrapT": REPEAT}]);
    }
    extensions.sort_unstable();
    extensions.dedup();
    if !extensions.is_empty() {
        document["extensionsUsed"] = json!(extensions);
    }
    lost.dedup();
    Ok(Exported {
        bytes: glb(&document, &buffer.bytes)?,
        lost,
    })
}

/// The two chunks of a binary glTF file.
fn glb(document: &Value, binary: &[u8]) -> Result<Vec<u8>, String> {
    let mut json = serde_json::to_vec(document).map_err(|error| error.to_string())?;
    json.resize(json.len().next_multiple_of(4), b' ');
    let total = 12 + 8 + json.len() + 8 + binary.len();
    let length = |n: usize| {
        u32::try_from(n)
            .map(u32::to_le_bytes)
            .map_err(|_| "the file would be larger than glTF binary allows (4 GiB)".to_string())
    };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&length(total)?);
    out.extend_from_slice(&length(json.len())?);
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&length(binary.len())?);
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(binary);
    Ok(out)
}
