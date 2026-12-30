//! What the glTF loader (`solid-gltf`) does not hand on, read from the
//! document's own JSON: the material extensions a surface keeps
//! ([`MaterialExtras`]), the images a `.glb` holds
//! inside its binary chunk or as data URIs, and the extensions the file
//! lists as required that only add a layer on top of the base material
//! (`extensionsRequired` fails the loader; the base material is their
//! spec-defined fallback, so the load goes through a copy that does not
//! require them).

use std::path::{Path, PathBuf};

use helio_asset_compat::gltf_materials::{MaterialExtras, split_glb};
use helio_asset_compat::gltf_uri;
use plugin_editor_api::SourceImageRole;
use serde_json::Value;

/// How many folders above the model's an image of a copied model may be.
const MAX_STEPS_OUT: usize = 16;

/// Extensions that only add a layer to the base material: a loader that does
/// not know them still draws the base material, as the specification says.
const LAYER_ONLY: &[&str] = &[
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_specular",
    "KHR_materials_ior",
    "KHR_materials_iridescence",
    "KHR_materials_anisotropy",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_diffuse_transmission",
    "KHR_materials_emissive_strength",
    "KHR_materials_dispersion",
    "KHR_materials_scatter",
    "KHR_materials_variants",
];

/// A specular-glossiness material read as a dielectric (see
/// [`GltfDocument::spec_gloss`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SpecGloss {
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub glossiness: f32,
    pub texture: Option<SpecGlossTexture>,
    pub specular_texture: Option<SpecGlossTexture>,
}

/// The diffuse texture of a [`SpecGloss`]: an image of the document, a file
/// (`file`, its path from the model's folder) or embedded (`None`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpecGlossTexture {
    pub image: usize,
    pub uv_set: u32,
    pub file: Option<PathBuf>,
}

/// A texture slot of a glTF material that points at an image the document
/// itself holds.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedSlot {
    pub role: SourceImageRole,
    pub image: usize,
    pub uv_set: u32,
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}

/// A glTF document read for what its JSON says beyond the loader's scene.
pub struct GltfDocument {
    json: Value,
    /// The `.glb`'s binary chunk.
    bin: Option<Vec<u8>>,
    dir: PathBuf,
    is_glb: bool,
}

impl GltfDocument {
    /// The document at `path`, or `None` for another format or one that does
    /// not parse (the loader then reports it).
    pub fn read(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
        let dir = path.parent()?.to_path_buf();
        match ext.as_str() {
            "gltf" => Some(Self {
                json: serde_json::from_slice(&bytes).ok()?,
                bin: None,
                dir,
                is_glb: false,
            }),
            "glb" => {
                let (json, bin) = split_glb(&bytes)?;
                Some(Self {
                    json: serde_json::from_slice(json).ok()?,
                    bin: bin.map(<[u8]>::to_vec),
                    dir,
                    is_glb: true,
                })
            }
            _ => None,
        }
    }

    /// The extensions the file requires that only add a layer.
    pub fn layer_requirements(&self) -> Vec<String> {
        self.json["extensionsRequired"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|name| LAYER_ONLY.contains(name))
            .map(str::to_string)
            .collect()
    }

    /// Whether the loader would refuse the file for its requirements and a
    /// copy without the layer ones would not fix it.
    fn has_layer_requirements(&self) -> bool {
        !self.layer_requirements().is_empty()
    }

    /// The document as bytes without the layer-only entries of
    /// `extensionsRequired` (they stay in `extensionsUsed`).
    fn patched_json(&self) -> Vec<u8> {
        let mut json = self.json.clone();
        if let Some(required) = json["extensionsRequired"].as_array_mut() {
            required.retain(|name| !name.as_str().is_some_and(|name| LAYER_ONLY.contains(&name)));
            if required.is_empty() {
                json.as_object_mut().map(|o| o.remove("extensionsRequired"));
            }
        }
        serde_json::to_vec(&json).unwrap_or_default()
    }

    /// The extras of material `index`.
    pub fn material(&self, index: usize) -> MaterialExtras {
        self.json["materials"]
            .get(index)
            .map(MaterialExtras::read)
            .unwrap_or_default()
    }

    /// The `KHR_materials_pbrSpecularGlossiness` of material `index`, which the
    /// loader does not read: the diffuse colour and the glossiness as the
    /// base colour and roughness of a dielectric (the model's own metal
    /// reading is not made: a specular colour is not a metallic factor).
    pub fn spec_gloss(&self, index: usize) -> Option<SpecGloss> {
        let ext = &self.json["materials"].get(index)?["extensions"]["KHR_materials_pbrSpecularGlossiness"];
        if !ext.is_object() {
            return None;
        }
        let diffuse = ext["diffuseFactor"]
            .as_array()
            .map(|c| {
                let at = |i: usize| c.get(i).and_then(Value::as_f64).unwrap_or(1.0) as f32;
                [at(0), at(1), at(2), at(3)]
            })
            .unwrap_or([1.0; 4]);
        let glossiness = ext["glossinessFactor"]
            .as_f64()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0) as f32;
        let slot = |name: &str| {
            let info = &ext[name];
            info["index"].as_u64().and_then(|texture| {
                let image = self.json["textures"][texture as usize]["source"].as_u64()? as usize;
                Some(SpecGlossTexture {
                    image,
                    uv_set: info["texCoord"].as_u64().unwrap_or(0) as u32,
                    file: image_path(&self.json["images"][image]),
                })
            })
        };
        let specular = ext["specularFactor"]
            .as_array()
            .map(|c| {
                let at = |i: usize| c.get(i).and_then(Value::as_f64).unwrap_or(1.0) as f32;
                [at(0), at(1), at(2)]
            })
            .unwrap_or([1.0; 3]);
        Some(SpecGloss {
            diffuse,
            specular,
            glossiness,
            texture: slot("diffuseTexture"),
            specular_texture: slot("specularGlossinessTexture"),
        })
    }

    /// The texture slots of material `index` that name images the document
    /// holds itself (inside the binary chunk or as data URIs), where the
    /// loader found no file.
    pub fn embedded_slots(&self, index: usize) -> Vec<EmbeddedSlot> {
        let Some(material) = self.json["materials"].get(index) else {
            return Vec::new();
        };
        let pbr = &material["pbrMetallicRoughness"];
        let mut slots = Vec::new();
        for (role, info) in [
            (SourceImageRole::BaseColor, &pbr["baseColorTexture"]),
            (
                SourceImageRole::MetallicRoughness,
                &pbr["metallicRoughnessTexture"],
            ),
            (SourceImageRole::Normal, &material["normalTexture"]),
            (SourceImageRole::Occlusion, &material["occlusionTexture"]),
            (SourceImageRole::Emissive, &material["emissiveTexture"]),
        ] {
            let Some(texture) = info["index"].as_u64() else {
                continue;
            };
            let Some(image) = self.json["textures"][texture as usize]["source"].as_u64() else {
                continue;
            };
            let image = image as usize;
            if !self.image_is_embedded(image) {
                continue;
            }
            let transform = &info["extensions"]["KHR_texture_transform"];
            let pair = |value: &Value, default: [f32; 2]| {
                value
                    .as_array()
                    .map(|a| {
                        let at = |i: usize, d: f32| {
                            a.get(i).and_then(Value::as_f64).map_or(d, |v| v as f32)
                        };
                        [at(0, default[0]), at(1, default[1])]
                    })
                    .unwrap_or(default)
            };
            slots.push(EmbeddedSlot {
                role,
                image,
                uv_set: transform["texCoord"]
                    .as_u64()
                    .or_else(|| info["texCoord"].as_u64())
                    .unwrap_or(0) as u32,
                offset: pair(&transform["offset"], [0.0, 0.0]),
                scale: pair(&transform["scale"], [1.0, 1.0]),
                rotation: transform["rotation"].as_f64().unwrap_or(0.0) as f32,
            });
        }
        slots
    }

    /// The image of material `index`'s `KHR_materials_transmission`
    /// texture: a file beside the document, or an image the document holds
    /// (written to `images_dir`). `None` without one.
    pub fn transmission_image(
        &self,
        index: usize,
        images_dir: &Path,
        stem: &str,
    ) -> Option<PathBuf> {
        let info = &self.json["materials"].get(index)?["extensions"]["KHR_materials_transmission"]
            ["transmissionTexture"];
        let texture = info["index"].as_u64()?;
        let image = self.json["textures"][texture as usize]["source"].as_u64()? as usize;
        if self.image_is_embedded(image) {
            return write_embedded_image(self, image, images_dir, stem);
        }
        self.image_file(image)
    }

    /// The file of image `image`, for one the document does not hold itself
    /// ([`Self::image_bytes`] otherwise). `None` also for one that is not named
    /// by its path from the document's folder.
    pub fn image_file(&self, image: usize) -> Option<PathBuf> {
        image_path(self.json["images"].get(image)?).map(|path| self.dir.join(path))
    }

    /// The materials' names, in order (empty for one without).
    pub fn material_names(&self) -> Vec<&str> {
        let materials = self.json["materials"].as_array().into_iter().flatten();
        materials
            .map(|m| m["name"].as_str().unwrap_or_default())
            .collect()
    }

    /// The image behind the base colour of material `index`.
    pub fn base_color_image(&self, index: usize) -> Option<usize> {
        let material = self.json["materials"].get(index)?;
        let texture = material["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64()?;
        Some(self.json["textures"].get(texture as usize)?["source"].as_u64()? as usize)
    }

    /// The triangles of every node's mesh, from the document alone (no
    /// geometry is read). `None` when a primitive is not a triangle list.
    pub fn triangles(&self) -> Option<u64> {
        let of_mesh = |mesh: &Value| -> Option<u64> {
            mesh["primitives"]
                .as_array()?
                .iter()
                .try_fold(0_u64, |sum, p| {
                    let accessor = p["indices"]
                        .as_u64()
                        .or_else(|| p["attributes"]["POSITION"].as_u64())?;
                    let count = self.json["accessors"].get(accessor as usize)?["count"].as_u64()?;
                    (p["mode"].as_u64().unwrap_or(4) == 4)
                        .then(|| sum.checked_add(count / 3))
                        .flatten()
                })
        };
        let nodes = self.json["nodes"].as_array()?;
        nodes
            .iter()
            .filter_map(|node| node["mesh"].as_u64())
            .try_fold(0_u64, |sum, mesh| {
                sum.checked_add(of_mesh(self.json["meshes"].get(mesh as usize)?)?)
            })
    }

    fn image_is_embedded(&self, image: usize) -> bool {
        let entry = &self.json["images"][image];
        entry["bufferView"].is_u64()
            || entry["uri"]
                .as_str()
                .is_some_and(|uri| uri.starts_with("data:"))
    }

    /// The encoded bytes of embedded image `image` and the file extension its
    /// format takes.
    pub fn image_bytes(&self, image: usize) -> Option<(Vec<u8>, &'static str)> {
        let entry = &self.json["images"][image];
        let bytes = if let Some(view) = entry["bufferView"].as_u64() {
            self.buffer_view(view as usize)?
        } else {
            let uri = entry["uri"].as_str()?;
            let (_, data) = uri.strip_prefix("data:")?.split_once(";base64,")?;
            decode_base64(data)?
        };
        let ext = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
            "png"
        } else if bytes.starts_with(&[0xff, 0xd8]) {
            "jpg"
        } else {
            match entry["mimeType"].as_str() {
                Some("image/jpeg") => "jpg",
                _ => "png",
            }
        };
        Some((bytes, ext))
    }

    fn buffer_view(&self, view: usize) -> Option<Vec<u8>> {
        let view = self.json["bufferViews"].get(view)?;
        let buffer = view["buffer"].as_u64()? as usize;
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"].as_u64()? as usize;
        let data: Vec<u8> = match self.json["buffers"][buffer]["uri"].as_str() {
            None if buffer == 0 && self.is_glb => self.bin.clone()?,
            Some(uri) if uri.starts_with("data:") => decode_base64(uri.split_once(";base64,")?.1)?,
            Some(uri) => {
                let file = gltf_uri::path_inside(&percent_decode(uri))?;
                engine_fs::virtual_fs::read_file(&self.dir.join(file)).ok()?
            }
            None => return None,
        };
        data.get(offset..offset.checked_add(length)?)
            .map(<[u8]>::to_vec)
    }

    /// The files of the document's buffers, from its folder. `None` when one is
    /// not in there.
    fn buffer_files(&self) -> Option<Vec<PathBuf>> {
        self.json["buffers"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|buffer| buffer["uri"].as_str())
            .filter(|uri| !uri.starts_with("data:"))
            .map(|uri| gltf_uri::path_inside(&percent_decode(uri)))
            .collect()
    }

    /// The files of the document's images, from its folder.
    fn image_files(&self) -> Vec<PathBuf> {
        let images = self.json["images"].as_array().into_iter().flatten();
        images
            .filter_map(image_path)
            .filter(|file| gltf_uri::steps_out(file) <= MAX_STEPS_OUT)
            .collect()
    }
}

/// A source the loader reads: the original, or a copy without the layer-only
/// requirements, removed when this is dropped.
pub struct LoadablePath {
    path: PathBuf,
    source: PathBuf,
    scratch: Option<PathBuf>,
}

impl LoadablePath {
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Where the source has `file`, which the loader found beside the copy:
    /// the copy's files go with it.
    pub fn source_of(&self, file: &Path) -> PathBuf {
        let (Some(scratch), Some(source)) = (&self.scratch, self.source.parent()) else {
            return file.to_path_buf();
        };
        let mut from = source.to_path_buf();
        for dir in self.path.ancestors().skip(1) {
            if let Ok(rest) = file.strip_prefix(dir) {
                return from.join(rest);
            }
            if dir == scratch {
                break;
            }
            from.push("..");
        }
        file.to_path_buf()
    }
}

impl Drop for LoadablePath {
    fn drop(&mut self) {
        if let Some(dir) = &self.scratch {
            let _ = engine_fs::virtual_fs::delete_path(dir);
        }
    }
}

/// The path the loader should read for `source`: the source itself unless it
/// requires extensions that only add a layer, then a copy of it (same file
/// name, so the model keeps its name) in a scratch directory without them.
pub fn loadable(source: &Path, document: Option<&GltfDocument>) -> LoadablePath {
    let original = LoadablePath {
        path: source.to_path_buf(),
        source: source.to_path_buf(),
        scratch: None,
    };
    let Some(document) = document.filter(|d| d.has_layer_requirements()) else {
        return original;
    };
    let Some(name) = source.file_name() else {
        return original;
    };
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let scratch = std::env::temp_dir().join(format!(
        "pulsar_gltf_import_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let Some(buffers) = document.buffer_files() else {
        // The loader says which buffer it can't take.
        return original;
    };
    let images = document.image_files();
    // An image may be beside the model's folder: the copy is as deep in the
    // scratch folder as its images go out of its own, so they stay in there.
    let out = images.iter().map(|file| gltf_uri::steps_out(file)).max();
    let dir = (0..out.unwrap_or(0)).fold(scratch.clone(), |dir, _| dir.join("model"));
    if engine_fs::virtual_fs::create_dir_all(&dir).is_err() {
        return original;
    }
    let target = dir.join(name);
    let copy = |file: &PathBuf| {
        let to = dir.join(file);
        to.parent()
            .is_none_or(|p| engine_fs::virtual_fs::create_dir_all(p).is_ok())
            && engine_fs::virtual_fs::copy(&document.dir.join(file), &to).is_ok()
    };
    // A missing image is reported by the import, and is no reason to stop here.
    images.iter().for_each(|file| {
        copy(file);
    });
    let written = if document.is_glb {
        write_glb(&target, &document.patched_json(), document.bin.as_deref())
    } else {
        buffers.iter().all(copy)
            && engine_fs::virtual_fs::write_file(&target, &document.patched_json()).is_ok()
    };
    if !written {
        let _ = engine_fs::virtual_fs::delete_path(&scratch);
        return original;
    }
    tracing::info!(
        "{}: loaded without the required layer extensions {:?} (their base material is the fallback)",
        source.display(),
        document.layer_requirements()
    );
    LoadablePath {
        path: target,
        source: source.to_path_buf(),
        scratch: Some(scratch),
    }
}

fn write_glb(path: &Path, json: &[u8], bin: Option<&[u8]>) -> bool {
    let pad = |mut bytes: Vec<u8>, with: u8| {
        while bytes.len() % 4 != 0 {
            bytes.push(with);
        }
        bytes
    };
    let json = pad(json.to_vec(), b' ');
    let bin = bin.map(|b| pad(b.to_vec(), 0));
    let total = 12 + 8 + json.len() + bin.as_ref().map_or(0, |b| 8 + b.len());
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    if let Some(bin) = bin {
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
    }
    engine_fs::virtual_fs::write_file(path, &out).is_ok()
}

/// The file of an image of the document from the document's folder. `None` for
/// one the document holds, and for one named by a path of its own.
fn image_path(image: &Value) -> Option<PathBuf> {
    let uri = image["uri"].as_str()?;
    gltf_uri::relative_path(&percent_decode(uri)).filter(|_| !uri.starts_with("data:"))
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(hex) = text.get(i + 1..i + 3)
            && let Ok(value) = u8::from_str_radix(hex, 16)
        {
            out.push(value);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0;
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        } as u32;
        buffer = buffer << 6 | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// Write embedded image `image` of `document` into `dir` (created), named
/// for the model and the image, and give its path. The same bytes at the
/// same name are not rewritten.
pub fn write_embedded_image(
    document: &GltfDocument,
    image: usize,
    dir: &Path,
    stem: &str,
) -> Option<PathBuf> {
    let (bytes, ext) = document.image_bytes(image)?;
    engine_fs::virtual_fs::create_dir_all(dir).ok()?;
    let path = dir.join(format!("{stem}_image{image}.{ext}"));
    if engine_fs::virtual_fs::read_file(&path).ok().as_deref() != Some(bytes.as_slice()) {
        engine_fs::virtual_fs::write_file(&path, &bytes).ok()?;
    }
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(json: Value) -> GltfDocument {
        GltfDocument {
            json,
            bin: Some(vec![1, 2, 3, 4, 0x89, b'P', b'N', b'G', 9, 9]),
            dir: PathBuf::new(),
            is_glb: true,
        }
    }

    #[test]
    fn a_document_names_its_base_colour_images_and_counts_its_triangles() {
        let json = serde_json::json!({
            "materials": [
                {"name": "bark"},
                {"name": "leaf", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}}
            ],
            "textures": [{"source": 1}, {"source": 0}],
            "images": [{"uri": "../tex/leaf%20b.png"}, {"uri": "data:image/png;base64,AAAA"}],
            "accessors": [{"count": 12}, {"count": 9}],
            "meshes": [{"primitives": [{"indices": 0, "attributes": {}}, {"attributes": {"POSITION": 1}}]}],
            "nodes": [{"mesh": 0}, {"name": "empty"}, {"mesh": 0}]
        });
        let doc = document(json.clone());
        assert_eq!(doc.material_names(), ["bark", "leaf"]);
        assert_eq!(doc.base_color_image(1), Some(0));
        assert_eq!(doc.base_color_image(0), None);
        assert!(doc.image_file(0).unwrap().ends_with("../tex/leaf b.png"));
        assert_eq!(doc.image_file(1), None, "held by the document");
        assert_eq!(doc.triangles(), Some(14), "4 + 3 triangles, placed twice");
        let mut strip = json;
        strip["meshes"][0]["primitives"][0]["mode"] = 5.into();
        assert_eq!(document(strip).triangles(), None);
    }

    #[test]
    fn layer_requirements_are_dropped_and_others_stay() {
        let doc = document(serde_json::json!({
            "extensionsRequired": ["KHR_materials_clearcoat", "KHR_draco_mesh_compression"]
        }));
        assert_eq!(doc.layer_requirements(), vec!["KHR_materials_clearcoat"]);
        let patched: Value = serde_json::from_slice(&doc.patched_json()).unwrap();
        assert_eq!(
            patched["extensionsRequired"],
            serde_json::json!(["KHR_draco_mesh_compression"])
        );
        let only = document(serde_json::json!({"extensionsRequired": ["KHR_materials_sheen"]}));
        let patched: Value = serde_json::from_slice(&only.patched_json()).unwrap();
        assert!(patched.get("extensionsRequired").is_none());
    }

    #[test]
    fn embedded_images_are_found_through_buffer_views_and_data_uris() {
        let doc = document(serde_json::json!({
            "buffers": [{"byteLength": 10}],
            "bufferViews": [{"buffer": 0, "byteOffset": 4, "byteLength": 6}],
            "images": [{"bufferView": 0}, {"uri": "color.png"}, {"uri": "data:image/png;base64,iVBORw=="}],
            "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2.0, 3.0]}}},
                    "metallicRoughnessTexture": {"index": 1}
                },
                "emissiveTexture": {"index": 2, "texCoord": 1}
            }]
        }));
        let slots = doc.embedded_slots(0);
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].role, SourceImageRole::BaseColor);
        assert_eq!(slots[0].scale, [2.0, 3.0]);
        assert_eq!(slots[1].role, SourceImageRole::Emissive);
        assert_eq!(slots[1].uv_set, 1);
        let (bytes, ext) = doc.image_bytes(0).unwrap();
        assert_eq!((bytes.len(), ext), (6, "png"));
        let (bytes, ext) = doc.image_bytes(2).unwrap();
        assert_eq!((bytes, ext), (vec![0x89, b'P', b'N', b'G'], "png"));
    }

    #[test]
    fn a_glb_round_trips_through_the_patched_copy() {
        let mut bytes = Vec::new();
        let json = br#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_materials_sheen"]}"#;
        let dir = std::env::temp_dir().join("pulsar_gltf_extras_test");
        engine_fs::virtual_fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.glb");
        assert!(write_glb(&path, json, Some(&[1, 2, 3, 4])));
        bytes.extend(engine_fs::virtual_fs::read_file(&path).unwrap());
        let doc = GltfDocument::read(&path).unwrap();
        assert_eq!(doc.layer_requirements(), vec!["KHR_materials_sheen"]);
        let loadable = loadable(&path, Some(&doc));
        assert_ne!(loadable.path(), path);
        assert_eq!(loadable.path().file_name(), path.file_name());
        let patched = GltfDocument::read(loadable.path()).unwrap();
        assert!(patched.layer_requirements().is_empty());
        assert_eq!(patched.bin, Some(vec![1, 2, 3, 4]));
        let _ = engine_fs::virtual_fs::delete_path(&dir);
    }

    #[test]
    fn base64_decodes() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(percent_decode("a%20b"), "a b");
    }

    /// A folder with `model/` and what `write` puts in it.
    fn folder(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("pulsar_gltf_{name}_{}", std::process::id()));
        let _ = engine_fs::virtual_fs::delete_path(&root);
        engine_fs::virtual_fs::create_dir_all(&root.join("model")).unwrap();
        root
    }

    fn write(path: &Path, bytes: &[u8]) {
        engine_fs::virtual_fs::create_dir_all(path.parent().unwrap()).unwrap();
        engine_fs::virtual_fs::write_file(path, bytes).unwrap();
    }

    fn read(path: &Path) -> Vec<u8> {
        engine_fs::virtual_fs::read_file(path).unwrap_or_default()
    }

    /// `model/model.gltf`, which needs a copy to be loaded.
    fn gltf(root: &Path, buffer: &str, image: &str) -> (PathBuf, GltfDocument) {
        let path = root.join("model/model.gltf");
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsRequired": ["KHR_materials_sheen"],
            "buffers": [{"uri": buffer, "byteLength": 4}],
            "bufferViews": [{"buffer": 0, "byteLength": 4}],
            "images": [{"uri": image}, {"bufferView": 0}],
        });
        write(&path, json.to_string().as_bytes());
        let document = GltfDocument::read(&path).unwrap();
        (path, document)
    }

    #[test]
    fn the_copy_has_the_files_beside_the_model() {
        let root = folder("beside");
        write(&root.join("model/data/a b.bin"), b"data");
        write(&root.join("textures/a.png"), b"image");
        let (path, document) = gltf(&root, "data/a%20b.bin", "../textures/a.png");
        let copy = loadable(&path, Some(&document));
        assert_ne!(copy.path(), path);
        let dir = copy.path().parent().unwrap();
        assert_eq!(read(&dir.join("data/a b.bin")), b"data");
        assert_eq!(read(&dir.join("../textures/a.png")), b"image");
        assert!(
            dir.join("../textures")
                .starts_with(copy.scratch.as_ref().unwrap())
        );
        assert_eq!(document.image_bytes(1).unwrap().0, b"data");
        assert!(
            document
                .image_file(0)
                .unwrap()
                .ends_with("../textures/a.png")
        );
        // The images are the source's, not the copy's, which goes.
        assert_eq!(
            copy.source_of(&dir.join("../textures/a.png")),
            root.join("model/../textures/a.png")
        );
        let scratch = copy.scratch.clone().unwrap();
        drop(copy);
        assert!(!engine_fs::virtual_fs::exists(&scratch).unwrap());
        engine_fs::virtual_fs::delete_path(&root).unwrap();
    }

    #[test]
    fn a_file_elsewhere_is_neither_read_nor_written() {
        let root = folder("elsewhere");
        let outside = root.join("outside.bin");
        write(&outside, b"mine");
        let absolute = outside.to_str().unwrap();
        for buffer in [
            absolute,
            "../outside.bin",
            "%2e%2e/outside.bin",
            "..\\outside.bin",
            "data/../../outside.bin",
        ] {
            let (path, document) = gltf(&root, buffer, "a.png");
            assert_eq!(loadable(&path, Some(&document)).path(), path, "{buffer}");
            assert_eq!(read(&outside), b"mine", "{buffer}");
            assert_eq!(document.image_bytes(1), None, "{buffer}");
        }
        write(&root.join("model/data.bin"), b"data");
        for image in [absolute, "%2Fetc/passwd", "//host/share/a.png", "C:/a.png"] {
            let (path, document) = gltf(&root, "data.bin", image);
            assert_eq!(document.image_file(0), None, "{image}");
            loadable(&path, Some(&document));
            assert_eq!(read(&outside), b"mine", "{image}");
        }
        engine_fs::virtual_fs::delete_path(&root).unwrap();
    }

    #[test]
    fn numbers_and_names_that_make_no_sense_are_no_crash() {
        let most = u64::MAX;
        let doc = document(serde_json::json!({
            "buffers": [{"byteLength": 10}],
            "bufferViews": [{"buffer": 0, "byteOffset": most, "byteLength": most}],
            "images": [{"bufferView": 0}],
            "accessors": [{"count": most}],
            "meshes": [{"primitives": [
                {"indices": 0, "attributes": {}}, {"indices": 0, "attributes": {}},
                {"indices": 0, "attributes": {}}, {"indices": 0, "attributes": {}}
            ]}],
            "nodes": [{"mesh": 0}]
        }));
        assert_eq!(doc.image_bytes(0), None);
        assert_eq!(doc.triangles(), None);
        assert_eq!(percent_decode("%é%2"), "%é%2");
        assert_eq!(percent_decode("a%20"), "a ");
    }
}
