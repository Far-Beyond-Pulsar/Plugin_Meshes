//! What the glTF loader (`solid-gltf`) does not hand on, read from the
//! document's own JSON: the material extensions a surface keeps (emissive
//! strength, transmission, volume attenuation), the images a `.glb` holds
//! inside its binary chunk or as data URIs, and the extensions the file
//! lists as required that only add a layer on top of the base material
//! (`extensionsRequired` fails the loader; the base material is their
//! spec-defined fallback, so the load goes through a copy that does not
//! require them).

use std::path::{Path, PathBuf};

use plugin_editor_api::SourceImageRole;
use serde_json::Value;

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

/// The material extensions of one glTF material the import acts on, and the
/// ones it can only report.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialExtras {
    /// `KHR_materials_emissive_strength`: what the emissive factor is
    /// multiplied by (1 without it).
    pub emissive_strength: f32,
    /// The share of light a thin two-sided surface scatters through itself
    /// (`KHR_materials_diffuse_transmission`: leaves, paper): a multiple of
    /// its colour, kept to [`helio_mats::TRANSMISSION_MAX`] (a dark leaf
    /// passes several times its colour; the frame bounds it by energy).
    pub transmission: f32,
    /// The share of light a surface lets straight through
    /// (`KHR_materials_transmission`: glass): refraction, not scattering.
    pub specular_transmission: f32,
    /// `KHR_materials_ior`: the index of refraction (1.5 without it).
    pub ior: f32,
    /// `KHR_materials_volume`: the thickness of the volume under the surface,
    /// in the mesh's units (0: a thin wall), and the colour white light keeps
    /// after crossing `attenuation_distance` of it (0: no absorption).
    pub thickness: f32,
    pub attenuation_color: [f32; 3],
    pub attenuation_distance: f32,
    /// glTF `doubleSided`: the surface is seen from both sides.
    pub double_sided: bool,
    /// `KHR_materials_sheen`: the sheen colour factor (black: none) and roughness.
    pub sheen_color: [f32; 3],
    pub sheen_roughness: f32,
    /// `KHR_materials_unlit`: the base colour is the colour drawn, lit by nothing.
    pub unlit: bool,
    /// `KHR_materials_specular`: the dielectric specular's colour and weight
    /// (white, 1: none).
    pub specular_color: [f32; 3],
    pub specular_weight: f32,
    /// `KHR_materials_clearcoat`: the coat's strength (0: none) and roughness.
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    /// Layers the surface states that the material has no counterpart for.
    pub unsupported: Vec<&'static str>,
}

impl Default for MaterialExtras {
    fn default() -> Self {
        Self {
            emissive_strength: 1.0,
            transmission: 0.0,
            specular_transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0; 3],
            attenuation_distance: 0.0,
            double_sided: false,
            sheen_color: [0.0; 3],
            sheen_roughness: 0.0,
            unlit: false,
            specular_color: [1.0; 3],
            specular_weight: 1.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            unsupported: Vec::new(),
        }
    }
}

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
/// beside it (`file`, the decoded uri) or embedded (`None`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpecGlossTexture {
    pub image: usize,
    pub uv_set: u32,
    pub file: Option<String>,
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
        let mut extras = MaterialExtras::default();
        let Some(material) = self.json["materials"].get(index) else {
            return extras;
        };
        extras.double_sided = material["doubleSided"].as_bool().unwrap_or(false);
        let ext = &material["extensions"];
        if let Some(strength) = ext["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64()
        {
            extras.emissive_strength = (strength as f32).max(0.0);
        }
        let transmission = ext["KHR_materials_transmission"]["transmissionFactor"]
            .as_f64()
            .or_else(|| ext["KHR_materials_transmission"].is_object().then_some(0.0));
        let diffuse =
            ext["KHR_materials_diffuse_transmission"]["diffuseTransmissionFactor"].as_f64();
        // Glass's weight is a share of the light, at most one. A leaf's is a
        // multiple of its colour (a dark leaf passes several times it), kept
        // to the row's bound (`helio_mats::TRANSMISSION_MAX`; the frame's
        // `surface_transmission_bound` bounds it by energy, not the colour).
        extras.specular_transmission = transmission.unwrap_or(0.0).clamp(0.0, 1.0) as f32;
        extras.transmission = diffuse
            .unwrap_or(0.0)
            .clamp(0.0, helio_mats::TRANSMISSION_MAX as f64) as f32;
        let sheen = &ext["KHR_materials_sheen"];
        if sheen.is_object() {
            extras.sheen_color = sheen["sheenColorFactor"]
                .as_array()
                .map(|c| {
                    let at = |i: usize| {
                        c.get(i)
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0) as f32
                    };
                    [at(0), at(1), at(2)]
                })
                .unwrap_or([0.0; 3]);
            extras.sheen_roughness = sheen["sheenRoughnessFactor"]
                .as_f64()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0) as f32;
        }
        extras.unlit = ext["KHR_materials_unlit"].is_object();
        let coat = &ext["KHR_materials_clearcoat"];
        if coat.is_object() {
            extras.clearcoat = coat["clearcoatFactor"]
                .as_f64()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0) as f32;
            extras.clearcoat_roughness = coat["clearcoatRoughnessFactor"]
                .as_f64()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0) as f32;
        }
        let specular = &ext["KHR_materials_specular"];
        if specular.is_object() {
            if let Some(c) = specular["specularColorFactor"].as_array() {
                let at = |i: usize| c.get(i).and_then(Value::as_f64).unwrap_or(1.0).max(0.0) as f32;
                extras.specular_color = [at(0), at(1), at(2)];
            }
            extras.specular_weight = specular["specularFactor"]
                .as_f64()
                .unwrap_or(1.0)
                .clamp(0.0, 1.0) as f32;
        }
        if let Some(ior) = ext["KHR_materials_ior"]["ior"].as_f64() {
            // glTF: 0 stands for an infinite index (a perfect mirror); the
            // renderer's range tops out below that.
            extras.ior = if ior == 0.0 {
                4.0
            } else {
                (ior as f32).clamp(1.0, 4.0)
            };
        }
        let volume = &ext["KHR_materials_volume"];
        if volume.is_object() {
            extras.thickness = volume["thicknessFactor"].as_f64().unwrap_or(0.0).max(0.0) as f32;
            if let Some(c) = volume["attenuationColor"].as_array() {
                let at = |i: usize| {
                    c.get(i)
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0) as f32
                };
                extras.attenuation_color = [at(0), at(1), at(2)];
            }
            extras.attenuation_distance = volume["attenuationDistance"]
                .as_f64()
                .filter(|d| d.is_finite() && *d > 0.0)
                .unwrap_or(0.0) as f32;
        }
        for (name, label) in [
            ("KHR_materials_iridescence", "iridescence"),
            ("KHR_materials_anisotropy", "anisotropy"),
            ("KHR_materials_scatter", "scatter"),
        ] {
            if ext[name].is_object() {
                extras.unsupported.push(label);
            }
        }
        extras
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
                    file: if self.image_is_embedded(image) {
                        None
                    } else {
                        self.json["images"][image]["uri"]
                            .as_str()
                            .map(percent_decode)
                    },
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
    /// ([`Self::image_bytes`] otherwise).
    pub fn image_file(&self, image: usize) -> Option<PathBuf> {
        let uri = self.json["images"].get(image)?["uri"].as_str()?;
        (!uri.starts_with("data:")).then(|| self.dir.join(percent_decode(uri)))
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
            mesh["primitives"].as_array()?.iter().try_fold(0, |sum, p| {
                let accessor = p["indices"]
                    .as_u64()
                    .or_else(|| p["attributes"]["POSITION"].as_u64())?;
                let count = self.json["accessors"].get(accessor as usize)?["count"].as_u64()?;
                (p["mode"].as_u64().unwrap_or(4) == 4).then_some(sum + count / 3)
            })
        };
        let nodes = self.json["nodes"].as_array()?;
        nodes
            .iter()
            .filter_map(|node| node["mesh"].as_u64())
            .try_fold(0, |sum, mesh| {
                Some(sum + of_mesh(self.json["meshes"].get(mesh as usize)?)?)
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
                engine_fs::virtual_fs::read_file(&self.dir.join(percent_decode(uri))).ok()?
            }
            None => return None,
        };
        data.get(offset..offset + length).map(<[u8]>::to_vec)
    }

    /// External files the document names (buffers, images), for a copy
    /// beside which they must still be found.
    fn external_files(&self) -> Vec<String> {
        let mut files = Vec::new();
        for list in ["buffers", "images"] {
            for entry in self.json[list].as_array().into_iter().flatten() {
                if let Some(uri) = entry["uri"].as_str() {
                    if !uri.starts_with("data:") && !uri.contains("://") {
                        files.push(percent_decode(uri));
                    }
                }
            }
        }
        files
    }
}

/// A source the loader reads: the original, or a copy without the layer-only
/// requirements, removed when this is dropped.
pub struct LoadablePath {
    path: PathBuf,
    scratch: Option<PathBuf>,
}

impl LoadablePath {
    pub fn path(&self) -> &Path {
        &self.path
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
    if engine_fs::virtual_fs::create_dir_all(&scratch).is_err() {
        return original;
    }
    let target = scratch.join(name);
    let written = if document.is_glb {
        write_glb(&target, &document.patched_json(), document.bin.as_deref())
    } else {
        let copied = document.external_files().iter().all(|file| {
            let to = scratch.join(file);
            to.parent()
                .is_none_or(|p| engine_fs::virtual_fs::create_dir_all(p).is_ok())
                && engine_fs::virtual_fs::copy(&document.dir.join(file), &to).is_ok()
        });
        copied && engine_fs::virtual_fs::write_file(&target, &document.patched_json()).is_ok()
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

/// A `.glb`'s JSON chunk and binary chunk.
fn split_glb(bytes: &[u8]) -> Option<(&[u8], Option<&[u8]>)> {
    if bytes.get(..4)? != b"glTF" {
        return None;
    }
    let mut at = 12;
    let mut json = None;
    let mut bin = None;
    while at + 8 <= bytes.len() {
        let length = u32::from_le_bytes(bytes[at..at + 4].try_into().ok()?) as usize;
        let kind = &bytes[at + 4..at + 8];
        let body = bytes.get(at + 8..at + 8 + length)?;
        match kind {
            b"JSON" => json = Some(body),
            b"BIN\0" => bin = Some(body),
            _ => {}
        }
        at += 8 + length;
    }
    Some((json?, bin))
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(value) = u8::from_str_radix(&text[i + 1..i + 3], 16) {
                out.push(value);
                i += 3;
                continue;
            }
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
    fn a_surface_keeps_its_emission_strength_transmission_and_volume() {
        let doc = document(serde_json::json!({"materials": [{
            "extensions": {
                "KHR_materials_emissive_strength": {"emissiveStrength": 16.0},
                "KHR_materials_transmission": {"transmissionFactor": 0.75},
                "KHR_materials_volume": {
                    "thicknessFactor": 1.0,
                    "attenuationDistance": 2.0,
                    "attenuationColor": [0.25, 1.0, 0.25]
                },
                "KHR_materials_clearcoat": {"clearcoatFactor": 1.0}
            }
        }, {}]}));
        let extras = doc.material(0);
        assert_eq!(extras.emissive_strength, 16.0);
        assert_eq!(extras.specular_transmission, 0.75);
        assert_eq!(extras.transmission, 0.0);
        assert_eq!(extras.thickness, 1.0);
        assert_eq!(extras.attenuation_color, [0.25, 1.0, 0.25]);
        assert_eq!(extras.attenuation_distance, 2.0);
        assert_eq!(extras.ior, 1.5);
        assert!(
            !extras.double_sided,
            "glTF materials are one-sided unless they say"
        );
        assert_eq!(extras.clearcoat, 1.0);
        assert!(extras.unsupported.is_empty());
        assert_eq!(doc.material(1), MaterialExtras::default());
        assert_eq!(doc.material(7), MaterialExtras::default());
    }

    #[test]
    fn a_specular_colour_and_weight_are_read_not_dropped() {
        let doc = document(serde_json::json!({"materials": [{
            "extensions": {"KHR_materials_specular": {"specularColorFactor": [10.0, 0.6, 0.0], "specularFactor": 0.5}}
        }]}));
        let extras = doc.material(0);
        assert_eq!(extras.specular_color, [10.0, 0.6, 0.0]);
        assert_eq!(extras.specular_weight, 0.5);
        assert!(extras.unsupported.is_empty());
    }

    #[test]
    fn a_sheen_layer_is_read_not_dropped() {
        let doc = document(serde_json::json!({"materials": [{
            "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [0.05, 0.17, 0.5], "sheenRoughnessFactor": 0.6}}
        }]}));
        let extras = doc.material(0);
        assert_eq!(extras.sheen_color, [0.05, 0.17, 0.5]);
        assert_eq!(extras.sheen_roughness, 0.6);
        assert!(extras.unsupported.is_empty());
    }

    #[test]
    fn diffuse_transmission_is_the_thin_two_sided_transmission() {
        let doc = document(serde_json::json!({"materials": [{
            "extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 0.5}}
        }]}));
        assert_eq!(doc.material(0).transmission, 0.5);
        assert_eq!(doc.material(0).specular_transmission, 0.0);
    }

    #[test]
    fn diffuse_transmission_keeps_the_reference_foliage_s_values_and_the_row_bounds_them() {
        // The reference foliage's leaves pass 1.1 to 2.8 times their colour:
        // a dark leaf's light through is several times it and still inside
        // the energy bound. The import keeps them; the row's bound is the
        // only cap (glass's weight stays a share, at most one).
        let doc = document(serde_json::json!({"materials": [
            {"extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 1.1}}},
            {"extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 2.8}}},
            {"extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 70.0}}},
            {"extensions": {
                "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 2.4},
                "KHR_materials_transmission": {"transmissionFactor": 9.0}
            }},
        ]}));
        assert_eq!(doc.material(0).transmission, 1.1);
        assert_eq!(doc.material(1).transmission, 2.8);
        assert_eq!(doc.material(2).transmission, helio_mats::TRANSMISSION_MAX);
        assert_eq!(doc.material(3).transmission, 2.4);
        assert_eq!(
            doc.material(3).specular_transmission,
            1.0,
            "glass's weight is a share"
        );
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
}
