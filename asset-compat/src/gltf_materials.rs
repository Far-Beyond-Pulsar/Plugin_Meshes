//! The material extensions the glTF loader (`solid-gltf`) does not hand on,
//! read from the document's own JSON: the one reading of them, for the
//! material rows of a scene loaded here ([`apply`]) and for the import of a
//! source as assets (`meshes_component`'s `gltf_extras`).

use std::path::Path;

use helio_mats::{FLAG_ALPHA_BLEND, FLAG_TRANSPARENT_ONLY, MaterialGlass, MaterialRow};
use serde_json::Value;

/// The material extensions of one glTF material a reader acts on, and the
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

impl MaterialExtras {
    /// The extras of a document's material `material`.
    pub fn read(material: &Value) -> Self {
        let mut extras = Self::default();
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

    /// The glass the surface is, its weight 0 where it is none.
    pub fn glass(&self) -> MaterialGlass {
        MaterialGlass {
            weight: self.specular_transmission,
            ior: self.ior,
            thickness: self.thickness,
            absorption: MaterialGlass::absorption_of(
                self.attenuation_color,
                self.attenuation_distance,
            ),
        }
        .sanitized()
    }
}

/// [`apply`] for the source at `path`.
pub(crate) fn apply_file(path: &Path, scene: &mut crate::ConvertedScene) {
    if let Some(bytes) = crate::texture_loader::gltf_document(path) {
        apply(&bytes, scene);
    }
}

/// Give the material rows of `scene`, loaded from the glTF in `bytes`
/// (`.gltf` or `.glb`; anything else is left as it is), what the loader left
/// out: the emission's strength and glass.
pub(crate) fn apply(bytes: &[u8], scene: &mut crate::ConvertedScene) {
    let json = split_glb(bytes).map_or(bytes, |(json, _)| json);
    let Ok(document) = serde_json::from_slice::<Value>(json) else {
        return;
    };
    let Some(materials) = document["materials"].as_array() else {
        return;
    };
    for (row, material) in scene.materials.iter_mut().zip(materials) {
        let extras = MaterialExtras::read(material);
        for c in &mut row.gpu.emissive[..3] {
            *c *= extras.emissive_strength;
        }
        let glass = extras.glass();
        if glass.weight > 0.0 {
            row.gpu = MaterialRow::from(row.gpu).with_glass(glass).into();
            // What is behind shows through it: the transparent drawer's.
            row.gpu.flags |= FLAG_ALPHA_BLEND | FLAG_TRANSPARENT_ONLY;
        }
    }
}

/// A `.glb`'s JSON chunk and binary chunk.
pub fn split_glb(bytes: &[u8]) -> Option<(&[u8], Option<&[u8]>)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn read(json: Value) -> Vec<MaterialExtras> {
        json["materials"]
            .as_array()
            .unwrap()
            .iter()
            .map(MaterialExtras::read)
            .collect()
    }

    #[test]
    fn a_surface_keeps_its_emission_strength_transmission_and_volume() {
        let read = read(serde_json::json!({"materials": [{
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
        let extras = &read[0];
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
        assert_eq!(read[1], MaterialExtras::default());
    }

    #[test]
    fn a_specular_colour_and_weight_are_read_not_dropped() {
        let read = read(serde_json::json!({"materials": [{
            "extensions": {"KHR_materials_specular": {"specularColorFactor": [10.0, 0.6, 0.0], "specularFactor": 0.5}}
        }]}));
        let extras = &read[0];
        assert_eq!(extras.specular_color, [10.0, 0.6, 0.0]);
        assert_eq!(extras.specular_weight, 0.5);
        assert!(extras.unsupported.is_empty());
    }

    #[test]
    fn a_sheen_layer_is_read_not_dropped() {
        let read = read(serde_json::json!({"materials": [{
            "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [0.05, 0.17, 0.5], "sheenRoughnessFactor": 0.6}}
        }]}));
        let extras = &read[0];
        assert_eq!(extras.sheen_color, [0.05, 0.17, 0.5]);
        assert_eq!(extras.sheen_roughness, 0.6);
        assert!(extras.unsupported.is_empty());
    }

    #[test]
    fn diffuse_transmission_is_the_thin_two_sided_transmission() {
        let read = read(serde_json::json!({"materials": [{
            "extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 0.5}}
        }]}));
        assert_eq!(read[0].transmission, 0.5);
        assert_eq!(read[0].specular_transmission, 0.0);
    }

    #[test]
    fn diffuse_transmission_keeps_the_reference_foliage_s_values_and_the_row_bounds_them() {
        // The reference foliage's leaves pass 1.1 to 2.8 times their colour:
        // a dark leaf's light through is several times it and still inside
        // the energy bound. The import keeps them; the row's bound is the
        // only cap (glass's weight stays a share, at most one).
        let read = read(serde_json::json!({"materials": [
            {"extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 1.1}}},
            {"extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 2.8}}},
            {"extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 70.0}}},
            {"extensions": {
                "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 2.4},
                "KHR_materials_transmission": {"transmissionFactor": 9.0}
            }},
        ]}));
        assert_eq!(read[0].transmission, 1.1);
        assert_eq!(read[1].transmission, 2.8);
        assert_eq!(read[2].transmission, helio_mats::TRANSMISSION_MAX);
        assert_eq!(read[3].transmission, 2.4);
        assert_eq!(
            read[3].specular_transmission, 1.0,
            "glass's weight is a share"
        );
    }
}
