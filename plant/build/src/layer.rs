//! The plant's edit layer (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`, section 5, D16): placement edits over an untouched
//! source, the per-plant overrides and the material overrides, with no UI. One implementation for the editor
//! (which re-exports it) and the cook, so what the editor shows is what the cook builds.
//!
//! An edit names a placement by its **key** (the prototype's content hash and the transform on a 0.1 mm / 1e-4
//! grid, hashed), not by its index. [`apply`] is a pure function of the source and the edits. The layer is JSON
//! beside the source, `<name>.plantedit`, at most [`MAX_EDIT_BYTES`] (16 MiB, refused on read and write).
//!
//! **The cook's key.** [`Layer::cook_hash`] is 0 for a layer that changes nothing the cook builds, otherwise a
//! hash of the tuning overrides, the material overrides and the placement edits. The cooked plant stores
//! `OPTIONS_HASH ^ cook_hash` as its options hash, so a changed layer recooks and a missing, empty or
//! bias-only layer leaves the cook's output byte for byte what it was. `level_bias` and `base` are not in it:
//! the bias is applied when levels are chosen (D21), and the source's own hash is already in the key.

use helio_clade_format::fnv1a64;
use helio_clade_format::source::{Affine, MaterialRole, Placement, PlantSource};
use helio_clade_format::thinning::{
    quantize_exponent, PlantTuning, MAX_BOOSTS, PART_PX, TWIG_CAPS, TWIG_PX,
};
use serde_json::{json, Map, Value};

pub const EXTENSION: &str = "plantedit";
/// The largest layer written or read (a fully re-seeded beech is about 0.2 MB).
pub const MAX_EDIT_BYTES: usize = 16 << 20;
const VERSION: u64 = 1;
/// The level bias range (a multiple of the project's pixel error, D21).
pub const BIAS_RANGE: (f32, f32) = (0.25, 4.0);

/// A placement's identity: its prototype's content hash and its transform on a 0.1 mm grid (the
/// 3x3 part to 1e-4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key(pub u64);

impl Key {
    pub fn of(prototype_hash: u64, t: &Affine) -> Self {
        let mut bytes = Vec::with_capacity(8 + 48);
        bytes.extend_from_slice(&prototype_hash.to_le_bytes());
        for row in t {
            for v in row {
                bytes.extend_from_slice(&((v * 1.0e4).round() as i32).to_le_bytes());
            }
        }
        Self(fnv1a64(&bytes))
    }
}

/// What each prototype is, as a hash of its pieces (mesh index and transform): the part of a key
/// that survives a re-ordering of the prototypes. A mesh's own content is not in it (the source
/// names meshes by index); a prototype out of range hashes as 0.
pub fn prototype_hashes(source: &PlantSource) -> Vec<u64> {
    source
        .prototypes
        .iter()
        .map(|p| {
            let mut bytes = Vec::with_capacity(p.pieces.len() * 52);
            for piece in &p.pieces {
                bytes.extend_from_slice(&piece.mesh.to_le_bytes());
                for v in piece.transform.iter().flatten() {
                    bytes.extend_from_slice(&((v * 1.0e4).round() as i32).to_le_bytes());
                }
            }
            fnv1a64(&bytes)
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edit {
    /// The placement with this key takes this transform.
    Move { key: Key, to: Affine },
    /// The placement with this key is gone.
    Delete { key: Key },
    /// A new placement of a prototype.
    Add { prototype: u32, transform: Affine },
}

/// The live per-plant overrides. `None` / 1: the cook's own choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overrides {
    /// Multiplies the pixel error for this plant (above 1 draws coarser levels, below finer).
    pub level_bias: f32,
    /// One of [`TWIG_CAPS`].
    pub twig_cap: Option<f32>,
    /// One of [`PART_PX`].
    pub part_px: Option<f32>,
    /// Leaf and twig exponents, on the cook's 1/256 grid.
    pub exponents: Option<[f32; 2]>,
    /// One of [`TWIG_PX`]: this plant's `min_twig_px`.
    pub twig_px: Option<f32>,
    /// One of [`MAX_BOOSTS`]: this plant's foliage growth cap. Above the setting's 3 fewer leaves are
    /// drawn from far away, to hold a triangle budget; the cook never chooses it.
    pub max_boost: Option<f32>,
}

impl Default for Overrides {
    fn default() -> Self {
        Self::NONE
    }
}

impl Overrides {
    pub const NONE: Self = Self {
        level_bias: 1.0,
        twig_cap: None,
        part_px: None,
        exponents: None,
        twig_px: None,
        max_boost: None,
    };

    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }

    /// How many rows differ from the cook's choice.
    pub fn count(&self) -> usize {
        usize::from(self.level_bias != 1.0)
            + usize::from(self.twig_cap.is_some())
            + usize::from(self.part_px.is_some())
            + usize::from(self.exponents.is_some())
            + usize::from(self.twig_px.is_some())
            + usize::from(self.max_boost.is_some())
    }

    /// The tuning the decision reads: the cook's own, with these over it.
    pub fn apply(&self, cooked: PlantTuning) -> PlantTuning {
        PlantTuning {
            exponents: self
                .exponents
                .map_or(cooked.exponents, |e| e.map(quantize_exponent)),
            twig_cap: self.twig_cap.unwrap_or(cooked.twig_cap),
            part_px: self.part_px.unwrap_or(cooked.part_px),
            twig_px: self.twig_px.unwrap_or(cooked.twig_px),
            max_boost: self.max_boost.unwrap_or(cooked.max_boost),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(BIAS_RANGE.0..=BIAS_RANGE.1).contains(&self.level_bias) || !self.level_bias.is_finite()
        {
            return Err(format!(
                "level bias {} is outside {}..{}",
                self.level_bias, BIAS_RANGE.0, BIAS_RANGE.1
            ));
        }
        if let Some(c) = self.twig_cap.filter(|c| !TWIG_CAPS.contains(c)) {
            return Err(format!("twig cap {c} is not one of {TWIG_CAPS:?}"));
        }
        if let Some(p) = self.part_px.filter(|p| !PART_PX.contains(p)) {
            return Err(format!("part size {p} is not one of {PART_PX:?}"));
        }
        if let Some(p) = self.twig_px.filter(|p| !TWIG_PX.contains(p)) {
            return Err(format!("twig width {p} is not one of {TWIG_PX:?}"));
        }
        if let Some(b) = self.max_boost.filter(|b| !MAX_BOOSTS.contains(b)) {
            return Err(format!("leaf growth {b} is not one of {MAX_BOOSTS:?}"));
        }
        if let Some(e) = self.exponents.filter(|e| {
            e.iter()
                .any(|x| !x.is_finite() || quantize_exponent(*x) != *x)
        }) {
            return Err(format!(
                "exponents {e:?} are not on the cook's 1/256 grid in 0.5..1.5"
            ));
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        if self.level_bias != 1.0 {
            m.insert("level_bias".into(), json!(self.level_bias));
        }
        if let Some(c) = self.twig_cap {
            m.insert("twig_cap".into(), json!(c));
        }
        if let Some(p) = self.part_px {
            m.insert("part_px".into(), json!(p));
        }
        if let Some(e) = self.exponents {
            m.insert("exponents".into(), json!(e));
        }
        if let Some(p) = self.twig_px {
            m.insert("twig_px".into(), json!(p));
        }
        if let Some(b) = self.max_boost {
            m.insert("max_boost".into(), json!(b));
        }
        Value::Object(m)
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let m = v.as_object().ok_or("overrides must be an object")?;
        let f = |k: &str| -> Result<Option<f32>, String> {
            m.get(k)
                .map(|x| {
                    x.as_f64()
                        .map(|x| x as f32)
                        .ok_or_else(|| format!("{k} must be a number"))
                })
                .transpose()
        };
        let exponents = match m.get("exponents") {
            None => None,
            Some(Value::Array(a)) if a.len() == 2 => {
                let n = |i: usize| {
                    a[i].as_f64()
                        .map(|x| x as f32)
                        .ok_or("exponents must be two numbers")
                };
                Some([n(0)?, n(1)?])
            }
            Some(_) => return Err("exponents must be two numbers".into()),
        };
        for k in m.keys() {
            if ![
                "level_bias",
                "twig_cap",
                "part_px",
                "exponents",
                "twig_px",
                "max_boost",
            ]
            .contains(&k.as_str())
            {
                return Err(format!("unknown override {k}"));
            }
        }
        let o = Self {
            level_bias: f("level_bias")?.unwrap_or(1.0),
            twig_cap: f("twig_cap")?,
            part_px: f("part_px")?,
            exponents,
            twig_px: f("twig_px")?,
            max_boost: f("max_boost")?,
        };
        o.validate()?;
        Ok(o)
    }
}

/// Whether a plant material is cooked as bark or as foliage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Solid,
    Foliage,
}

/// Keys a material override once had: stored and never changing the picture (a composed plant draws with the mesh
/// section's material). A file that has them still loads; they are read over and not written again.
const RETIRED_MATERIAL_KEYS: [&str; 2] = ["alpha_cutoff", "two_sided"];

/// One material's cook and host overrides (all `None`: none).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaterialOverride {
    pub material: u32,
    pub role: Option<Role>,
    /// The `.mesh` section the material draws with.
    pub section: Option<u32>,
}

impl MaterialOverride {
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("material".into(), json!(self.material));
        if let Some(r) = self.role {
            m.insert(
                "role".into(),
                json!(if r == Role::Solid { "solid" } else { "foliage" }),
            );
        }
        if let Some(s) = self.section {
            m.insert("section".into(), json!(s));
        }
        Value::Object(m)
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let m = v
            .as_object()
            .ok_or("a material override must be an object")?;
        let u = |k: &str| -> Result<Option<u32>, String> {
            m.get(k)
                .map(|x| {
                    x.as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| format!("{k} must be a whole number"))
                })
                .transpose()
        };
        let role = match m.get("role").map(|r| r.as_str()) {
            None => None,
            Some(Some("solid")) => Some(Role::Solid),
            Some(Some("foliage")) => Some(Role::Foliage),
            Some(_) => return Err("role must be \"solid\" or \"foliage\"".into()),
        };
        for k in m.keys() {
            if !["material", "role", "section"].contains(&k.as_str())
                && !RETIRED_MATERIAL_KEYS.contains(&k.as_str())
            {
                return Err(format!("unknown material override {k}"));
            }
        }
        Ok(Self {
            material: u("material")?.ok_or("a material override needs a material")?,
            role,
            section: u("section")?,
        })
    }
}

/// The plant with `edits` applied, and the edits that found no placement (orphans: a key that is no
/// longer in the source, or already deleted). Nothing is dropped silently: the caller shows them.
pub fn apply(source: &PlantSource, edits: &[Edit]) -> (PlantSource, Vec<Edit>) {
    let hashes = prototype_hashes(source);
    let hash = |p: u32| hashes.get(p as usize).copied().unwrap_or(0);
    let mut plant = source.clone();
    let mut keys: Vec<Option<Key>> = plant
        .placements
        .iter()
        .map(|p| Some(Key::of(hash(p.prototype), &p.transform)))
        .collect();
    let mut orphans = Vec::new();
    for edit in edits {
        match *edit {
            Edit::Move { key, to } => match keys.iter().position(|k| *k == Some(key)) {
                Some(i) => {
                    plant.placements[i].transform = to;
                    keys[i] = Some(Key::of(hash(plant.placements[i].prototype), &to));
                }
                None => orphans.push(*edit),
            },
            Edit::Delete { key } => match keys.iter().position(|k| *k == Some(key)) {
                Some(i) => keys[i] = None,
                None => orphans.push(*edit),
            },
            Edit::Add {
                prototype,
                transform,
            } => {
                plant.placements.push(Placement {
                    prototype,
                    transform,
                });
                keys.push(Some(Key::of(hash(prototype), &transform)));
            }
        }
    }
    let mut i = 0;
    plant.placements.retain(|_| {
        let keep = keys[i].is_some();
        i += 1;
        keep
    });
    (plant, orphans)
}

/// What a `.plantedit` holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layer {
    /// The source's hash the layer was made against (shown when the source has changed since).
    pub base: Option<u64>,
    pub overrides: Overrides,
    pub materials: Vec<MaterialOverride>,
    pub edits: Vec<Edit>,
}

fn transform_json(t: &Affine) -> Value {
    Value::Array(t.iter().flatten().map(|v| json!(*v)).collect())
}

fn transform_of(v: &Value) -> Result<Affine, String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 12)
        .ok_or("a transform is twelve numbers")?;
    let mut t = [[0.0f32; 4]; 3];
    for (i, x) in a.iter().enumerate() {
        let f = x.as_f64().ok_or("a transform is twelve numbers")? as f32;
        if !f.is_finite() {
            return Err("a transform number is not finite".into());
        }
        t[i / 4][i % 4] = f;
    }
    Ok(t)
}

fn key_of(v: &Value) -> Result<Key, String> {
    let s = v.as_str().ok_or("a key is a hex string")?;
    u64::from_str_radix(s, 16)
        .map(Key)
        .map_err(|_| format!("bad key {s}"))
}

pub fn encode(layer: &Layer) -> Result<Vec<u8>, String> {
    let edits: Vec<Value> = layer
        .edits
        .iter()
        .map(|e| match e {
            Edit::Move { key, to } => {
                json!({"op": "move", "key": format!("{:016x}", key.0), "to": transform_json(to)})
            }
            Edit::Delete { key } => json!({"op": "delete", "key": format!("{:016x}", key.0)}),
            Edit::Add {
                prototype,
                transform,
            } => {
                json!({"op": "add", "prototype": prototype, "transform": transform_json(transform)})
            }
        })
        .collect();
    let mut doc = json!({
        "version": VERSION,
        "overrides": layer.overrides.to_json(),
        "materials": layer.materials.iter().map(MaterialOverride::to_json).collect::<Vec<_>>(),
        "edits": edits,
    });
    if let Some(b) = layer.base {
        doc["base"] = json!(format!("{b:016x}"));
    }
    let bytes = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
    if bytes.len() > MAX_EDIT_BYTES {
        return Err(format!(
            "the edit layer is {} bytes, over the {MAX_EDIT_BYTES} byte limit",
            bytes.len()
        ));
    }
    Ok(bytes)
}

pub fn decode(bytes: &[u8]) -> Result<Layer, String> {
    if bytes.len() > MAX_EDIT_BYTES {
        return Err(format!(
            "edit layer is {} bytes, over the {MAX_EDIT_BYTES} byte limit",
            bytes.len()
        ));
    }
    let doc: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("not an edit layer: {e}"))?;
    let o = doc.as_object().ok_or("not an edit layer")?;
    match o.get("version").and_then(Value::as_u64) {
        Some(VERSION) => {}
        Some(v) => return Err(format!("edit layer version {v}, expected {VERSION}")),
        None => return Err("edit layer has no version".into()),
    }
    let base = o
        .get("base")
        .map(|b| {
            b.as_str()
                .and_then(|s| u64::from_str_radix(s, 16).ok())
                .ok_or("bad base")
        })
        .transpose()?;
    let overrides = o
        .get("overrides")
        .map(Overrides::from_json)
        .transpose()?
        .unwrap_or_default();
    let materials = match o.get("materials") {
        None => Vec::new(),
        Some(Value::Array(a)) => a
            .iter()
            .map(MaterialOverride::from_json)
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("materials must be a list".into()),
    };
    let mut edits = Vec::new();
    for e in o
        .get("edits")
        .and_then(Value::as_array)
        .map_or(&[][..], |a| a.as_slice())
    {
        let m = e.as_object().ok_or("an edit must be an object")?;
        let get = |k: &str| m.get(k).ok_or_else(|| format!("an edit needs {k}"));
        edits.push(match m.get("op").and_then(Value::as_str) {
            Some("move") => Edit::Move {
                key: key_of(get("key")?)?,
                to: transform_of(get("to")?)?,
            },
            Some("delete") => Edit::Delete {
                key: key_of(get("key")?)?,
            },
            Some("add") => Edit::Add {
                prototype: get("prototype")?
                    .as_u64()
                    .and_then(|p| u32::try_from(p).ok())
                    .ok_or("bad prototype")?,
                transform: transform_of(get("transform")?)?,
            },
            other => return Err(format!("unknown edit {other:?}")),
        });
    }
    Ok(Layer {
        base,
        overrides,
        materials,
        edits,
    })
}

impl Layer {
    /// What the cook's key takes from this layer: 0 when nothing in it changes what is cooked.
    pub fn cook_hash(&self) -> u64 {
        let mut b: Vec<u8> = Vec::new();
        let f = |b: &mut Vec<u8>, tag: u8, v: f32| {
            b.push(tag);
            b.extend_from_slice(&v.to_le_bytes());
        };
        if let Some(c) = self.overrides.twig_cap {
            f(&mut b, b'c', c);
        }
        if let Some(p) = self.overrides.part_px {
            f(&mut b, b'p', p);
        }
        if let Some(e) = self.overrides.exponents {
            f(&mut b, b'x', e[0]);
            f(&mut b, b'y', e[1]);
        }
        // Only when set, so a layer without one keeps the key it was cooked under.
        if let Some(p) = self.overrides.twig_px {
            f(&mut b, b't', p);
        }
        if let Some(boost) = self.overrides.max_boost {
            f(&mut b, b'g', boost);
        }
        for m in &self.materials {
            if m.is_empty() {
                continue;
            }
            b.push(b'm');
            b.extend_from_slice(&m.material.to_le_bytes());
            b.push(match m.role {
                None => 0,
                Some(Role::Solid) => 1,
                Some(Role::Foliage) => 2,
            });
            // What the retired alpha cutoff and two-sided overrides hashed when unset, so a layer that never had
            // them keeps the key it was cooked under.
            f(&mut b, b'a', -1.0);
            b.push(0);
            // Only when set, so a layer without one keeps the key it was cooked under.
            if let Some(s) = m.section {
                b.push(b's');
                b.extend_from_slice(&s.to_le_bytes());
            }
        }
        for e in &self.edits {
            match *e {
                Edit::Move { key, to } => {
                    b.push(b'M');
                    b.extend_from_slice(&key.0.to_le_bytes());
                    b.extend_from_slice(&transform_bytes(&to));
                }
                Edit::Delete { key } => {
                    b.push(b'D');
                    b.extend_from_slice(&key.0.to_le_bytes());
                }
                Edit::Add {
                    prototype,
                    transform,
                } => {
                    b.push(b'A');
                    b.extend_from_slice(&prototype.to_le_bytes());
                    b.extend_from_slice(&transform_bytes(&transform));
                }
            }
        }
        if b.is_empty() {
            0
        } else {
            fnv1a64(&b)
        }
    }

    /// The `(material, section)` overrides: which mesh section a material draws with. The cook stores them in the
    /// composed plant, which the host of the editor and of a packaged game reads.
    pub fn section_overrides(&self) -> Vec<(u32, u32)> {
        self.materials
            .iter()
            .filter_map(|m| m.section.map(|s| (m.material, s)))
            .collect()
    }

    /// The source the cook builds from: the placement edits applied, then the material overrides' roles over the
    /// source's materials. A `section` override changes nothing of the source (see
    /// [`Layer::section_overrides`]). With nothing to apply the source comes back unchanged.
    pub fn apply_to_source(&self, source: &PlantSource) -> Applied {
        let (mut plant, orphans) = if self.edits.is_empty() {
            (source.clone(), Vec::new())
        } else {
            apply(source, &self.edits)
        };
        let mut unknown_materials = Vec::new();
        for m in &self.materials {
            let Some(target) = plant.materials.get_mut(m.material as usize) else {
                unknown_materials.push(m.material);
                continue;
            };
            if let Some(r) = m.role {
                target.role = if r == Role::Solid {
                    MaterialRole::Solid
                } else {
                    MaterialRole::Foliage
                };
            }
        }
        Applied {
            source: plant,
            orphans,
            unknown_materials,
        }
    }
}

/// [`Layer::apply_to_source`]'s result: nothing is dropped silently.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    pub source: PlantSource,
    /// Edits that found no placement.
    pub orphans: Vec<Edit>,
    /// Material overrides naming a material the source does not have.
    pub unknown_materials: Vec<u32>,
}

fn transform_bytes(t: &Affine) -> Vec<u8> {
    t.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
}

impl MaterialOverride {
    /// Whether the override sets nothing.
    fn is_empty(&self) -> bool {
        self.role.is_none() && self.section.is_none()
    }
}

#[cfg(test)]
mod edit_tests {
    use super::*;

    fn at(x: f32, y: f32) -> Affine {
        [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, 0.0]]
    }

    fn plant() -> PlantSource {
        use helio_clade_format::source::{Piece, Prototype};
        let proto = |m: u32| Prototype {
            pieces: vec![Piece {
                mesh: m,
                transform: at(0.0, 0.0),
            }],
        };
        PlantSource {
            prototypes: vec![proto(0), proto(1)],
            placements: (0..6)
                .map(|i| Placement {
                    prototype: i % 2,
                    transform: at(i as f32, 0.0),
                })
                .collect(),
            ..PlantSource::default()
        }
    }

    fn key(p: &PlantSource, i: usize) -> Key {
        Key::of(
            prototype_hashes(p)[p.placements[i].prototype as usize],
            &p.placements[i].transform,
        )
    }

    #[test]
    fn edits_apply_by_key_in_a_fixed_order() {
        let p = plant();
        let edits = [
            Edit::Move {
                key: key(&p, 1),
                to: at(1.0, 5.0),
            },
            Edit::Delete { key: key(&p, 3) },
            Edit::Add {
                prototype: 1,
                transform: at(9.0, 9.0),
            },
            Edit::Add {
                prototype: 0,
                transform: at(8.0, 8.0),
            },
        ];
        let (a, orphans) = apply(&p, &edits);
        assert!(orphans.is_empty());
        assert_eq!(a.placements.len(), 7);
        assert_eq!(a.placements[1].transform, at(1.0, 5.0));
        assert_eq!(
            &a.placements[5].transform,
            &at(9.0, 9.0),
            "the added ones come last, in order"
        );
        assert_eq!(apply(&p, &edits).0, a, "deterministic");
        // A re-ordered source keeps every edit: the keys name placements, not indices.
        let mut shuffled = p.clone();
        shuffled.placements.reverse();
        let (b, none) = apply(&shuffled, &edits);
        assert!(none.is_empty());
        let keys = |s: &PlantSource| {
            let h = prototype_hashes(s);
            let mut k: Vec<u64> = s
                .placements
                .iter()
                .map(|p| Key::of(h[p.prototype as usize], &p.transform).0)
                .collect();
            k.sort_unstable();
            k
        };
        assert_eq!(keys(&a), keys(&b));
    }

    #[test]
    fn re_ordering_the_prototypes_keeps_every_edit() {
        let p = plant();
        let edit = Edit::Move {
            key: key(&p, 3),
            to: at(3.0, 7.0),
        };
        // The same plant with its two prototypes swapped (and the placements re-pointed).
        let mut swapped = p.clone();
        swapped.prototypes.reverse();
        for pl in &mut swapped.placements {
            pl.prototype = 1 - pl.prototype;
        }
        let (a, orphans) = apply(&swapped, &[edit]);
        assert!(
            orphans.is_empty(),
            "the key follows the prototype's content, not its index"
        );
        assert_eq!(a.placements[3].transform, at(3.0, 7.0));
    }

    #[test]
    fn a_missing_key_is_an_orphan_and_nothing_else_changes() {
        let p = plant();
        let gone = Edit::Delete { key: Key(1) };
        let moved = Edit::Move {
            key: key(&p, 0),
            to: at(0.0, 1.0),
        };
        let (a, orphans) = apply(&p, &[gone, moved]);
        assert_eq!(orphans, vec![gone]);
        assert_eq!(a.placements[0].transform, at(0.0, 1.0));
        assert_eq!(a.placements.len(), 6);
        // A key already deleted is an orphan the second time.
        let k = key(&p, 2);
        assert_eq!(
            apply(&p, &[Edit::Delete { key: k }, Edit::Delete { key: k }])
                .1
                .len(),
            1
        );
    }

    #[test]
    fn the_layer_round_trips_with_its_overrides_and_damage_is_refused() {
        let p = plant();
        let layer = Layer {
            base: Some(0xfeed_beef),
            overrides: Overrides {
                level_bias: 2.0,
                twig_cap: Some(8.0),
                part_px: None,
                exponents: Some([0.75, 1.0]),
                twig_px: Some(0.75),
                max_boost: Some(6.0),
            },
            materials: vec![MaterialOverride {
                material: 1,
                role: Some(Role::Solid),
                ..Default::default()
            }],
            edits: vec![
                Edit::Move {
                    key: key(&p, 1),
                    to: at(1.5, 2.5),
                },
                Edit::Delete { key: key(&p, 2) },
                Edit::Add {
                    prototype: 1,
                    transform: at(3.0, 4.0),
                },
            ],
        };
        let bytes = encode(&layer).unwrap();
        assert_eq!(decode(&bytes).unwrap(), layer);
        assert_eq!(bytes, encode(&layer).unwrap(), "same bytes twice");
        assert_eq!(
            decode(&encode(&Layer::default()).unwrap()).unwrap(),
            Layer::default()
        );
        for bad in [
            &bytes[..bytes.len() - 3],
            &b"{}"[..],
            &b"[1]"[..],
            &b"not json"[..],
            &b"{\"version\": 2}"[..],
            &b"{\"version\": 1, \"edits\": [{\"op\": \"jump\"}]}"[..],
            &b"{\"version\": 1, \"overrides\": {\"level_bias\": 99}}"[..],
            &[][..],
        ] {
            assert!(decode(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
        assert!(decode(&vec![b' '; MAX_EDIT_BYTES + 1]).is_err());
    }
}

#[cfg(test)]
mod overrides_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn overrides_sit_over_the_cooks_choice_and_none_changes_nothing() {
        let cooked = PlantTuning {
            exponents: [0.9, 1.1],
            twig_cap: 8.0,
            part_px: 1.5,
            twig_px: 0.0,
            max_boost: 0.0,
        };
        assert_eq!(Overrides::NONE.apply(cooked), cooked);
        assert_eq!(Overrides::NONE.count(), 0);
        let o = Overrides {
            level_bias: 2.0,
            twig_cap: Some(16.0),
            part_px: None,
            exponents: Some([1.0, 1.0]),
            twig_px: Some(0.75),
            max_boost: Some(8.0),
        };
        let t = o.apply(cooked);
        assert_eq!(
            (t.twig_cap, t.part_px, t.exponents, t.twig_px),
            (16.0, 1.5, [1.0, 1.0], 0.75)
        );
        assert_eq!(o.count(), 5);
        assert!(
            o.validate().is_ok()
                && Overrides {
                    level_bias: 8.0,
                    ..o
                }
                .validate()
                .is_err()
        );
        assert!(Overrides {
            twig_cap: Some(5.0),
            ..Overrides::NONE
        }
        .validate()
        .is_err());
        assert!(Overrides {
            twig_px: Some(0.6),
            ..Overrides::NONE
        }
        .validate()
        .is_err());
        assert!(Overrides {
            exponents: Some([0.123456, 1.0]),
            ..Overrides::NONE
        }
        .validate()
        .is_err());
    }

    #[test]
    fn overrides_round_trip_through_json_and_bad_ones_are_refused() {
        let o = Overrides {
            level_bias: 0.5,
            twig_cap: Some(8.0),
            part_px: Some(1.75),
            exponents: Some([0.75, 1.25]),
            twig_px: Some(0.5),
            max_boost: Some(4.0),
        };
        assert_eq!(Overrides::from_json(&o.to_json()).unwrap(), o);
        assert_eq!(
            Overrides::from_json(&Overrides::NONE.to_json()).unwrap(),
            Overrides::NONE
        );
        for bad in [
            json!({"level_bias": 9.0}),
            json!({"twig_cap": 3.0}),
            json!({"twig_px": 0.6}),
            json!({"max_boost": 5.0}),
            json!({"colour": 1}),
            json!([1]),
            json!({"exponents": [1.0]}),
        ] {
            assert!(Overrides::from_json(&bad).is_err(), "{bad}");
        }
        let m = MaterialOverride {
            material: 2,
            role: Some(Role::Foliage),
            section: Some(1),
        };
        assert_eq!(MaterialOverride::from_json(&m.to_json()).unwrap(), m);
        assert!(MaterialOverride::from_json(&json!({"material": 0, "colour": 2.0})).is_err());
        assert!(MaterialOverride::from_json(&json!({"role": "solid"})).is_err());
    }
}

#[cfg(test)]
mod cook_tests {
    use super::*;
    use helio_clade_format::source::{Piece, Prototype, SourceMaterial};

    fn at(x: f32) -> Affine {
        [
            [1.0, 0.0, 0.0, x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    }

    fn plant() -> PlantSource {
        let mat = |name: &str, role| SourceMaterial {
            name: name.into(),
            role,
            albedo: String::new(),
            base_color: [1.0; 3],
            alpha_cutoff: None,
            two_sided: false,
            opacity: None,
        };
        PlantSource {
            prototypes: vec![Prototype {
                pieces: vec![Piece {
                    mesh: 0,
                    transform: at(0.0),
                }],
            }],
            materials: vec![
                mat("bark", MaterialRole::Solid),
                mat("leaf", MaterialRole::Foliage),
            ],
            placements: (0..3)
                .map(|i| Placement {
                    prototype: 0,
                    transform: at(i as f32),
                })
                .collect(),
            ..PlantSource::default()
        }
    }

    #[test]
    fn the_cook_hash_is_zero_for_a_layer_that_changes_nothing() {
        assert_eq!(Layer::default().cook_hash(), 0);
        // The bias and the base are not the cook's.
        let l = Layer {
            base: Some(7),
            overrides: Overrides {
                level_bias: 2.0,
                ..Overrides::NONE
            },
            ..Layer::default()
        };
        assert_eq!(l.cook_hash(), 0);
        // A section alone is in the key: the composed plant stores it, so a changed one is composed again.
        let s = Layer {
            materials: vec![MaterialOverride {
                material: 1,
                section: Some(2),
                ..Default::default()
            }],
            ..Layer::default()
        };
        assert_ne!(s.cook_hash(), 0);
        assert_eq!(s.section_overrides(), vec![(1, 2)]);
        assert_eq!(
            Layer::default().apply_to_source(&plant()).source,
            plant(),
            "an empty layer returns the source unchanged"
        );
    }

    #[test]
    fn the_cook_hash_changes_with_every_cook_input_and_only_with_those() {
        let base = Layer::default();
        let p = plant();
        let key = Key::of(prototype_hashes(&p)[0], &p.placements[1].transform);
        let variants = [
            Layer {
                overrides: Overrides {
                    twig_cap: Some(8.0),
                    ..Overrides::NONE
                },
                ..base.clone()
            },
            Layer {
                overrides: Overrides {
                    twig_cap: Some(16.0),
                    ..Overrides::NONE
                },
                ..base.clone()
            },
            Layer {
                overrides: Overrides {
                    part_px: Some(PART_PX[0]),
                    ..Overrides::NONE
                },
                ..base.clone()
            },
            Layer {
                overrides: Overrides {
                    exponents: Some([0.75, 1.0]),
                    ..Overrides::NONE
                },
                ..base.clone()
            },
            Layer {
                overrides: Overrides {
                    twig_px: Some(0.75),
                    ..Overrides::NONE
                },
                ..base.clone()
            },
            Layer {
                overrides: Overrides {
                    twig_px: Some(0.5),
                    ..Overrides::NONE
                },
                ..base.clone()
            },
            Layer {
                materials: vec![MaterialOverride {
                    material: 1,
                    role: Some(Role::Solid),
                    ..Default::default()
                }],
                ..base.clone()
            },
            Layer {
                materials: vec![MaterialOverride {
                    material: 1,
                    role: Some(Role::Foliage),
                    ..Default::default()
                }],
                ..base.clone()
            },
            Layer {
                materials: vec![MaterialOverride {
                    material: 1,
                    section: Some(0),
                    ..Default::default()
                }],
                ..base.clone()
            },
            Layer {
                materials: vec![MaterialOverride {
                    material: 1,
                    section: Some(1),
                    ..Default::default()
                }],
                ..base.clone()
            },
            Layer {
                edits: vec![Edit::Delete { key }],
                ..base.clone()
            },
            Layer {
                edits: vec![Edit::Move { key, to: at(9.0) }],
                ..base.clone()
            },
            Layer {
                edits: vec![Edit::Add {
                    prototype: 0,
                    transform: at(5.0),
                }],
                ..base.clone()
            },
        ];
        let hashes: Vec<u64> = variants.iter().map(Layer::cook_hash).collect();
        assert!(hashes.iter().all(|h| *h != 0));
        let mut sorted = hashes.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), hashes.len(), "every change gives its own key");
        // The same layer, encoded and decoded, keeps its key.
        for v in &variants {
            assert_eq!(
                decode(&encode(v).unwrap()).unwrap().cook_hash(),
                v.cook_hash()
            );
        }
    }

    /// A file written with the retired overrides loads, drops them, and writes without them. An override that
    /// only had those changes nothing; one that never had them keeps the key it was cooked under.
    #[test]
    fn retired_material_keys_still_load_and_change_nothing() {
        let old =
            br#"{"version":1,"materials":[{"material":1,"alpha_cutoff":0.3,"two_sided":true}]}"#;
        let layer = decode(old).unwrap();
        assert_eq!(
            layer.materials,
            vec![MaterialOverride {
                material: 1,
                ..Default::default()
            }]
        );
        assert_eq!(layer.cook_hash(), 0, "nothing left to cook differently");
        assert_eq!(layer.apply_to_source(&plant()).source, plant());
        assert!(!String::from_utf8(encode(&layer).unwrap())
            .unwrap()
            .contains("two_sided"));

        let with_role =
            br#"{"version":1,"materials":[{"material":1,"role":"solid","alpha_cutoff":0.3}]}"#;
        let layer = decode(with_role).unwrap();
        assert_eq!(
            layer.apply_to_source(&plant()).source.materials[1].alpha_cutoff,
            None
        );
        // `m`, the material, the role, then the bytes the two retired overrides hashed when unset.
        let mut key = vec![b'm'];
        key.extend_from_slice(&1u32.to_le_bytes());
        key.push(1);
        key.push(b'a');
        key.extend_from_slice(&(-1.0f32).to_le_bytes());
        key.push(0);
        assert_eq!(layer.cook_hash(), fnv1a64(&key));
    }

    #[test]
    fn the_cooks_source_has_the_editors_edits_and_the_material_overrides() {
        let p = plant();
        let key = Key::of(prototype_hashes(&p)[0], &p.placements[1].transform);
        let edits = vec![
            Edit::Delete { key },
            Edit::Add {
                prototype: 0,
                transform: at(8.0),
            },
            Edit::Delete { key: Key(1) },
        ];
        let layer = Layer {
            edits: edits.clone(),
            materials: vec![
                MaterialOverride {
                    material: 0,
                    role: Some(Role::Foliage),
                    ..Default::default()
                },
                MaterialOverride {
                    material: 9,
                    role: Some(Role::Solid),
                    ..Default::default()
                },
            ],
            ..Layer::default()
        };
        let a = layer.apply_to_source(&p);
        let (editor_plant, editor_orphans) = apply(&p, &edits);
        assert_eq!(
            a.source.placements, editor_plant.placements,
            "the cook builds what the editor shows"
        );
        assert_eq!(a.orphans, editor_orphans);
        assert_eq!(a.orphans.len(), 1);
        assert_eq!(a.unknown_materials, vec![9]);
        assert_eq!(a.source.materials[0].role, MaterialRole::Foliage);
        assert_eq!(
            a.source.materials[1], p.materials[1],
            "an untouched material stays"
        );
    }
}
