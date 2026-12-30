//! `SplineMeshComponent`: what a mesh bent along its object's spline is made from. The editor
//! bakes it into a mesh asset and shows that with the object's `StaticMeshComponent`
//! (`crate::spline_mesh`), so a game has nothing to run for it.

use super::MeshAssetPath;
use engine_class_derive::{engine_class, world_component};
use glam::Vec3;
use pulsar_reflection::Reflectable;
use serde::{Deserialize, Deserializer, Serialize};

pub const SPLINE_MESH_COMPONENT: &str = "SplineMeshComponent";

/// The axis of the source mesh that runs along the spline.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq, Reflectable)]
pub enum SplineMeshAxis {
    X,
    NegX,
    Z,
    #[default]
    NegZ,
}

impl SplineMeshAxis {
    pub fn vector(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::Z => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }
}

/// Accepts the variant name and the variant index (the reflection JSON form).
impl<'de> Deserialize<'de> for SplineMeshAxis {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Name(String),
            Index(u64),
        }
        match Repr::deserialize(deserializer)? {
            Repr::Name(name) if name == "X" => Ok(Self::X),
            Repr::Name(name) if name == "NegX" => Ok(Self::NegX),
            Repr::Name(name) if name == "Z" => Ok(Self::Z),
            Repr::Name(name) if name == "NegZ" => Ok(Self::NegZ),
            Repr::Index(0) => Ok(Self::X),
            Repr::Index(1) => Ok(Self::NegX),
            Repr::Index(2) => Ok(Self::Z),
            Repr::Index(3) => Ok(Self::NegZ),
            _ => Err(serde::de::Error::custom("unknown spline mesh axis")),
        }
    }
}

/// Bends a mesh along the spline on the same object.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
pub struct SplineMeshComponent {
    /// The mesh repeated along the spline.
    #[property]
    #[serde(default)]
    pub source: MeshAssetPath,

    /// The source's axis that runs along the spline.
    #[property]
    #[serde(default)]
    pub forward_axis: SplineMeshAxis,

    /// Uniform scale of the source before it is bent.
    #[property(min = 0.001, max = 1000.0, step = 0.1)]
    #[serde(default = "one")]
    pub scale: f32,

    /// Degrees of roll about the spline at its start.
    #[property(min = -360.0, max = 360.0, step = 5.0)]
    #[serde(default)]
    pub roll_start: f32,

    /// Degrees of roll about the spline at its end.
    #[property(min = -360.0, max = 360.0, step = 5.0)]
    #[serde(default)]
    pub roll_end: f32,
}

fn one() -> f32 {
    1.0
}

impl Default for SplineMeshComponent {
    fn default() -> Self {
        Self {
            source: MeshAssetPath::default(),
            forward_axis: SplineMeshAxis::default(),
            scale: 1.0,
            roll_start: 0.0,
            roll_end: 0.0,
        }
    }
}

#[world_component]
impl SplineMeshComponent {}
