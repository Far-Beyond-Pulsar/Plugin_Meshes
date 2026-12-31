//! What a plugin draws without an entity a plant (stored foliage), plant by plant, for the ray-traced
//! scene: the frame's rays (global illumination, reflections) meet each one as a [`PlantCard`]'s three
//! masked triangles.
//!
//! The owner puts a [`RayPlants`] on its own entity (as it puts [`crate::ImpostorWants`]). Its plants come
//! in groups (a stored cell); the ray scene asks for the groups near the eye when ray tracing is on, reads
//! the plants of the ones it lacks and bakes each group into one acceleration structure, so a group is one
//! instance and a still eye costs nothing. With ray tracing off nothing asks.
//!
//! A plant's look comes from the impostor atlas of its kind ([`RayPlantSource::kinds`]), so what a ray
//! meets is what the camera sees far away. A kind whose atlas is not resident is not traced.
//!
//! # The card in the proxy pool
//!
//! A card's pictures are words of [`crate::RAY_PROXY_INDICES`] from [`crate::RayInstance::material`] on, so
//! every reader of the traced meshes can test and shade them with what it already binds
//! (`ray_surface.wgsl`, `plant_card_*`):
//!
//! * [`CARD_HEADER_WORDS`]: width, height and levels of a picture, and the share of its
//!   triangles that is there, on average (`f32`): what a ray takes of it without a look at a texel;
//!   then its atlas's light through (`helio_impostor_format::LightThrough`).
//! * For each level, for each of the [`CARD_VIEWS`] views, its texels, [`CARD_TEXEL_WORDS`] each, rows going
//!   up, as the impostor atlas holds them: `sqrt(albedo)` rgb and coverage a; the normal in the card's own
//!   frame (right, up, towards the viewer) as two octahedral bytes, the roughness and the transmission over
//!   [`CARD_TRANSMISSION_SCALE`]; occlusion, normal spread and metallic.
//!
//! Its corners are consecutive vertices of [`crate::RAY_PROXY_VERTICES`] from the row's base vertex (three a
//! triangle, no indices); triangle `t` is view `t % CARD_VIEWS`, its UV 0..1 across that view's picture and
//! past it where the triangle reaches past the picture (nothing is there).

use std::sync::Arc;

use crate::ImpostorWant;

/// Views a card has: two from the side, at right angles, and one from above.
pub const CARD_VIEWS: usize = 3;
/// Words before a card's texels: width, height, levels, mean coverage of its triangles, light through.
pub const CARD_HEADER_WORDS: usize = 5;
/// Words a card's texel takes.
pub const CARD_TEXEL_WORDS: usize = 3;
/// What a card texel's transmission is over (`helio_impostor_format::TRANSMISSION_SCALE`).
pub const CARD_TRANSMISSION_SCALE: f32 = 8.0;

/// Plants an owner bakes into one acceleration structure together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayPlantGroup {
    /// The owner's name for it, unchanged while its source is. A name always stands for the same plants.
    pub id: u32,
    /// What its plants' positions count from, world metres.
    pub origin: [f64; 3],
    /// Its plants lie within the box of these half extents about `center`, world metres.
    pub center: [f64; 3],
    pub half_extents: [f32; 3],
    /// How many plants it has.
    pub count: u32,
}

impl RayPlantGroup {
    /// How far `eye` is from the group's box, squared (0 inside).
    pub fn distance_squared(&self, eye: [f64; 3]) -> f64 {
        crate::box_distance_squared(self.center, self.half_extents, eye)
    }
}

/// One plant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayPlant {
    /// Its base from its group's origin, metres.
    pub position: [f32; 3],
    /// What its mesh's x, y and z axes are in the world, scale included.
    pub axes: [[f32; 3]; 3],
    /// Its kind: an index of [`RayPlantSource::kinds`].
    pub kind: u32,
}

/// Where plants come from. Its kinds, and what each group holds, are fixed for its life: other plants are
/// another source. Which groups it has may change, and [`Self::revision`] says so.
pub trait RayPlantSource: Send + Sync {
    /// The atlas of each kind of plant.
    fn kinds(&self) -> &[ImpostorWant];
    /// Moves when groups have come or gone: what is baked of the others stands.
    fn revision(&self) -> u64 {
        0
    }
    /// Appends the groups with any plant within `radius` metres of `eye`.
    fn groups_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<RayPlantGroup>);
    /// Appends the plants of group `id`.
    fn plants_of(&self, id: u32, out: &mut Vec<RayPlant>);
}

/// A [`RayPlantSource`] on an owner's entity.
#[derive(Clone)]
pub struct RayPlants(pub Arc<dyn RayPlantSource>);

impl std::fmt::Debug for RayPlants {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RayPlants({} kinds)", self.0.kinds().len())
    }
}
