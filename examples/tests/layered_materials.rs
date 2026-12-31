//! Materials of more than a plain surface, drawn and held against the
//! formulas they stand for, worked out here on their own: brushed metal
//! (anisotropic GGX), a clear coat and a cloth's sheen over a base, and a
//! subsurface surface's light over all the ways it comes from.
//!
//! The formulas: GGX with Smith's height-correlated masking (Heitz 2014),
//! Schlick's Fresnel, the multiple-scattering factor of Fdez-Aguera (2019),
//! Charlie sheen (Estevez and Kulla 2017) with Neubelt's visibility; a layer
//! takes from its base the share it reflects itself.

mod drawn;

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use drawn::{Drawn, SIZE};
use glam::{Vec2, Vec3};
use helio::Camera;
use helio_mats::MaterialRow;
use helio_mesh_host::StaticObjectComponent;
use meshes_examples::v3_demo_common::*;
use pulsar_scenedb::Entity;

/// Lux of the one light.
const LUX: f32 = 2.0;
/// A clear coat's reflectance head-on (an index of refraction of 1.5).
const COAT_F0: f32 = 0.04;
const EYE: Vec3 = Vec3::new(0.0, 0.0, 3.0);

/// The front (z = 1) of a cube 2 m a side fills the view.
fn facing() -> Camera {
    let height = 2.0 * (0.9f32 / (EYE.z - 1.0)).atan();
    Camera::perspective_look_at(EYE, Vec3::ZERO, Vec3::Y, height, 1.0, 0.1, 100.0)
}

/// Toward the eye from where the middle of a pixel meets the wall.
fn toward_eye(pixel: usize) -> Vec3 {
    let (x, y) = (pixel as u32 % SIZE, pixel as u32 / SIZE);
    let across = |k: u32| ((k as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0) * 0.9;
    (EYE - Vec3::new(across(x), -across(y), 1.0)).normalize()
}

struct Wall {
    drawn: Drawn,
    light: Entity,
}

impl Wall {
    /// The wall wearing `row`, its surface changed by the graph body `graph`
    /// (its hash, its text), lit from `toward`.
    fn new(row: MaterialRow, graph: Option<(u64, &str)>, toward: Vec3) -> Option<Self> {
        let mut drawn = Drawn::new(facing())?;
        let world = &mut drawn.scene.world;
        let material = spawn_material(world, row.into());
        let mesh = spawn_mesh(world, box_mesh([0.0; 3], [1.0; 3]));
        let place = glam::Mat4::IDENTITY;
        let object = spawn_object(world, mesh, material, place, 1.8).expect("the wall");
        if let Some((hash, body)) = graph {
            helio_mats::register_graph_source(hash, body.to_string());
            let mut row = *world.get::<StaticObjectComponent>(object).unwrap();
            row.material_class = helio_mats::MATERIAL_CLASS_CUSTOM;
            row.graph_hash_lo = hash as u32;
            row.graph_hash_hi = (hash >> 32) as u32;
            world.insert(object, row);
        }
        let light = spawn_light(world, sun(toward));
        Some(Self { drawn, light })
    }

    /// The radiance of each pixel, lit from `toward`, over the light's lux.
    fn seen(&mut self, toward: Vec3) -> Vec<Vec3> {
        update_light(&mut self.drawn.scene.world, self.light, sun(toward));
        self.drawn.settle(4);
        self.drawn.light().iter().map(|l| *l / LUX).collect()
    }
}

fn sun(toward: Vec3) -> helio_light_api::GpuLight {
    directional_light((-toward).to_array(), [1.0; 3], LUX)
}

fn schlick(f0: f32, cos: f32) -> f32 {
    f0 + ((50.0 * f0).min(1.0) - f0) * (1.0 - cos).clamp(0.0, 1.0).powi(5)
}

/// GGX times the cosine, without Fresnel; `o` and `i` toward the eye and the
/// light, in the frame of the brush (`x` along the narrow width `a.x`).
fn ggx(o: Vec3, i: Vec3, a: Vec2) -> f32 {
    let h = (o + i).normalize();
    let spread = (h.x / a.x).powi(2) + (h.y / a.y).powi(2) + h.z * h.z;
    let d = 1.0 / (PI * a.x * a.y * spread * spread);
    let lambda = |w: Vec3| {
        let slope = ((w.x * a.x).powi(2) + (w.y * a.y).powi(2)) / (w.z * w.z);
        ((1.0 + slope).sqrt() - 1.0) / 2.0
    };
    let g = 1.0 / (1.0 + lambda(o) + lambda(i));
    d * g / (4.0 * o.z * i.z) * i.z
}

/// The integral of `lobe` over the ways light comes to the surface.
fn over_the_hemisphere(lobe: impl Fn(Vec3) -> f32) -> f32 {
    const UP: usize = 64;
    const ROUND: usize = 96;
    let mut sum = 0.0;
    for k in 0..UP * ROUND {
        // Even in the cosine and in the angle round.
        let cos = ((k / ROUND) as f32 + 0.5) / UP as f32;
        let round = ((k % ROUND) as f32 + 0.5) / ROUND as f32 * TAU;
        let sin = (1.0 - cos * cos).sqrt();
        sum += lobe(Vec3::new(sin * round.cos(), sin * round.sin(), cos));
    }
    sum * TAU / (UP * ROUND) as f32
}

/// A dielectric layer's or a coat's reflected light from `i`.
fn coat(o: Vec3, i: Vec3, a: Vec2) -> f32 {
    ggx(o, i, a) * schlick(COAT_F0, o.dot((o + i).normalize()))
}

/// The largest difference of `seen` from `want` over a grid of pixels, over
/// the brightest wanted.
fn check(what: &str, seen: &[Vec3], within: f32, want: impl Fn(usize, Vec3) -> Vec3) {
    let grid = (2..SIZE - 2).step_by(5);
    let pixels = grid
        .clone()
        .flat_map(|y| grid.clone().map(move |x| (y * SIZE + x) as usize));
    let mut most = 0.0f32;
    let mut worst = (0.0f32, Vec3::ZERO, Vec3::ZERO);
    for k in pixels {
        let want = want(k, toward_eye(k));
        most = most.max(want.max_element());
        let off = (seen[k] - want).abs().max_element();
        if off > worst.0 {
            worst = (off, seen[k], want);
        }
    }
    let (off, got, want) = worst;
    eprintln!(
        "{what}: off by {:.4} of the brightest at most ({got}, not {want})",
        off / most
    );
    assert!(off <= within * most, "{what}: {got}, not {want}");
}

#[test]
fn a_brushed_metals_highlight_is_as_long_and_as_narrow_as_its_widths() {
    let colour = Vec3::new(1.0, 0.8, 0.6);
    let toward = Vec3::new(0.25, -0.15, 1.0).normalize();
    for turn in [0.0f32, 0.7] {
        let mut row = MaterialRow::new([1.0, 0.8, 0.6, 1.0], 0.4, 1.0, [0.0; 3], 0.0);
        row.material_class = helio_mats::MATERIAL_CLASS_ANISOTROPIC;
        // The anisotropy and its turn: the narrow width is a quarter.
        row.class_params = [0.75, turn, 0.0, 0.0];
        let Some(mut wall) = Wall::new(row, None, toward) else {
            return;
        };
        let a = Vec2::new(0.1, 0.4);
        // The brush runs along +y of the wall, turned about its normal.
        let along = Vec3::Y * turn.cos() - Vec3::X * turn.sin();
        let across = Vec3::Z.cross(along);
        let local = |v: Vec3| Vec3::new(v.dot(along), v.dot(across), v.z);
        let seen = wall.seen(toward);
        check(&format!("brushed, turned {turn}"), &seen, 0.05, |_, o| {
            let (o, i) = (local(o), local(toward));
            let kept = over_the_hemisphere(|i| ggx(o, i, a));
            let cos = o.dot((o + i).normalize());
            let of = |f0: f32| ggx(o, i, a) * schlick(f0, cos) * (1.0 + f0 * (1.0 / kept - 1.0));
            Vec3::new(of(colour.x), of(colour.y), of(colour.z))
        });
    }
}

/// A red wall under `layer` against the same wall without it, less what the
/// layer reflects, and the layer's `lobe` on top.
fn layered(what: &str, graph: (u64, &str), within: f32, lobe: impl Fn(Vec3, Vec3) -> Vec3) {
    let red = MaterialRow::new([0.6, 0.1, 0.05, 1.0], 0.8, 0.0, [0.0; 3], 0.0);
    for toward in [Vec3::new(0.2, 0.1, 1.0), Vec3::new(-1.5, 0.4, 1.0)] {
        let toward = toward.normalize();
        let Some(mut bare) = Wall::new(red, None, toward) else {
            return;
        };
        let mut wall = Wall::new(red, Some(graph), toward).expect("the adapter is there");
        let bare = bare.seen(toward);
        let seen = wall.seen(toward);
        check(
            &format!("{what}, lit from {toward}"),
            &seen,
            within,
            |k, o| {
                let taken = over_the_hemisphere(|i| lobe(o, i).max_element());
                bare[k] * (1.0 - taken) + lobe(o, toward)
            },
        );
    }
}

#[test]
fn a_clear_coat_reflects_over_its_base_and_takes_that_from_it() {
    let body = "surface_flags = surface_flags | SURFACE_FLAG_CLEARCOAT;
    subsurface_color = vec3<f32>(1.0, 0.0, 0.0);
    subsurface_radius = 0.4;
";
    let a = Vec2::splat(0.4 * 0.4);
    layered(
        "a clear coat",
        (0x1a7e_0000_0000_0001, body),
        0.04,
        |o, i| Vec3::splat(coat(o, i, a)),
    );
}

#[test]
fn a_sheen_glows_at_the_edge_and_takes_that_from_its_base() {
    let body = "surface_flags = surface_flags | SURFACE_FLAG_SHEEN;
    subsurface_color = vec3<f32>(0.2, 0.4, 0.8);
    subsurface_radius = 0.6;
";
    let colour = Vec3::new(0.2, 0.4, 0.8);
    let sheen = |o: Vec3, i: Vec3| {
        let inv = 1.0 / (0.6f32 * 0.6);
        let h = (o + i).normalize();
        let d = (2.0 + inv) * (1.0 - h.z * h.z).max(0.0).powf(0.5 * inv) / TAU;
        d / (4.0 * (o.z + i.z - o.z * i.z)) * i.z
    };
    layered("a sheen", (0x1a7e_0000_0000_0002, body), 0.04, |o, i| {
        colour * sheen(o, i)
    });
}

#[test]
fn a_subsurface_surface_spreads_the_light_and_adds_none() {
    let colour = Vec3::new(0.2, 0.7, 0.4);
    let mut row = MaterialRow::new([0.8, 0.3, 0.2, 1.0], 0.9, 0.0, [0.0; 3], 0.0);
    let Some(mut plain) = Wall::new(row, None, Vec3::Z) else {
        return;
    };
    row.material_class = helio_mats::MATERIAL_CLASS_SUBSURFACE;
    row.class_params = [colour.x, colour.y, colour.z, 1.0];
    let mut wall = Wall::new(row, None, Vec3::Z).expect("the adapter is there");
    // Seen head-on, so what counts of the light's way is its angle alone.
    let middle = (SIZE / 2 * SIZE + SIZE / 2) as usize;
    const STEPS: usize = 12;
    let mut total = Vec3::ZERO;
    let mut slowest = Vec::new();
    for k in 0..STEPS {
        let angle = (k as f32 + 0.5) / STEPS as f32 * FRAC_PI_2;
        let toward = Vec3::new(angle.sin(), 0.0, angle.cos());
        let seen = wall.seen(toward)[middle];
        total += seen * TAU * angle.sin() * (FRAC_PI_2 / STEPS as f32);
        slowest.push((seen, plain.seen(toward)[middle]));
    }
    // Under light from everywhere it reflects its specular share (0.028
    // head-on) and of the rest its colour, half the albedo's and half the one
    // under the surface.
    let a = Vec2::splat(0.9 * 0.9);
    let gloss = over_the_hemisphere(|i| {
        ggx(Vec3::Z, i, a) * schlick(0.028, i.dot((Vec3::Z + i).normalize()).min(1.0))
    });
    let kept = over_the_hemisphere(|i| ggx(Vec3::Z, i, a));
    let gloss = gloss * (1.0 + 0.028 * (1.0 / kept - 1.0));
    let body = (Vec3::new(0.8, 0.3, 0.2) + colour) / 2.0;
    let want = body * (1.0 - gloss) + gloss;
    eprintln!("subsurface: {total} of the light from everywhere, not {want}");
    assert!(
        (total - want).abs().max_element() < 0.02,
        "{total}, not {want}"
    );
    // It falls off more slowly toward the edge of the light than a plain one.
    let [first, last] = [slowest[0], slowest[STEPS - 1]];
    let fall = |of: fn((Vec3, Vec3)) -> Vec3| of(last).x / of(first).x;
    let (soft, hard) = (fall(|p| p.0), fall(|p| p.1));
    assert!(
        soft > 2.0 * hard,
        "{soft} of the light is left, {hard} of a plain one"
    );
}
