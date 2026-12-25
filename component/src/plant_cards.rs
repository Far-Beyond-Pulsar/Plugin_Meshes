//! A kind of plant as rays meet it far away (`helio_mesh_api::RayPlants`): its card, three masked triangles
//! over pictures of it taken from its impostor atlas.
//!
//! The views are the atlas's own nearest +X, +Z and +Y: two from the side at right angles and one from above,
//! so a ray from any direction, straight up from the ground included, crosses at least one of them well open.
//! (NVIDIA's forest demo traces a far plant as three masked triangles too: "Real-time Path Tracing of Massive
//! Dynamic Foliage", HPG 2026.) Each lies in its view's plane at the mean depth of what the view shows, and is
//! the smallest triangle found around the picture's covered texels, since a ray that meets a card where nothing
//! is still pays for the test.
//!
//! The pictures' layout is `helio_mesh_api`'s (`ray_plants.rs`). A plant that glows does not on its card: the
//! atlas's emission layer is not taken.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use glam::{Vec2, Vec3};
use helio_impostor_format::{
    MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE, TRANSMISSION_SCALE, ViewMapping, frame_basis,
    frame_dir, oct_decode, oct_encode, pick_frames,
};
use helio_mesh_api::{CARD_TRANSMISSION_SCALE, CARD_VIEWS};
use helio_pass_impostor::AtlasTexels;

use crate::impostor_blocks::decode_texels;

/// The most texels a side of a card's finest picture. A plant 13 m tall is then 10 cm a texel, about what a
/// reflection's ray spans 100 m away; coarser levels serve everything farther and every bounce.
const SIDE_MOST: u32 = 128;
/// Coverage under which a texel is taken as empty when the triangle is fitted: about the error a block
/// compressed map leaves in one.
const EMPTY_COVERAGE: f32 = 0.02;
/// Directions the sides of a picture's triangle are looked for among (every ten degrees).
const FIT_DIRECTIONS: usize = 36;

const _: () = assert!(CARD_TRANSMISSION_SCALE == TRANSMISSION_SCALE);

/// The views' directions, in the mesh's space.
const DIRECTIONS: [Vec3; CARD_VIEWS] = [Vec3::X, Vec3::Z, Vec3::Y];

/// A kind of plant's card.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantCard {
    /// Its pictures (`helio_mesh_api`, `ray_plants.rs`).
    pub words: Vec<u32>,
    /// A triangle a view: its corners in the mesh's space, counter-clockwise from the view's side, and their
    /// UVs in the view's picture.
    pub triangles: [[(Vec3, Vec2); 3]; CARD_VIEWS],
    /// How far the plant reaches from its vertical axis, metres at scale 1.
    pub reach: f32,
}

/// One texel, unpacked, colours and vectors weighted by what the texel covers where they are summed.
#[derive(Clone, Copy, Default)]
struct Texel {
    coverage: f32,
    /// `albedo`, occlusion.
    colour: [f32; 4],
    normal: Vec3,
    /// Normal spread, roughness, metallic, transmission.
    surface: [f32; 4],
    depth: f32,
}

impl Texel {
    /// The texel over `four` of the next finer level.
    fn over(four: [Texel; 4]) -> Texel {
        let sum: f32 = four.iter().map(|t| t.coverage).sum();
        // Where nothing is, the look is the four's plain mean: never read by a hit, but in the picture.
        let weight = |t: &Texel| if sum > 0.0 { t.coverage / sum } else { 0.25 };
        let mean = |of: &dyn Fn(&Texel) -> f32| four.iter().map(|t| of(t) * weight(t)).sum::<f32>();
        let normal = four
            .iter()
            .map(|t| t.normal * t.surface[0].max(1.0 / 255.0) * weight(t))
            .sum::<Vec3>();
        let mut surface: [f32; 4] = std::array::from_fn(|k| mean(&|t| t.surface[k]));
        // The mean normal's length is the spread of the normals under it.
        surface[0] = normal.length();
        Texel {
            coverage: sum * 0.25,
            colour: std::array::from_fn(|k| mean(&|t| t.colour[k])),
            normal: normal.normalize_or(Vec3::Z),
            surface,
            depth: mean(&|t| t.depth),
        }
    }

    fn words(&self) -> [u32; 3] {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let [r, g, b, occlusion] = self.colour;
        // The octahedron about the viewer's axis (z here, the map's y).
        let oct = oct_encode(
            ViewMapping::Sphere,
            Vec3::new(self.normal.x, self.normal.z, self.normal.y),
        );
        // What covers anything still stops some rays.
        let coverage = if self.coverage > 0.0 {
            byte(self.coverage).max(1)
        } else {
            0
        };
        let [spread, roughness, metallic, transmission] = self.surface;
        [
            u32::from_le_bytes([
                byte(r.max(0.0).sqrt()),
                byte(g.max(0.0).sqrt()),
                byte(b.max(0.0).sqrt()),
                coverage,
            ]),
            u32::from_le_bytes([
                byte(oct.x),
                byte(oct.y),
                byte(roughness),
                byte(transmission),
            ]),
            u32::from_le_bytes([byte(occlusion), byte(spread), byte(metallic), 0]),
        ]
    }
}

/// One view of the atlas at level `level`: its texels, rows going up, their normals in the view's frame
/// (right, up, towards the viewer).
fn picture(texels: &AtlasTexels, cell: [u32; 2], level: u32) -> Option<Vec<Texel>> {
    let desc = &texels.desc;
    let map = |map: usize| {
        let stored = &texels.maps[map];
        // A map stored from a coarser level on is read there.
        let at = level.max(stored.first_level);
        let (width, height) = (desc.frame[0] >> at, desc.frame[1] >> at);
        let rect = [cell[0] * width, cell[1] * height, width, height];
        let read = decode_texels(
            stored,
            (at - stored.first_level) as usize,
            desc.level_size(at),
            desc.map_layers(map),
            rect,
        )?;
        Some((read, at - level, width as usize))
    };
    let maps = [
        map(MAP_COLOUR)?,
        map(MAP_DEPTH)?,
        map(MAP_NORMAL)?,
        map(MAP_SURFACE)?,
    ];
    let direction = frame_dir(desc.mapping, cell, desc.grid);
    let (right, up) = frame_basis(direction);
    let (width, height) = (
        (desc.frame[0] >> level) as usize,
        (desc.frame[1] >> level) as usize,
    );
    let unorm = |v: u8| f32::from(v) / 255.0;
    Some(
        (0..width * height)
            .map(|i| {
                let [colour, depth, normal, surface] = [0, 1, 2, 3].map(|m| {
                    let (read, shift, across) = &maps[m];
                    read[((i / width) >> shift) * across + ((i % width) >> shift)]
                });
                let n = oct_decode(
                    ViewMapping::Sphere,
                    Vec2::new(unorm(normal[0]), unorm(normal[1])),
                );
                Texel {
                    coverage: unorm(depth[1]),
                    colour: [
                        unorm(colour[0]).powi(2),
                        unorm(colour[1]).powi(2),
                        unorm(colour[2]).powi(2),
                        unorm(colour[3]),
                    ],
                    normal: Vec3::new(n.dot(right), n.dot(up), n.dot(direction)),
                    surface: [
                        unorm(surface[0]),
                        unorm(surface[1]),
                        unorm(surface[2]),
                        unorm(surface[3]),
                    ],
                    depth: unorm(depth[0]) * 2.0 - 1.0,
                }
            })
            .collect(),
    )
}

/// The smallest triangle found around `points`, counter-clockwise; a point's own where there is nothing to
/// go round.
fn enclosing(points: &[Vec2]) -> [Vec2; 3] {
    let Some(&first) = points.first() else {
        return [Vec2::ZERO; 3];
    };
    // How far the points reach in each direction: a side lies there.
    let sides: Vec<(Vec2, f32)> = (0..FIT_DIRECTIONS)
        .map(|i| {
            let normal = Vec2::from_angle(i as f32 * std::f32::consts::TAU / FIT_DIRECTIONS as f32);
            (
                normal,
                points
                    .iter()
                    .map(|p| p.dot(normal))
                    .fold(f32::NEG_INFINITY, f32::max),
            )
        })
        .collect();
    let mut best = ([first; 3], f32::INFINITY);
    for a in 0..FIT_DIRECTIONS {
        for b in a + 1..FIT_DIRECTIONS {
            for c in b + 1..FIT_DIRECTIONS {
                let trio = [sides[a], sides[b], sides[c]];
                // They close a triangle where each turns less than half way round to the next.
                if (0..3).any(|k| trio[k].0.perp_dot(trio[(k + 1) % 3].0) <= 1e-3) {
                    continue;
                }
                let corner = |k: usize| {
                    let ((n, d), (m, e)) = (trio[k], trio[(k + 1) % 3]);
                    Vec2::new(d * m.y - e * n.y, e * n.x - d * m.x) / n.perp_dot(m)
                };
                let corners = [corner(0), corner(1), corner(2)];
                let area = (corners[1] - corners[0]).perp_dot(corners[2] - corners[0]);
                if area < best.1 {
                    best = (corners, area);
                }
            }
        }
    }
    best.0
}

/// The card of the kind of plant whose atlas is `texels`; `None` when the atlas shows nothing.
pub fn plant_card(texels: &AtlasTexels) -> Option<PlantCard> {
    let desc = &texels.desc;
    if desc.grid < 2 {
        return None;
    }
    let last = texels
        .maps
        .iter()
        .map(|m| (m.first_level + m.levels.len() as u32).saturating_sub(1))
        .min()?;
    let level = (0..=last)
        .find(|l| desc.frame.iter().all(|side| side >> l <= SIDE_MOST))
        .unwrap_or(last);
    let [width, height] = desc.frame.map(|side| side >> level);
    let [half_width, half_height] = desc.half_extent();
    let mut triangles = [[(Vec3::ZERO, Vec2::ZERO); 3]; CARD_VIEWS];
    let mut views = Vec::with_capacity(CARD_VIEWS);
    let mut reach = 0f32;
    // What the views cover and what their triangles take, in picture areas.
    let (mut covered, mut taken) = (0f32, 0f32);
    for (view, triangle) in triangles.iter_mut().enumerate() {
        let picked = pick_frames(desc.mapping, DIRECTIONS[view], desc.grid);
        let (cell, _) = picked.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
        let texels = picture(texels, cell, level)?;
        let (mut points, mut sum, mut depth) = (Vec::new(), 0f32, 0f32);
        for (i, texel) in texels.iter().enumerate() {
            if texel.coverage < EMPTY_COVERAGE {
                continue;
            }
            let at = Vec2::new((i as u32 % width) as f32, (i as u32 / width) as f32);
            sum += texel.coverage;
            depth += texel.coverage * texel.depth;
            for corner in [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE] {
                points.push((at + corner) / Vec2::new(width as f32, height as f32));
            }
        }
        covered += sum / (width * height) as f32;
        let direction = frame_dir(desc.mapping, cell, desc.grid);
        let (right, up) = frame_basis(direction);
        let middle = desc.center + direction * (depth / sum.max(1e-6) * desc.radius);
        let place = |uv: Vec2| {
            middle
                + right * ((uv.x * 2.0 - 1.0) * half_width)
                + up * ((uv.y * 2.0 - 1.0) * half_height)
        };
        let around = enclosing(&points);
        taken += (around[1] - around[0]).perp_dot(around[2] - around[0]) * 0.5;
        *triangle = around.map(|uv| (place(uv), uv));
        if direction.y.abs() < 0.5 {
            let across = |p: &Vec2| {
                (place(*p) - direction * direction.dot(place(*p)))
                    .with_y(0.0)
                    .length()
            };
            reach = reach.max(points.iter().map(across).fold(0.0, f32::max));
        }
        views.push(texels);
    }
    if covered <= 0.0 {
        return None;
    }
    let mut levels = vec![([width, height], views)];
    loop {
        let ([w, h], finer) = levels.last().expect("one is there");
        if *w % 2 != 0 || *h % 2 != 0 {
            break;
        }
        let size = [w / 2, h / 2];
        let coarser = finer
            .iter()
            .map(|texels| {
                (0..size[0] * size[1])
                    .map(|i| {
                        let (x, y) = (2 * (i % size[0]), 2 * (i / size[0]));
                        Texel::over(
                            [(0, 0), (1, 0), (0, 1), (1, 1)]
                                .map(|(dx, dy)| texels[((y + dy) * w + x + dx) as usize]),
                        )
                    })
                    .collect()
            })
            .collect();
        levels.push((size, coarser));
    }
    let mut words = vec![
        width,
        height,
        levels.len() as u32,
        (covered / taken).min(1.0).to_bits(),
        desc.light_through.bits(),
    ];
    debug_assert_eq!(words.len(), helio_mesh_api::CARD_HEADER_WORDS);
    for (_, views) in &levels {
        words.extend(views.iter().flatten().flat_map(Texel::words));
    }
    Some(PlantCard {
        words,
        triangles,
        reach,
    })
}

/// The cards of the resident atlases by content key: set when an atlas becomes resident, forgotten when it
/// goes. Clones are the same set.
#[derive(Clone, Default)]
pub struct PlantCards(Arc<Mutex<Held>>);

#[derive(Default)]
struct Held {
    cards: HashMap<u128, Arc<PlantCard>>,
    revision: u64,
}

impl PlantCards {
    fn held(&self) -> std::sync::MutexGuard<'_, Held> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The card of the atlas of `content` (`None`: it shows nothing).
    pub fn set(&self, content: u128, card: Option<Arc<PlantCard>>) {
        let mut held = self.held();
        held.revision += 1;
        match card {
            Some(card) => held.cards.insert(content, card),
            None => held.cards.remove(&content),
        };
    }

    /// The atlas of `content` is gone.
    pub fn forget(&self, content: u128) {
        let mut held = self.held();
        if held.cards.remove(&content).is_some() {
            held.revision += 1;
        }
    }

    pub fn get(&self, content: u128) -> Option<Arc<PlantCard>> {
        self.held().cards.get(&content).cloned()
    }

    /// Moves whenever a card comes or goes.
    pub fn revision(&self) -> u64 {
        self.held().revision
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_impostor_format::{Impostor, ImpostorDesc, MAPS};

    const SIDE: u32 = 16;

    /// A one-level atlas of a plant 2 m in radius about (0, 2, 0): every view covers the texels `covered` names
    /// of its frame, half a radius towards its viewer, lit there by a normal towards the viewer.
    fn atlas(covered: impl Fn(u32, u32) -> bool) -> Impostor {
        let grid = 8;
        let desc = ImpostorDesc {
            mapping: ViewMapping::Sphere,
            grid,
            frame: [SIDE, SIDE],
            square: SIDE,
            mips: 1,
            center: Vec3::new(0.0, 2.0, 0.0),
            radius: 2.0,
            bounds_min: Vec3::new(-2.0, 0.0, -2.0),
            bounds_max: Vec3::new(2.0, 4.0, 2.0),
            emissive: 0.0,
            light_through: helio_impostor_format::LightThrough::new([1.0, 1.5, 0.25], 0.5),
        };
        let mut maps: [Vec<[u8; 4]>; MAPS] = std::array::from_fn(|_| Vec::new());
        for i in 0..(grid * SIDE).pow(2) {
            let (x, y) = (i % (grid * SIDE), i / (grid * SIDE));
            let normal = oct_encode(
                ViewMapping::Sphere,
                frame_dir(desc.mapping, [x / SIDE, y / SIDE], grid),
            );
            let byte = |v: f32| (v * 255.0).round() as u8;
            maps[MAP_COLOUR].push([128, 255, 64, 200]);
            maps[MAP_DEPTH].push([191, if covered(x % SIDE, y % SIDE) { 255 } else { 0 }, 0, 0]);
            maps[MAP_NORMAL].push([byte(normal.x), byte(normal.y), 0, 0]);
            maps[MAP_SURFACE].push([255, 100, 10, 50]);
        }
        Impostor {
            desc,
            levels: vec![maps],
        }
    }

    /// The bytes of texel `at` of view `view` at level `level`.
    fn texel(card: &PlantCard, level: u32, view: usize, at: [u32; 2]) -> [[u8; 4]; 3] {
        let mut side = card.words[0];
        let mut first = helio_mesh_api::CARD_HEADER_WORDS;
        for _ in 0..level {
            first += (side * side) as usize * CARD_VIEWS * helio_mesh_api::CARD_TEXEL_WORDS;
            side /= 2;
        }
        let i = first
            + ((view as u32 * side * side + at[1] * side + at[0]) as usize)
                * helio_mesh_api::CARD_TEXEL_WORDS;
        [0, 1, 2].map(|k| card.words[i + k].to_le_bytes())
    }

    #[test]
    fn a_card_holds_each_view_down_to_a_texel() {
        // The lower left quarter of every frame.
        let card = plant_card(&AtlasTexels::raw(&atlas(|x, y| x < 8 && y < 8)))
            .expect("it shows something");
        assert_eq!(card.words[..3], [SIDE, SIDE, 5]);
        let through = helio_impostor_format::LightThrough::new([1.0, 1.5, 0.25], 0.5);
        assert_eq!(card.words[4], through.bits());
        let texels: usize = [16, 8, 4, 2, 1].iter().map(|side| side * side).sum();
        assert_eq!(
            card.words.len(),
            helio_mesh_api::CARD_HEADER_WORDS
                + texels * CARD_VIEWS * helio_mesh_api::CARD_TEXEL_WORDS
        );
        for view in 0..CARD_VIEWS {
            let [colour, shape, rest] = texel(&card, 0, view, [3, 5]);
            assert_eq!(colour, [128, 255, 64, 255], "the atlas's colour, covered");
            // Towards the viewer is the octahedron's middle, to the maps' eight bits.
            assert!(
                shape[..2].iter().all(|v| v.abs_diff(128) <= 2),
                "view {view}: {shape:?}"
            );
            assert_eq!(shape[2..], [100, 50]);
            assert!(
                rest[1] >= 254 && rest[0] == 200 && rest[2] == 10,
                "{rest:?}"
            );
            assert_eq!(texel(&card, 0, view, [8, 5])[0][3], 0, "nothing beside it");
            // Coarser, what covers and what does not keep apart, then a quarter covers the whole.
            assert_eq!(texel(&card, 3, view, [0, 0])[0], [128, 255, 64, 255]);
            assert_eq!(texel(&card, 3, view, [1, 0])[0][3], 0);
            assert_eq!(
                texel(&card, 4, view, [0, 0])[0],
                [128, 255, 64, 64],
                "the look of what covers, a quarter of it"
            );
        }
    }

    #[test]
    fn its_triangles_go_round_what_each_view_shows() {
        let covered = |x: u32, y: u32| (4..12).contains(&x) && y < 12;
        let texels = AtlasTexels::raw(&atlas(covered));
        let card = plant_card(&texels).unwrap();
        for (view, triangle) in card.triangles.iter().enumerate() {
            let [a, b, c] = triangle.map(|(_, uv)| uv);
            let area = (b - a).perp_dot(c - a);
            // The covered box is half by three quarters of the frame; the smallest triangle round a rectangle
            // has twice its area.
            assert!((area * 0.5 - 0.75).abs() < 0.02, "view {view}: {area}");
            // So half of it is there.
            assert!((f32::from_bits(card.words[3]) - 0.5).abs() < 0.02);
            for corner in [(4, 0), (12, 0), (4, 12), (12, 12)] {
                let p = Vec2::new(corner.0 as f32, corner.1 as f32) / SIDE as f32;
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    assert!(
                        (to - from).perp_dot(p - from) > -1e-4,
                        "view {view}: {p} is outside"
                    );
                }
            }
            // In the view's plane, half a radius towards its viewer, seen counter-clockwise from there.
            let [a, b, c] = triangle.map(|(at, _)| at);
            let normal = (b - a).cross(c - a).normalize();
            assert!(
                normal.dot(DIRECTIONS[view]) > 0.9,
                "view {view} faces {normal}"
            );
            let depth = normal.dot(a - Vec3::new(0.0, 2.0, 0.0));
            assert!(
                (depth - (191.0 / 255.0 * 2.0 - 1.0) * 2.0).abs() < 1e-3,
                "view {view}: {depth}"
            );
        }
        // Its texels lie a metre either side of the axis, and the picture's plane a metre before it.
        assert!((1.0..2.0).contains(&card.reach), "{}", card.reach);
    }

    #[test]
    fn an_atlas_that_shows_nothing_has_no_card() {
        assert!(plant_card(&AtlasTexels::raw(&atlas(|_, _| false))).is_none());
    }

    #[test]
    fn the_cards_move_on_only_when_one_comes_or_goes() {
        let cards = PlantCards::default();
        let card = plant_card(&AtlasTexels::raw(&atlas(|_, _| true))).map(Arc::new);
        let start = cards.revision();
        cards.set(7, card.clone());
        assert!(cards.get(7).is_some() && cards.revision() > start);
        let set = cards.revision();
        cards.forget(8);
        assert_eq!(cards.revision(), set, "it had none");
        cards.forget(7);
        assert!(cards.get(7).is_none() && cards.revision() > set);
    }
}
