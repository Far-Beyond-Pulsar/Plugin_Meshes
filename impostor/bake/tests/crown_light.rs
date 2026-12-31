//! Direct sun on one leaf crown, seen as triangles and through its atlas
//! (Pulsar-Native#2216). A measurement: it prints where the two differ, term by
//! term, and holds the findings that narrow the cause.
//!
//! The atlas is the baker's (`bake_trace.wgsl`'s texel rule, `Plan::finish`'s
//! mips) and the march is the reference's. The lighting is the two lobes that
//! differ between the paths (`surface_bsdf.wgsl`): a leaf is Lambert in front
//! and Lambert through from behind; a crown texel adds the broad lobe
//! `through * (1 - cos) / 2`. Specular and the view's factor are left out.
//! Sun visibility is a ray through the leaves, not a shadow map.
//!
//! `cargo test -p helio-impostor-bake --release --test crown_light -- --nocapture`

use glam::{Vec2, Vec3, Vec4};
use helio_impostor_bake::reference::{sample, view_ray, Reconstruction, View};
use helio_impostor_bake::{plan, BakeOptions, Bvh, Mesh, Plan, Texel, TEXEL_LAYER};
use helio_impostor_format::{frame_bounds, pick_frames, Impostor};
use rayon::prelude::*;

/// A leaf's diffuse colour, and what it lets through (a transmission share of 0.4).
const ALBEDO: f32 = 0.12;
const THROUGH: f32 = ALBEDO * 0.4;
const RADIUS: f32 = 5.0;
const CLUMP: f32 = 0.6;

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

fn in_ball(state: &mut u32) -> Vec3 {
    loop {
        let p = Vec3::new(random(state), random(state), random(state)) * 2.0 - 1.0;
        if p.length_squared() <= 1.0 {
            return p;
        }
    }
}

/// Square leaves of 12 cm, facing every way, in 220 clumps inside a 5 m ball.
fn crown() -> (Vec<Vec3>, Vec<Vec3>, Vec<u32>) {
    let mut state = 7u32;
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..220 {
        let centre = in_ball(&mut state) * (RADIUS - CLUMP);
        for _ in 0..180 {
            let at = centre + in_ball(&mut state) * CLUMP;
            let n = in_ball(&mut state).normalize_or(Vec3::Y);
            let (x, y) = n.any_orthonormal_pair();
            let first = positions.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                positions.push(at + (x * a + y * b) * 0.062);
            }
            normals.extend([n; 4]);
            indices.extend([0, 1, 2, 0, 2, 3].map(|k| first + k));
        }
    }
    (positions, normals, indices)
}

/// The atlas's views around each of `toward` (the others stay empty), texel by
/// texel as `bake_texels` makes them.
fn bake(plan: &Plan, bvh: &Bvh, normals: &[Vec3], indices: &[u32], toward: &[Vec3]) -> Impostor {
    let d = plan.desc;
    let (width, height) = (d.frame[0] as usize, d.frame[1] as usize);
    let crop = Vec2::new(
        ((d.square - d.frame[0]) / 2) as f32,
        ((d.square - d.frame[1]) / 2) as f32,
    );
    let per = plan.options.supersample;
    let reach = TEXEL_LAYER * 2.0 / d.square as f32;
    let mut sheet = plan.sheet();
    let mut cells: Vec<[u32; 2]> = toward
        .iter()
        .flat_map(|&to| pick_frames(d.mapping, to, d.grid).map(|(cell, _)| cell))
        .collect();
    cells.sort_unstable();
    cells.dedup();
    for cell in cells {
        let view = (cell[1] * d.grid + cell[0]) as usize;
        let [f, r, u] = plan.views[view];
        let texels: Vec<Texel> = (0..width * height)
            .into_par_iter()
            .map(|i| {
                let corner = Vec2::new((i % width) as f32, (i / width) as f32) + crop;
                let hits: Vec<(f32, Vec3)> = (0..per * per)
                    .filter_map(|k| {
                        let within =
                            (Vec2::new((k % per) as f32, (k / per) as f32) + 0.5) / per as f32;
                        let uv = (corner + within) / d.square as f32 - 0.5;
                        let origin =
                            d.center + (r * uv.x + u * uv.y + f * 0.525) * (2.0 * d.radius);
                        let hit = bvh.intersect(origin, -f, 0.0, 2.1 * d.radius, u32::MAX)?;
                        let n = normals[indices[hit.triangle as usize * 3] as usize];
                        let n = if n.dot(f) < 0.0 { -n } else { n };
                        Some(((origin - f * hit.t - d.center).dot(f) / d.radius, n))
                    })
                    .collect();
                if hits.is_empty() {
                    return Texel::default();
                }
                let within = |near: f32, depth: f32| depth <= near && depth > near - reach;
                let (_, near) = hits
                    .iter()
                    .map(|h| (hits.iter().filter(|o| within(h.0, o.0)).count(), h.0))
                    .max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))
                    .unwrap();
                let layer: Vec<&(f32, Vec3)> = hits.iter().filter(|h| within(near, h.0)).collect();
                let count = layer.len() as f32;
                let mean = layer.iter().map(|h| h.1).sum::<Vec3>() / count;
                Texel {
                    albedo: [ALBEDO; 3],
                    occlusion: 1.0,
                    depth: layer.iter().map(|h| h.0).sum::<f32>() / count,
                    normal: mean.normalize_or(f).to_array(),
                    coverage: hits.len() as f32 / (per * per) as f32,
                    spread: mean.length().min(1.0),
                    roughness: 0.7,
                    ..Default::default()
                }
            })
            .collect();
        plan.place(&mut sheet, view * width * height, &texels);
    }
    plan.finish(sheet)
}

/// A visible point: where, its normal, and the triangle to leave out of its own shadow ray.
struct Seen {
    at: Vec3,
    normal: Vec3,
    triangle: u32,
}

fn leaf(cos: f32) -> f32 {
    if cos > 0.0 {
        ALBEDO * cos
    } else {
        THROUGH * -cos
    }
}

fn crown_texel(cos: f32) -> f32 {
    ALBEDO * cos.max(0.0) + THROUGH * 0.5 * (1.0 - cos)
}

/// Whether the sun reaches each point past `bias` metres.
fn visibility(bvh: &Bvh, seen: &[Seen], sun: Vec3, bias: f32) -> Vec<f32> {
    seen.iter()
        .map(|s| {
            let blocked = bvh.intersect(s.at, sun, bias, f32::INFINITY, s.triangle);
            if blocked.is_some() {
                0.0
            } else {
                1.0
            }
        })
        .collect()
}

/// The mean over the visible points of `lobe` of the sun's cosine, times what `lit` lets through.
fn mean(seen: &[Seen], sun: Vec3, lobe: fn(f32) -> f32, lit: Option<&[f32]>) -> f32 {
    let sum: f32 = seen
        .iter()
        .enumerate()
        .map(|(i, s)| lobe(s.normal.dot(sun)) * lit.map_or(1.0, |v| v[i]))
        .sum();
    sum / seen.len() as f32
}

#[test]
fn a_crown_under_the_sun_as_triangles_and_as_an_atlas() {
    let (positions, normals, indices) = crown();
    let uvs = vec![Vec2::ZERO; positions.len()];
    let tangents = vec![Vec4::ZERO; positions.len()];
    let materials = vec![0; indices.len() / 3];
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        tangents: &tangents,
        colors: &[],
        indices: &indices,
        materials: &materials,
    };
    let bvh = Bvh::new(&positions, &indices);
    let plan = plan(&mesh, &BakeOptions::default()).unwrap();
    let elevation = 10f32.to_radians();
    let eye = Vec3::new(
        0.35f32.sin() * elevation.cos(),
        elevation.sin(),
        0.35f32.cos() * elevation.cos(),
    );
    let impostor = bake(&plan, &bvh, &normals, &indices, &[eye]);
    let bounds = frame_bounds(&impostor);

    let view = View {
        direction: eye,
        size: 80,
    };
    let mut state = 3u32;
    let rays: Vec<(Vec3, Vec3, [f32; 4])> = (0..view.size * view.size)
        .map(|p| {
            let jitter = Vec2::new(random(&mut state), random(&mut state));
            let (origin, direction) = view_ray(&view, &impostor, p, jitter);
            (
                origin,
                direction,
                std::array::from_fn(|_| random(&mut state)),
            )
        })
        .collect();
    let triangles: Vec<Seen> = rays
        .iter()
        .filter_map(|&(origin, direction, _)| {
            let hit = bvh.intersect(origin, direction, 0.0, f32::INFINITY, u32::MAX)?;
            let n = normals[indices[hit.triangle as usize * 3] as usize];
            Some(Seen {
                at: origin + direction * hit.t,
                normal: if n.dot(eye) < 0.0 { -n } else { n },
                triangle: hit.triangle,
            })
        })
        .collect();

    for level in 0..3 {
        let atlas: Vec<Seen> = rays
            .iter()
            .filter_map(|&(origin, direction, xi)| {
                let s = sample(
                    &impostor,
                    &bounds,
                    level,
                    Reconstruction::Stochastic,
                    origin,
                    direction,
                    xi,
                )?;
                Some(Seen {
                    at: origin + direction * s.t,
                    normal: s.normal,
                    triangle: u32::MAX,
                })
            })
            .collect();
        let depth = |seen: &[Seen]| {
            seen.iter()
                .map(|s| (s.at - impostor.desc.center).dot(eye))
                .sum::<f32>()
                / seen.len() as f32
        };
        println!(
            "level {level}: coverage triangles {:.3} atlas {:.3}; depth towards the eye {:.2} m and {:.2} m",
            triangles.len() as f32 / rays.len() as f32,
            atlas.len() as f32 / rays.len() as f32,
            depth(&triangles),
            depth(&atlas),
        );
        for (name, azimuth) in [
            ("behind the camera", 25.0f32),
            ("to the side", 90.0),
            ("behind the tree", 155.0),
        ] {
            let (a, e) = (0.35 + azimuth.to_radians(), 45f32.to_radians());
            let sun = Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos());
            let lobes = mean(&atlas, sun, crown_texel, None) / mean(&triangles, sun, leaf, None);
            let normals_as_leaves =
                mean(&atlas, sun, leaf, None) / mean(&triangles, sun, leaf, None);
            print!("  sun {name}: unshadowed {lobes:.2} (atlas normals lit as leaves {normals_as_leaves:.2})");
            let mut seen_and_lit = Vec::new();
            for bias in [0.0f32, 0.01, 0.05] {
                let of_triangles = visibility(&bvh, &triangles, sun, bias.max(1e-3));
                let of_atlas = visibility(&bvh, &atlas, sun, bias);
                let share = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
                let seen = share(&of_atlas) / share(&of_triangles);
                let lit = mean(&atlas, sun, crown_texel, Some(&of_atlas))
                    / mean(&triangles, sun, leaf, Some(&of_triangles));
                print!("; bias {bias}: sun seen {seen:.2}, lit {lit:.2}");
                seen_and_lit.push((seen, lit));
            }
            println!();
            if level == 0 {
                // With the crown's lobe the atlas loses no direct light, and its
                // normals alone light about as the leaves' do.
                assert!(lobes > 1.05, "{name}: {lobes}");
                assert!(
                    (0.85..1.25).contains(&normals_as_leaves),
                    "{name}: {normals_as_leaves}"
                );
                // The atlas's points are off the leaves' own surfaces: with no bias they
                // see less of the sun, and with a few centimetres the loss is gone.
                assert!(seen_and_lit[0].0 < 0.95, "{name}: {}", seen_and_lit[0].0);
                assert!(seen_and_lit[2].1 > 1.05, "{name}: {}", seen_and_lit[2].1);
            }
        }
    }
}

/// The triangle point of the view ray nearest along it to `t`: where the leaf
/// the atlas point stands for is.
fn snapped(bvh: &Bvh, origin: Vec3, direction: Vec3, t: f32) -> Option<(f32, u32)> {
    let (mut after, mut skip) = (0.0, u32::MAX);
    let mut before: Option<(f32, u32)> = None;
    while let Some(hit) = bvh.intersect(origin, direction, after, f32::INFINITY, skip) {
        if hit.t >= t {
            return match before {
                Some(b) if t - b.0 < hit.t - t => Some(b),
                _ => Some((hit.t, hit.triangle)),
            };
        }
        before = Some((hit.t, hit.triangle));
        (after, skip) = (hit.t, hit.triangle);
    }
    before
}

/// Whether the sun reaches each point past `bias` metres when the crown's
/// caster is its own atlas, marched along the sun's rays as
/// `impostor_shadow.wgsl` marches it into a shadow face: the point is blocked
/// where the march meets a surface more than `bias` sunward of it.
fn atlas_visibility(impostor: &Impostor, seen: &[Seen], sun: Vec3, bias: f32) -> Vec<f32> {
    let bounds = frame_bounds(impostor);
    let back = 4.0 * impostor.desc.radius;
    let mut state = 17u32;
    seen.iter()
        .map(|s| {
            let mut xi: [f32; 4] = std::array::from_fn(|_| random(&mut state));
            // A depth takes no normal draw.
            xi[2] = 0.0;
            let origin = s.at + sun * back;
            let caster = sample(
                impostor,
                &bounds,
                0,
                Reconstruction::Stochastic,
                origin,
                -sun,
                xi,
            );
            if caster.is_some_and(|c| c.t < back - bias) {
                0.0
            } else {
                1.0
            }
        })
        .collect()
}

/// Pulsar-Native#2216: do the atlas's points shadow themselves, and by what.
/// Each row is the share of points the sun reaches, for the triangles' own
/// points, the atlas's points and the atlas's points moved along the view ray
/// onto the nearest leaf, with the leaves as caster and with the atlas as
/// caster (the engine's case with impostor shadows). Read it as:
///
/// - atlas below moved, leaves casting: the stored depth is off its leaf;
/// - atlas casting below leaves casting on the same points: the caster's
///   march (another view's depths) covers the receiver's points;
/// - loss that stays at a large bias: not self-shadow.
///
/// `cargo test -p helio-impostor-bake --release --test crown_light atlas_points -- --nocapture`
#[test]
fn atlas_points_against_the_leaves_and_against_their_own_atlas() {
    let (positions, normals, indices) = crown();
    let uvs = vec![Vec2::ZERO; positions.len()];
    let tangents = vec![Vec4::ZERO; positions.len()];
    let materials = vec![0; indices.len() / 3];
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        tangents: &tangents,
        colors: &[],
        indices: &indices,
        materials: &materials,
    };
    let bvh = Bvh::new(&positions, &indices);
    let plan = plan(&mesh, &BakeOptions::default()).unwrap();
    let elevation = 10f32.to_radians();
    let eye = Vec3::new(
        0.35f32.sin() * elevation.cos(),
        elevation.sin(),
        0.35f32.cos() * elevation.cos(),
    );
    let suns = [25.0f32, 90.0, 155.0].map(|azimuth| {
        let (a, e) = (0.35 + azimuth.to_radians(), 45f32.to_radians());
        Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos())
    });
    let impostor = bake(
        &plan,
        &bvh,
        &normals,
        &indices,
        &[eye, suns[0], suns[1], suns[2]],
    );
    let bounds = frame_bounds(&impostor);
    let view = View {
        direction: eye,
        size: 80,
    };

    let mut state = 3u32;
    let (mut triangles, mut atlas, mut moved) = (Vec::new(), Vec::new(), Vec::new());
    // How far each atlas point lies behind (positive) its nearest leaf, along
    // the view ray.
    let mut behind = Vec::new();
    for p in 0..view.size * view.size {
        let jitter = Vec2::new(random(&mut state), random(&mut state));
        let (origin, direction) = view_ray(&view, &impostor, p, jitter);
        let xi = std::array::from_fn(|_| random(&mut state));
        if let Some(hit) = bvh.intersect(origin, direction, 0.0, f32::INFINITY, u32::MAX) {
            triangles.push(Seen {
                at: origin + direction * hit.t,
                normal: Vec3::Y,
                triangle: hit.triangle,
            });
        }
        let Some(s) = sample(
            &impostor,
            &bounds,
            0,
            Reconstruction::Stochastic,
            origin,
            direction,
            xi,
        ) else {
            continue;
        };
        let Some((t, triangle)) = snapped(&bvh, origin, direction, s.t) else {
            continue;
        };
        behind.push(s.t - t);
        atlas.push(Seen {
            at: origin + direction * s.t,
            normal: s.normal,
            triangle: u32::MAX,
        });
        moved.push(Seen {
            at: origin + direction * t,
            normal: s.normal,
            triangle,
        });
    }
    assert!(atlas.len() > 1000, "{} atlas points", atlas.len());

    behind.sort_by(f32::total_cmp);
    let at = |share: f32| behind[((behind.len() - 1) as f32 * share) as usize];
    println!(
        "atlas points behind their leaf (m): 10% {:.3}, median {:.3}, 90% {:.3}; {:.2} of them behind",
        at(0.1),
        at(0.5),
        at(0.9),
        behind.iter().filter(|d| **d > 0.0).count() as f32 / behind.len() as f32,
    );
    let share = |v: Vec<f32>| v.iter().sum::<f32>() / v.len() as f32;
    for sun in suns {
        let mut last = [0.0f32; 3];
        for bias in [0.001f32, 0.01, 0.05, 0.2, 0.5] {
            let leaves =
                [&triangles, &atlas, &moved].map(|seen| share(visibility(&bvh, seen, sun, bias)));
            let cast = [&triangles, &atlas, &moved]
                .map(|seen| share(atlas_visibility(&impostor, seen, sun, bias)));
            println!(
                "sun {sun:.2} bias {bias}: leaves cast: triangles {:.3} atlas {:.3} moved {:.3}; atlas casts: triangles {:.3} atlas {:.3} moved {:.3}",
                leaves[0], leaves[1], leaves[2], cast[0], cast[1], cast[2],
            );
            // A larger bias only drops blockers.
            for (now, before) in leaves.iter().zip(last) {
                assert!(*now >= before, "{now} below {before} at bias {bias}");
            }
            last = leaves;
        }
    }
}

/// One pixel of a frame's depth: how far along the view the surface is, and its shading normal.
type Pixel = Option<(f32, Vec3)>;

/// A frame of the crown seen from `distance` metres, orthographic: what the engine's lighting reads
/// back from the G-buffer and the depth buffer.
struct Frame {
    size: u32,
    centre: Vec3,
    right: Vec3,
    up: Vec3,
    /// From the crown towards the eye.
    eye: Vec3,
    /// Metres a pixel.
    pixel: f32,
    distance: f32,
    held: Vec<Pixel>,
}

impl Frame {
    fn get(&self, x: i32, y: i32) -> Pixel {
        let size = self.size as i32;
        (x >= 0 && y >= 0 && x < size && y < size)
            .then(|| self.held[(y * size + x) as usize])
            .flatten()
    }

    /// The point at pixel position `at`, `depth` metres from the eye.
    fn point(&self, at: Vec2, depth: f32) -> Vec3 {
        let offset = (at - Vec2::splat(self.size as f32 * 0.5)) * self.pixel;
        self.centre
            + self.right * offset.x
            + self.up * offset.y
            + self.eye * (self.distance - depth)
    }

    /// Where `point` falls: its pixel position, and its depth.
    fn project(&self, point: Vec3) -> (Vec2, f32) {
        let from = point - self.centre;
        let at = Vec2::new(from.dot(self.right), from.dot(self.up)) / self.pixel
            + Vec2::splat(self.size as f32 * 0.5);
        (at, self.distance - from.dot(self.eye))
    }

    /// `surface_plane_normal` of `deferred_lighting.wgsl`.
    fn plane_normal(&self, x: i32, y: i32, depth: f32, shading: Vec3) -> Vec3 {
        let here = self.point(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), depth);
        let limit = 0.02 * self.distance;
        let max = self.size as i32 - 1;
        let (qx, qy) = ((x + 1).min(max), (y + 1).min(max));
        let (Some((dx, _)), Some((dy, _))) = (self.get(qx, y), self.get(x, qy)) else {
            return shading;
        };
        let step_x = self.point(Vec2::new(qx as f32 + 0.5, y as f32 + 0.5), dx) - here;
        let step_y = self.point(Vec2::new(x as f32 + 0.5, qy as f32 + 0.5), dy) - here;
        if step_x.length() > limit || step_y.length() > limit {
            return shading;
        }
        match step_y.cross(step_x).try_normalize() {
            Some(n) if n.dot(shading) >= 0.0 => n,
            Some(n) => -n,
            None => shading,
        }
    }

    /// `contact_shadow` of `contact_shadow.wgsl`, without a depth pyramid and without the fade at the
    /// screen's edge: false where the march towards `sun` finds an occluder within `reach`.
    fn contact_lit(&self, position: Vec3, normal: Vec3, sun: Vec3, reach: f32) -> bool {
        if reach < 0.025 || normal.dot(sun) <= 0.0 {
            return true;
        }
        let origin = position + normal * 0.02;
        let (start, z_start) = self.project(origin);
        let (finish, z_finish) = self.project(origin + sun * reach);
        let delta = finish - start;
        let span = delta.x.abs().max(delta.y.abs());
        if span < 0.5 {
            return true;
        }
        let stride = (span / 32.0).max(1.0);
        let mut t = (0.5 * stride / span).min(0.5);
        for _ in 0..96 {
            if t >= 1.0 {
                break;
            }
            let at = start + delta * t;
            let z = z_start + (z_finish - z_start) * t;
            let next = (t + stride / span).min(1.0);
            let (x, y) = (at.x.floor() as i32, at.y.floor() as i32);
            if at.x < 0.0 || at.y < 0.0 || at.x >= self.size as f32 || at.y >= self.size as f32 {
                break;
            }
            if let Some((surface, _)) = self.get(x, y) {
                let z_next = z_start + (z_finish - z_start) * next;
                let thickness = (z.max(z_next) * 0.002).max(0.025);
                if z.max(z_next) - surface > 0.003 && z.min(z_next) - surface < thickness {
                    return false;
                }
            }
            t = next + 0.001 / span;
        }
        true
    }

    /// The mean over the covered pixels of the light's lobe, without and with contact shadows of
    /// `reach` metres, as `shadow_factor` multiplies them.
    fn lit(&self, sun: Vec3, lobe: fn(f32) -> f32, reach: f32) -> (f32, f32) {
        let (mut open, mut shadowed, mut count) = (0.0, 0.0, 0u32);
        for y in 0..self.size as i32 {
            for x in 0..self.size as i32 {
                let Some((depth, shading)) = self.get(x, y) else {
                    continue;
                };
                let light = lobe(shading.dot(sun));
                let plane = self.plane_normal(x, y, depth, shading);
                let back = shading.dot(sun) < -1e-4;
                let receiver = if back { -plane } else { plane };
                let position = self.point(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), depth);
                open += light;
                if self.contact_lit(position, receiver, sun, reach) {
                    shadowed += light;
                }
                count += 1;
            }
        }
        (open / count as f32, shadowed / count as f32)
    }
}

/// Pulsar-Native#2216: what the screen-space contact shadows take from the crown's direct sun when
/// its pixels are triangles and when they are atlas points. The frame is the far band's: 80 and 160
/// pixels across the crown, the eye where a 1440 pixel high, 60 degree view shows it that large.
///
/// What it finds: both lose 14 to 49% to the march, about equally. With the sun behind the tree the
/// atlas loses some more (its lead over the triangles goes from 1.37 to 1.27), and it still takes
/// more direct light than they do, so contact shadows do not make the far crown the darker one here.
///
/// `cargo test -p helio-impostor-bake --release --test crown_light contact -- --nocapture`
#[test]
fn contact_shadows_on_the_crown_as_triangles_and_as_an_atlas() {
    let (positions, normals, indices) = crown();
    let uvs = vec![Vec2::ZERO; positions.len()];
    let tangents = vec![Vec4::ZERO; positions.len()];
    let materials = vec![0; indices.len() / 3];
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        tangents: &tangents,
        colors: &[],
        indices: &indices,
        materials: &materials,
    };
    let bvh = Bvh::new(&positions, &indices);
    let plan = plan(&mesh, &BakeOptions::default()).unwrap();
    let elevation = 10f32.to_radians();
    let eye = Vec3::new(
        0.35f32.sin() * elevation.cos(),
        elevation.sin(),
        0.35f32.cos() * elevation.cos(),
    );
    let impostor = bake(&plan, &bvh, &normals, &indices, &[eye]);
    let bounds = frame_bounds(&impostor);
    for size in [80u32, 160] {
        let diameter = 2.0 * impostor.desc.radius;
        let pixel = diameter / size as f32;
        // Metres a pixel of the view above, per metre of distance.
        let distance = pixel / (2.0 * 30f32.to_radians().tan() / 1440.0);
        let up = (Vec3::Y - eye * eye.y).normalize();
        let right = up.cross(eye);
        let mut state = 3u32;
        let frame = || Frame {
            size,
            centre: impostor.desc.center,
            right,
            up,
            eye,
            pixel,
            distance,
            held: vec![None; (size * size) as usize],
        };
        let (mut triangles, mut atlas) = (frame(), frame());
        for p in 0..size * size {
            let jitter = Vec2::new(random(&mut state), random(&mut state));
            // The pixel's ray, in the frame's own basis.
            let at = Vec2::new((p % size) as f32, (p / size) as f32) + jitter;
            let origin = triangles.point(at, distance - diameter);
            let direction = -eye;
            let depth = |t: f32| distance - diameter + t;
            let xi = std::array::from_fn(|_| random(&mut state));
            if let Some(hit) = bvh.intersect(origin, direction, 0.0, f32::INFINITY, u32::MAX) {
                let n = normals[indices[hit.triangle as usize * 3] as usize];
                let n = if n.dot(eye) < 0.0 { -n } else { n };
                triangles.held[p as usize] = Some((depth(hit.t), n));
            }
            if let Some(s) = sample(
                &impostor,
                &bounds,
                0,
                Reconstruction::Stochastic,
                origin,
                direction,
                xi,
            ) {
                atlas.held[p as usize] = Some((depth(s.t), s.normal));
            }
        }
        for (name, azimuth) in [
            ("behind the camera", 25.0f32),
            ("to the side", 90.0),
            ("behind the tree", 155.0),
        ] {
            let (a, e) = (0.35 + azimuth.to_radians(), 45f32.to_radians());
            let sun = Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos());
            let (open_t, lit_t) = triangles.lit(sun, leaf, 0.5);
            let (open_a, lit_a) = atlas.lit(sun, crown_texel, 0.5);
            println!(
                "{size} px at {distance:.0} m, sun {name}: kept by contact shadows: triangles {:.3}, atlas {:.3}; atlas/triangles {:.2} without, {:.2} with",
                lit_t / open_t,
                lit_a / open_a,
                open_a / open_t,
                lit_a / lit_t,
            );
            assert!(lit_a / lit_t > 1.1, "{name}: {}", lit_a / lit_t);
        }
    }
}

/// A leaf that lets nothing through: a crown texel without transmission has no broad lobe either.
fn opaque(cos: f32) -> f32 {
    ALBEDO * cos.max(0.0)
}

/// The offset of the sun's traced shadow ray from a surface 100 m away (`scene_surface_offset`:
/// 2 mm, plus 4e-6 of the position, plus a hundredth of the pixel's 8 cm).
const RAY_OFFSET: f32 = 0.003;

/// Pulsar-Native#2216: the sun as the engine shadows it by default, a ray from each pixel against
/// the meshes themselves. A mesh drawn as an impostor is still its triangles to the rays, so the
/// atlas's points are shadowed by the leaves they stand for.
///
/// What it finds: without the shadow the atlas gives opaque leaves the light of the triangles, since
/// the normal comes from the texel that was hit. With leaves that let light through, the crown's
/// lobe hides the loss to the shadow. With leaves that let none through, the atlas at its finest
/// level takes about a tenth to a quarter less direct light than the triangles. The coarser levels
/// lose less, their points standing nearer the crown's surface.
///
/// `cargo test -p helio-impostor-bake --release --test crown_light traced_sun -- --nocapture`
#[test]
fn traced_sun_on_opaque_and_on_thin_leaves() {
    let (positions, normals, indices) = crown();
    let uvs = vec![Vec2::ZERO; positions.len()];
    let tangents = vec![Vec4::ZERO; positions.len()];
    let materials = vec![0; indices.len() / 3];
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        tangents: &tangents,
        colors: &[],
        indices: &indices,
        materials: &materials,
    };
    let bvh = Bvh::new(&positions, &indices);
    let plan = plan(&mesh, &BakeOptions::default()).unwrap();
    let elevation = 10f32.to_radians();
    let eye = Vec3::new(
        0.35f32.sin() * elevation.cos(),
        elevation.sin(),
        0.35f32.cos() * elevation.cos(),
    );
    let impostor = bake(&plan, &bvh, &normals, &indices, &[eye]);
    let bounds = frame_bounds(&impostor);
    let view = View {
        direction: eye,
        size: 80,
    };
    let mut state = 3u32;
    let rays: Vec<(Vec3, Vec3, [f32; 4])> = (0..view.size * view.size)
        .map(|p| {
            let jitter = Vec2::new(random(&mut state), random(&mut state));
            let (origin, direction) = view_ray(&view, &impostor, p, jitter);
            let xi = std::array::from_fn(|_| random(&mut state));
            (origin, direction, xi)
        })
        .collect();
    let triangles: Vec<Seen> = rays
        .iter()
        .filter_map(|&(origin, direction, _)| {
            let hit = bvh.intersect(origin, direction, 0.0, f32::INFINITY, u32::MAX)?;
            let n = normals[indices[hit.triangle as usize * 3] as usize];
            Some(Seen {
                at: origin + direction * hit.t,
                normal: if n.dot(eye) < 0.0 { -n } else { n },
                triangle: hit.triangle,
            })
        })
        .collect();
    for level in 0..3 {
        let atlas: Vec<Seen> = rays
            .iter()
            .filter_map(|&(origin, direction, xi)| {
                let s = sample(
                    &impostor,
                    &bounds,
                    level,
                    Reconstruction::Stochastic,
                    origin,
                    direction,
                    xi,
                )?;
                Some(Seen {
                    at: origin + direction * s.t,
                    normal: s.normal,
                    triangle: u32::MAX,
                })
            })
            .collect();
        for (name, azimuth) in [
            ("behind the camera", 25.0f32),
            ("to the side", 90.0),
            ("behind the tree", 155.0),
        ] {
            let (a, e) = (0.35 + azimuth.to_radians(), 45f32.to_radians());
            let sun = Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos());
            let of_triangles = visibility(&bvh, &triangles, sun, RAY_OFFSET);
            let of_atlas = visibility(&bvh, &atlas, sun, RAY_OFFSET);
            let ratio = |of_leaf: fn(f32) -> f32, of_texel: fn(f32) -> f32| {
                mean(&atlas, sun, of_texel, Some(&of_atlas))
                    / mean(&triangles, sun, of_leaf, Some(&of_triangles))
            };
            let (thin, solid) = (ratio(leaf, crown_texel), ratio(opaque, opaque));
            let unshadowed = mean(&atlas, sun, opaque, None) / mean(&triangles, sun, opaque, None);
            println!(
                "level {level}, sun {name}: atlas/triangles: thin leaves {thin:.2}, opaque leaves {solid:.2} ({unshadowed:.2} unshadowed)"
            );
            if level == 0 {
                assert!((0.9..1.25).contains(&thin), "{name}: {thin}");
                // The normals are the leaves': blended ones gave too much or too little here.
                assert!((0.9..1.2).contains(&unshadowed), "{name}: {unshadowed}");
                if azimuth > 45.0 {
                    // Darker than the triangles, and the ray's shadow is part of it.
                    assert!(solid < 0.9, "{name}: {solid}");
                    assert!(solid < 0.95 * unshadowed, "{name}: {solid}, {unshadowed}");
                }
            }
        }
    }
}
