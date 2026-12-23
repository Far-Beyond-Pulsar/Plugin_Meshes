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

/// The atlas's views around `toward` (the others stay empty), texel by texel as
/// `bake_texels` makes them.
fn bake(plan: &Plan, bvh: &Bvh, normals: &[Vec3], indices: &[u32], toward: Vec3) -> Impostor {
    let d = plan.desc;
    let (width, height) = (d.frame[0] as usize, d.frame[1] as usize);
    let crop = Vec2::new(
        ((d.square - d.frame[0]) / 2) as f32,
        ((d.square - d.frame[1]) / 2) as f32,
    );
    let per = plan.options.supersample;
    let reach = TEXEL_LAYER * 2.0 / d.square as f32;
    let mut sheet = plan.sheet();
    for (cell, _) in pick_frames(d.mapping, toward, d.grid) {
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
    let impostor = bake(&plan, &bvh, &normals, &indices, eye);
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
                // With the crown's lobe the atlas loses no direct light. Its normals
                // alone lean towards the views, being one mean a texel: 1.19 with the
                // sun behind the camera, 0.95 to the side, 0.88 behind the tree.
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
