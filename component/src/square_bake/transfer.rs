//! The atlas of a merged surface: each texel reads the sources' atlas at the
//! point of their surface nearest to it.

use glam::{Vec2, Vec3};
use helio_mesh_api::{MeshUpload, PackedVertex};
use helio_vg_build::{Stack, TriSet};
use rayon::prelude::*;

use super::atlas::{Chart, GUTTER};
use super::pack::{Packed, images, pack};
use super::unwrap::{Island, Unwrapped};
use super::{Atlas, BakeError, BakeSettings, Image};

/// How much smaller every chart gets when they do not fit.
const SHRINK: f32 = 0.75;

/// The texels of each chart without its gutter, and where they go.
fn layout(
    charts: &[Island],
    settings: &BakeSettings,
) -> Result<(Vec<[u32; 2]>, Packed), BakeError> {
    let largest = settings.max_atlas.saturating_sub(2 * GUTTER).max(1);
    let mut shrink = 1.0;
    loop {
        let inner: Vec<[u32; 2]> = charts
            .iter()
            .map(|chart| {
                chart.size.map(|metres| {
                    let texels = metres / settings.metres_per_texel * shrink;
                    (texels.ceil() as u32).clamp(1, largest)
                })
            })
            .collect();
        let outer: Vec<[u32; 2]> = inner.iter().map(|s| s.map(|t| t + 2 * GUTTER)).collect();
        if let Some(packed) = pack(&outer, settings.max_atlas) {
            return Ok((inner, packed));
        }
        if inner.iter().all(|&s| s == [1; 2]) {
            return Err(BakeError::AtlasTooSmall(settings.max_atlas));
        }
        shrink *= SHRINK;
    }
}

/// The point of the surface under each texel of a chart, row by row; a texel
/// no triangle covers has none.
fn points(chart: &Island, mesh: &MeshUpload, [w, h]: [u32; 2]) -> Vec<Option<Vec3>> {
    let mut points = vec![None; (w * h) as usize];
    let scale = Vec2::new(w as f32, h as f32) / Vec2::from(chart.size).max(Vec2::splat(1e-9));
    for t in &chart.triangles {
        let corners = t.map(|i| Vec3::from(mesh.vertices[i as usize].position));
        let flat = corners.map(|p| {
            let at = Vec2::new(p[chart.axes[0]], p[chart.axes[1]]);
            (at - Vec2::from(chart.low)) * scale
        });
        let whole = (flat[1] - flat[0]).perp_dot(flat[2] - flat[0]);
        if whole == 0.0 {
            continue;
        }
        let low = flat[0].min(flat[1]).min(flat[2]).floor().max(Vec2::ZERO);
        let high = flat[0].max(flat[1]).max(flat[2]).ceil();
        let high = high.min(Vec2::new(w as f32, h as f32));
        for y in low.y as u32..high.y as u32 {
            for x in low.x as u32..high.x as u32 {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let part = |i: usize| (flat[(i + 1) % 3] - p).perp_dot(flat[(i + 2) % 3] - p);
                let weights = [0, 1, 2].map(|i| part(i) / whole);
                if weights.iter().all(|&it| it >= -1e-4) {
                    let at = (0..3).map(|i| corners[i] * weights[i]).sum();
                    points[(y * w + x) as usize] = Some(at);
                }
            }
        }
    }
    // A chart thinner than a texel is still of one colour.
    if points.iter().all(Option::is_none)
        && let Some(t) = chart.triangles.first()
    {
        let sum: Vec3 = t
            .iter()
            .map(|&i| Vec3::from(mesh.vertices[i as usize].position))
            .sum();
        points[0] = Some(sum / 3.0);
    }
    points
}

/// The weights of the corners at the point of a triangle nearest to `p`.
fn weights(p: Vec3, [a, b, c]: [Vec3; 3]) -> [f32; 3] {
    let n = (b - a).cross(c - a);
    let part = |s: Vec3, e: Vec3| n.dot((e - s).cross(p - s)) / n.length_squared();
    let inside = [part(b, c), part(c, a), part(a, b)];
    if n.length_squared() > 0.0 && inside.iter().all(|&it| it >= 0.0) {
        return inside;
    }
    let edges = [(a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)];
    let on = edges.map(|(s, e, i, j)| {
        let t = ((p - s).dot(e - s) / (e - s).length_squared().max(1e-20)).clamp(0.0, 1.0);
        let mut out = [0.0; 3];
        (out[i], out[j]) = (1.0 - t, t);
        (p.distance_squared(s.lerp(e, t)), out)
    });
    let nearest = on.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
    nearest.map_or([1.0, 0.0, 0.0], |it| it.1)
}

/// What the sources are at one point: their UV and their tangent frame.
#[derive(Clone, Copy)]
struct Hit {
    uv: [f32; 2],
    normal: Vec3,
    tangent: Vec3,
    bitangent: Vec3,
}

fn hit(p: Vec3, source: &MeshUpload, set: &TriSet, stack: &mut Stack) -> Hit {
    let near = set.nearest(p.to_array(), u32::MAX, stack).tri as usize;
    let corners: [PackedVertex; 3] =
        std::array::from_fn(|i| source.vertices[source.indices[near * 3 + i] as usize]);
    let weights = weights(p, corners.map(|v| Vec3::from(v.position)));
    let mix = |of: &dyn Fn(&PackedVertex) -> Vec3| -> Vec3 {
        (0..3).map(|i| of(&corners[i]) * weights[i]).sum()
    };
    let normal = mix(&|v| v.unpacked_normal().into()).normalize_or(Vec3::Y);
    let tangent = mix(&|v| v.unpacked_tangent().into()).normalize_or_zero();
    let uv = mix(&|v| Vec2::from(v.tex_coords0).extend(0.0));
    Hit {
        uv: [uv.x, uv.y],
        normal,
        tangent,
        bitangent: normal.cross(tangent) * corners[0].bitangent_sign(),
    }
}

fn read(image: &Image, uv: [f32; 2]) -> [u8; 4] {
    let at = |uv: f32, size: u32| ((uv * size as f32).max(0.0) as u32).min(size - 1);
    let index = (at(uv[1], image.height) * image.width + at(uv[0], image.width)) as usize * 4;
    let mut out = [0; 4];
    out.copy_from_slice(&image.rgba[index..index + 4]);
    out
}

/// The surface is closed also where the source had holes.
fn solid([r, g, b, _]: [u8; 4]) -> [u8; 4] {
    [r, g, b, 255]
}

/// The normal the sources shade with at `hit`, in the tangent space of
/// `frame`.
fn normal(hit: Hit, sources: &Atlas, frame: &PackedVertex) -> [u8; 4] {
    let mut world = hit.normal;
    if let Some(map) = &sources.normal {
        let [x, y, z, _] = read(map, hit.uv).map(|c| f32::from(c) / 255.0 * 2.0 - 1.0);
        world = (hit.tangent * x + hit.bitangent * y + hit.normal * z).normalize_or(world);
    }
    let n = Vec3::from(frame.unpacked_normal());
    let t = Vec3::from(frame.unpacked_tangent());
    let b = n.cross(t) * frame.bitangent_sign();
    let local = Vec3::new(world.dot(t), world.dot(b), world.dot(n));
    // What faces away from the new surface says nothing about it.
    let local = if local.z > 0.0 { local } else { Vec3::Z };
    let byte = |c: f32| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    let local = local.normalize_or(Vec3::Z);
    [byte(local.x), byte(local.y), byte(local.z), 255]
}

/// Give each texel without a point the value of a neighbour that has one.
fn spread(texels: &mut [Option<[[u8; 4]; 4]>], width: usize) {
    let mut front: Vec<usize> = (0..texels.len()).filter(|&i| texels[i].is_some()).collect();
    while !front.is_empty() {
        let mut next = Vec::new();
        for i in front {
            let x = i % width;
            let around = [
                (x > 0).then(|| i - 1),
                (x + 1 < width).then(|| i + 1),
                i.checked_sub(width),
                Some(i + width),
            ];
            for j in around.into_iter().flatten() {
                if j < texels.len() && texels[j].is_none() {
                    texels[j] = texels[i];
                    next.push(j);
                }
            }
        }
        front = next;
    }
}

fn chart(
    island: &Island,
    inner: [u32; 2],
    mesh: &MeshUpload,
    source: &MeshUpload,
    set: &TriSet,
    sources: &Atlas,
) -> Chart {
    let points = points(island, mesh, inner);
    let frame = island
        .triangles
        .first()
        .map(|t| mesh.vertices[t[0] as usize]);
    let mut stack = Stack::default();
    let [width, height] = inner.map(|s| s + 2 * GUTTER);
    let mut texels = vec![None; (width * height) as usize];
    for (i, point) in points.into_iter().enumerate() {
        let (Some(point), Some(frame)) = (point, frame) else {
            continue;
        };
        let hit = hit(point, source, set, &mut stack);
        let at = |image: &Option<std::sync::Arc<Image>>, none| {
            image.as_ref().map_or(none, |image| read(image, hit.uv))
        };
        let [x, y] = [i as u32 % inner[0], i as u32 / inner[0]];
        texels[((y + GUTTER) * width + x + GUTTER) as usize] = Some([
            solid(read(&sources.base_color, hit.uv)),
            normal(hit, sources, &frame),
            read(&sources.orm, hit.uv),
            at(&sources.emissive, [0, 0, 0, 255]),
        ]);
    }
    spread(&mut texels, width as usize);
    Chart {
        width,
        height,
        texels: texels.into_iter().map(Option::unwrap_or_default).collect(),
    }
}

/// Move each chart's UVs to where it was put.
fn set_uvs(unwrapped: &mut Unwrapped, inner: &[[u32; 2]], packed: &Packed) {
    let size = [packed.width as f32, packed.height as f32];
    for ((island, inner), at) in unwrapped.charts.iter().zip(inner).zip(&packed.at) {
        for &i in island.triangles.iter().flatten() {
            let vertex = &mut unwrapped.mesh.vertices[i as usize];
            vertex.tex_coords0 = std::array::from_fn(|a| {
                let along = vertex.position[island.axes[a]] - island.low[a];
                let part = if island.size[a] > 0.0 {
                    along / island.size[a]
                } else {
                    0.5
                };
                ((at[a] + GUTTER) as f32 + part * inner[a] as f32) / size[a]
            });
        }
    }
}

/// The unwrapped mesh with its UVs, its atlas read from `source`, whose UVs are
/// those of `sources`, and for each triangle the one of `source` nearest to it.
pub(super) fn bake(
    mut unwrapped: Unwrapped,
    source: &MeshUpload,
    sources: &Atlas,
    settings: &BakeSettings,
) -> Result<(MeshUpload, Atlas, Vec<u32>), BakeError> {
    let (inner, packed) = layout(&unwrapped.charts, settings)?;
    let corners = source.indices.as_chunks::<3>().0.iter();
    let set = TriSet::new(
        corners
            .map(|t| t.map(|i| source.vertices[i as usize].position))
            .collect(),
    );
    let charts: Vec<Chart> = unwrapped
        .charts
        .par_iter()
        .zip(&inner)
        .map(|(island, &inner)| chart(island, inner, &unwrapped.mesh, source, &set, sources))
        .collect();
    set_uvs(&mut unwrapped, &inner, &packed);
    let triangles = unwrapped.mesh.indices.as_chunks::<3>().0;
    let nearest = triangles
        .par_iter()
        .map_init(Stack::default, |stack, triangle| {
            let corners =
                triangle.map(|i| Vec3::from(unwrapped.mesh.vertices[i as usize].position));
            let middle = corners.into_iter().sum::<Vec3>() / 3.0;
            set.nearest(middle.to_array(), u32::MAX, stack).tri
        })
        .collect();
    let glows = sources.emissive.is_some();
    let atlas = images(&charts, &packed, true, glows);
    Ok((unwrapped.mesh, atlas, nearest))
}
