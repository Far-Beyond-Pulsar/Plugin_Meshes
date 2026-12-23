//! CPU references of the shader math, for tests and for tools that want to
//! reproduce the shade (e.g. a debug picker). Mirrors `vgs_bary`,
//! `vgs_bary_steps`, `vgs_pixel_ndc`, `vgs_point_of` and `vgs_point_pixel` in
//! `shaders/vg_common.wgsl` exactly.

use glam::{Mat4, Vec2, Vec3, Vec4};

/// NDC xy of a pixel position (pixels, y down) in a `width x height` target.
pub fn pixel_ndc(pixel: Vec2, size: Vec2) -> Vec2 {
    Vec2::new(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0)
}

/// Exact perspective-correct barycentrics (weights of vertices 0, 1, 2; they
/// sum to 1) of the pixel at `ndc` in the triangle with clip-space vertices
/// `c`. Works for triangles straddling the near plane: it solves
/// `sum(b_i * (c_i.xy - ndc * c_i.w)) = 0`, so the homogeneous weights are the
/// perspective-correct ones without any per-vertex divide.
pub fn bary_from_clip(c: [Vec4; 3], ndc: Vec2) -> [f32; 3] {
    let e = [
        c[0].truncate().truncate() - ndc * c[0].w,
        c[1].truncate().truncate() - ndc * c[1].w,
        c[2].truncate().truncate() - ndc * c[2].w,
    ];
    let b = [
        e[1].x * e[2].y - e[2].x * e[1].y,
        e[2].x * e[0].y - e[0].x * e[2].y,
        e[0].x * e[1].y - e[1].x * e[0].y,
    ];
    let s = b[0] + b[1] + b[2];
    if s.abs() < 1e-30 {
        return [1.0, 0.0, 0.0];
    }
    [b[0] / s, b[1] / s, b[2] / s]
}

/// [`bary_from_clip`] at `ndc`, and how far the weights move to the neighbours
/// `step.x` along x and `step.y` along y (`vgs_bary_steps`).
pub fn bary_steps(c: [Vec4; 3], ndc: Vec2, step: Vec2) -> [[f32; 3]; 3] {
    let e = c.map(|c| c.truncate().truncate() - ndc * c.w);
    let cross = |a: usize, b: usize| e[a].x * e[b].y - e[b].x * e[a].y;
    let n = [cross(1, 2), cross(2, 0), cross(0, 1)];
    let x = |a: usize, b: usize| (c[b].w * e[a].y - c[a].w * e[b].y) * step.x;
    let y = |a: usize, b: usize| (c[a].w * e[b].x - c[b].w * e[a].x) * step.y;
    let s = n[0] + n[1] + n[2];
    let nothing = [1.0, 0.0, 0.0];
    let at = if s.abs() < 1e-30 {
        nothing
    } else {
        n.map(|v| v / s)
    };
    let moved = |along: [f32; 3]| -> [f32; 3] {
        let more = along[0] + along[1] + along[2];
        let there = s + more;
        std::array::from_fn(|i| {
            if there.abs() < 1e-30 {
                nothing[i] - at[i]
            } else if s.abs() < 1e-30 {
                (n[i] + along[i]) / there - at[i]
            } else {
                (along[i] - at[i] * more) / there
            }
        })
    };
    [
        at,
        moved([x(1, 2), x(2, 0), x(0, 1)]),
        moved([y(1, 2), y(2, 0), y(0, 1)]),
    ]
}

/// Clip-space position under the engine's `proj * (view * world)` order.
pub fn clip(view: Mat4, proj: Mat4, world: Vec3) -> Vec4 {
    proj * (view * world.extend(1.0))
}

/// Depth (reversed-Z) at barycentrics `b` of clip-space vertices `c`.
pub fn depth_at(c: [Vec4; 3], b: [f32; 3]) -> f32 {
    let p = c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
    p.z / p.w
}

/// Barycentrics of the point where the ray `origin + t * dir` meets the plane
/// of the world-space triangle `v`, by area ratios. Independent of the
/// projection, so it checks [`bary_from_clip`] against geometry rather than
/// against itself. `None` if the ray is parallel to the plane.
pub fn bary_from_ray(v: [Vec3; 3], origin: Vec3, dir: Vec3) -> Option<[f32; 3]> {
    let n = (v[1] - v[0]).cross(v[2] - v[0]);
    let denom = n.dot(dir);
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = n.dot(v[0] - origin) / denom;
    let p = origin + dir * t;
    let area = n.length_squared();
    let b1 = n.dot((p - v[0]).cross(v[2] - v[0])) / area;
    let b2 = n.dot((v[1] - v[0]).cross(p - v[0])) / area;
    Some([1.0 - b1 - b2, b1, b2])
}

/// Pixels a side of a tile of the shade's points (WGSL `VGS_POINT_TILE`).
pub const POINT_TILE: u32 = 8;

/// The shade's point of pixel `px` of a target of `size` pixels: tiles of
/// [`POINT_TILE`] row by row, each tile's pixels row by row, the last column and
/// row of tiles cut to the target.
pub fn point_of(px: [u32; 2], size: [u32; 2]) -> u32 {
    let tile = px.map(|v| v / POINT_TILE);
    let rows = POINT_TILE.min(size[1] - tile[1] * POINT_TILE);
    let cols = POINT_TILE.min(size[0] - tile[0] * POINT_TILE);
    tile[1] * POINT_TILE * size[0]
        + tile[0] * POINT_TILE * rows
        + (px[1] % POINT_TILE) * cols
        + px[0] % POINT_TILE
}

/// The pixel of `point` (less than the target's pixels): [`point_of`]'s inverse.
pub fn point_pixel(point: u32, size: [u32; 2]) -> [u32; 2] {
    let band = point / (POINT_TILE * size[0]);
    let rows = POINT_TILE.min(size[1] - band * POINT_TILE);
    let in_band = point - band * POINT_TILE * size[0];
    let column = in_band / (POINT_TILE * rows);
    let cols = POINT_TILE.min(size[0] - column * POINT_TILE);
    let in_tile = in_band - column * POINT_TILE * rows;
    [
        column * POINT_TILE + in_tile % cols,
        band * POINT_TILE + in_tile / cols,
    ]
}
