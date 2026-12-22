// An atlas's near hulls, built once on the GPU from the depth map as the march
// reads it, so no atlas is baked again. Appended after `impostor_views.wgsl`
// (the layout: `impostor_hull_offset`). Three dispatches in one pass:
// `cs_clear`, `cs_supports` (per level and view, the 13-direction bounds of
// every point a march of that view can return) and `cs_polytopes` (per level,
// block of views and corner cell, the vertices of the bounds' polytope).

@group(0) @binding(0) var<uniform> impostor: ImpostorDesc;
@group(0) @binding(1) var atlas_depth: texture_2d<f32>;
// Per level and view, the support of the content along each of the 26 normals,
// in radii about the atlas's centre, in 1/65536.
@group(0) @binding(2) var<storage, read_write> supports: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> hulls: array<u32>;
@group(0) @binding(4) var atlas_sampler: sampler;

const NORMALS: u32 = 26u;
const NO_SUPPORT: i32 = -2147483647;
const FIXED: f32 = 65536.0;
// The march's `solid` is coverage over 0.03: a little under its filtered read.
const COVERED: f32 = 0.019;
// What the supports are widened by before the vertices are found, in radii:
// past the merging of near vertices (`MERGE`) and the rounding of the march.
const HULL_MARGIN: f32 = 0.004;
const INSIDE: f32 = 0.0001;
const MERGE: f32 = 0.002;

// The 13 directions of a 26-DOP, unnormalised; normal `2 d` is `+`, `2 d + 1` `-`.
var<private> DIRECTIONS: array<vec3<f32>, 13> = array<vec3<f32>, 13>(
    vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, -1.0, 0.0), vec3<f32>(1.0, 0.0, 1.0),
    vec3<f32>(1.0, 0.0, -1.0), vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, -1.0),
    vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(1.0, -1.0, 1.0),
    vec3<f32>(-1.0, 1.0, 1.0),
);

fn normal_of(index: u32) -> vec3<f32> {
    let n = normalize(DIRECTIONS[index / 2u]);
    return select(n, -n, (index & 1u) != 0u);
}

@compute @workgroup_size(64)
fn cs_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&supports) {
        atomicStore(&supports[id.x], NO_SUPPORT);
    }
}

// One row of one view at one level: every texel a march can meet. A hit lies in
// the texel's square of the frame, at most `IMPOSTOR_THICKNESS` behind its depth.
@compute @workgroup_size(64)
fn cs_supports(@builtin(global_invocation_id) id: vec3<u32>) {
    let grid = impostor.grid;
    let views = grid * grid;
    let levels = min(impostor.mips, IMPOSTOR_HULL_LEVELS);
    let height = impostor.frame.y;
    let index = id.x;
    if index >= levels * views * height {
        return;
    }
    let y = index % height;
    let view = (index / height) % views;
    let level = index / (height * views);
    let frame = impostor.frame >> vec2<u32>(level);
    if y >= frame.y || frame.x == 0u {
        return;
    }
    let size = vec2<f32>(frame);
    let cell = vec2<u32>(view % grid, view / grid);
    // The atlas coordinates the march reads its texels at.
    let to_atlas = 1.0 / (size * f32(grid));
    let corner = vec2<f32>(cell) * size + 0.5;
    let basis = impostor_view_basis(cell);
    // The frame in radii: its half extent, and per normal what its axes add.
    let half_extent = vec2<f32>(impostor.frame) / f32(impostor.square);
    var along: array<vec3<f32>, 13>;
    for (var d = 0u; d < 13u; d++) {
        let n = normalize(DIRECTIONS[d]);
        along[d] = vec3<f32>(dot(n, basis[0]), dot(n, basis[1]), dot(n, basis[2]));
    }
    // A quarter texel past the texel, and a depth step, for rounding.
    let half_texel = (0.75 / size) * 2.0 * half_extent;
    var best: array<f32, 26>;
    for (var i = 0u; i < NORMALS; i++) {
        best[i] = -1e30;
    }
    var any_covered = false;
    for (var x = 0u; x < frame.x; x++) {
        let texel = vec2<f32>(f32(x), f32(y));
        let stored = textureSampleLevel(atlas_depth, atlas_sampler, (corner + texel) * to_atlas, f32(level)).rg;
        if stored.g <= COVERED {
            continue;
        }
        any_covered = true;
        let depth = stored.r * 2.0 - 1.0;
        let z_lo = depth - IMPOSTOR_THICKNESS - 1.0 / 255.0;
        let z_hi = depth + 1.0 / 255.0;
        let xy = ((texel + 0.5) / size - 0.5) * 2.0 * half_extent;
        let middle = vec3<f32>(xy, 0.5 * (z_lo + z_hi));
        let half_size = vec3<f32>(half_texel, 0.5 * (z_hi - z_lo));
        for (var d = 0u; d < 13u; d++) {
            let centre = dot(along[d], middle);
            let spread = dot(abs(along[d]), half_size);
            best[2u * d] = max(best[2u * d], centre + spread);
            best[2u * d + 1u] = max(best[2u * d + 1u], -centre + spread);
        }
    }
    if !any_covered {
        return;
    }
    let base = (level * views + view) * NORMALS;
    for (var i = 0u; i < NORMALS; i++) {
        atomicMax(&supports[base + i], i32(ceil(best[i] * FIXED)) + 1);
    }
}

// One polytope: the bounds of a `block` x `block` square of views from a corner
// cell, and the vertices of the planes' intersection.
@compute @workgroup_size(64)
fn cs_polytopes(@builtin(global_invocation_id) id: vec3<u32>) {
    let grid = impostor.grid;
    let views = grid * grid;
    let sizes = IMPOSTOR_HULL_BLOCKS;
    let index = id.x;
    if index >= IMPOSTOR_HULL_LEVELS * sizes * views {
        return;
    }
    if index == 0u {
        hulls[0] = 1u;
    }
    let level = index / (sizes * views);
    let block = (index / views) % sizes + IMPOSTOR_HULL_MIN_BLOCK;
    let cell = vec2<u32>((index % views) % grid, (index % views) / grid);
    if level >= impostor.mips || block > grid || any(cell > vec2<u32>(grid - block)) {
        return;
    }
    let at = impostor_hull_offset(level, block, cell);
    var h: array<f32, 26>;
    var covered = false;
    for (var i = 0u; i < NORMALS; i++) {
        var most = NO_SUPPORT;
        for (var y = cell.y; y < cell.y + block; y++) {
            for (var x = cell.x; x < cell.x + block; x++) {
                most = max(most, atomicLoad(&supports[(level * views + y * grid + x) * NORMALS + i]));
            }
        }
        covered = covered || most != NO_SUPPORT;
        h[i] = f32(most) / FIXED + HULL_MARGIN;
    }
    if !covered {
        hulls[at] = 0u;
        return;
    }
    // A hit lies inside the box the march is bounded by.
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let low = (impostor.bounds_min - pad - impostor.center) / impostor.radius;
    let high = (impostor.bounds_max + pad - impostor.center) / impostor.radius;
    for (var axis = 0u; axis < 3u; axis++) {
        h[2u * axis] = min(h[2u * axis], high[axis] + HULL_MARGIN);
        h[2u * axis + 1u] = min(h[2u * axis + 1u], -low[axis] + HULL_MARGIN);
    }
    var found: array<vec3<f32>, 48>;
    var count = 0u;
    var overflow = false;
    for (var i = 0u; i < NORMALS; i++) {
        let a = normal_of(i);
        for (var j = i + 1u; j < NORMALS; j++) {
            let b = normal_of(j);
            for (var l = j + 1u; l < NORMALS; l++) {
                let c = normal_of(l);
                let bc = cross(b, c);
                let det = dot(a, bc);
                if abs(det) < 0.001 {
                    continue;
                }
                let v = (h[i] * bc + h[j] * cross(c, a) + h[l] * cross(a, b)) / det;
                var inside = true;
                for (var m = 0u; m < NORMALS; m++) {
                    if dot(normal_of(m), v) > h[m] + INSIDE {
                        inside = false;
                        break;
                    }
                }
                if !inside {
                    continue;
                }
                var known = false;
                for (var k = 0u; k < count; k++) {
                    if distance(found[k], v) < MERGE {
                        known = true;
                        break;
                    }
                }
                if known {
                    continue;
                }
                if count == IMPOSTOR_HULL_VERTICES {
                    overflow = true;
                    continue;
                }
                found[count] = v;
                count += 1u;
            }
        }
    }
    if overflow || count == 0u {
        hulls[at] = IMPOSTOR_HULL_UNUSABLE;
        return;
    }
    for (var k = 0u; k < count; k++) {
        let mesh = impostor.center + found[k] * impostor.radius;
        hulls[at + 1u + 3u * k] = bitcast<u32>(mesh.x);
        hulls[at + 2u + 3u * k] = bitcast<u32>(mesh.y);
        hulls[at + 3u + 3u * k] = bitcast<u32>(mesh.z);
    }
    hulls[at] = count;
}
