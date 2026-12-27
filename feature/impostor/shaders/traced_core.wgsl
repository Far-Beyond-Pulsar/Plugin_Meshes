// The traced sun shadows of impostor casters: the layout the grid is built
// in, and one ray from a receiver towards the sun against it. Comes after
// `impostor_views.wgsl` and `impostor_proxy.wgsl`; the shader that includes it
// binds nothing of its group 0.
//
// The grid lives in the plane across the sun: a ray towards the sun is one
// point of that plane, so it reads one cell and walks nothing, whatever the
// sun's height or the world's up. A cell lists the casters whose box covers
// it; a caster wholly behind the receiver is passed over by its depth along
// the sun.
//
// The march follows SmartImposter's shadow ray (`impostor.rint`, MIT License,
// Copyright (c) 2026 SamG-Coder): one of the views around the sun, marched
// from the sun's side, front crossings, and a coverage decision at every
// crossing and every `TRACED_LAYER` of depth inside the crown. One march
// carries `TRACED_RAYS` coverage thresholds spread evenly from one random
// offset.

const TRACED_LAYER: f32 = 0.12;
const TRACED_MAX_STEPS: u32 = 40u;
const TRACED_REFINE_STEPS: u32 = 5u;
const TRACED_ALL: u32 = 0xffffu;
// `impostors.traced_coverage_once`. A view's coverage is what its whole depth
// covers, not one layer's: a march that decides again at every layer counts a
// crown several times over, and lets far too little light through it. A ray
// that crosses a caster's whole box therefore always decides once; this is for
// receivers inside the box (a crown's own), which have only part of that depth
// towards the sun and keep the layers unless it is set.
override TRACED_ONCE: bool = false;
// Coverage below this is empty.
const TRACED_EMPTY: f32 = 0.02;
// A lookup's work is bounded whatever its cell holds: a cell's list is bounded
// only by the references the grid holds, and a pixel that walks it all can
// stall the device. It walks at most `TRACED_MAX_REFS` references and starts
// no march once `TRACED_PIXEL_STEPS` steps are spent (eight whole marches of
// `TRACED_MAX_STEPS + 1`); past either it stops, and the lookup is cut
// (`TracedRay::cut`, counted as `impostors.traced_lookups_cut`). The values
// are `helio_pass_impostor::traced`'s.
const TRACED_MAX_REFS: u32 = 512u;
const TRACED_PIXEL_STEPS: u32 = 328u;

// (`TracedFrame` and `TracedTree` are the grid's rows, `mesh_traced_shadows`.)

struct TracedCell {
    offset: u32,
    count: u32,
}

struct TracedRay {
    // Bit k: threshold k's ray is stopped.
    mask: u32,
    entered: u32,
    steps: u32,
    references: u32,
    // 1: the walk stopped at a bound with casters left in the cell.
    cut: u32,
}

@group(0) @binding(0) var<storage, read> traced_frame: TracedFrame;
@group(0) @binding(1) var<storage, read> traced_cells: array<TracedCell>;
@group(0) @binding(2) var<storage, read> traced_refs: array<u32>;
@group(0) @binding(3) var<storage, read> traced_trees: array<TracedTree>;
@group(0) @binding(4) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(5) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(6) var<storage, read> traced_descs: array<ImpostorDesc>;
@group(0) @binding(7) var traced_depths: binding_array<texture_2d<f32>, 128>;
@group(0) @binding(8) var traced_sampler: sampler;

var<private> impostor: ImpostorDesc;

fn traced_texel(slot: u32, frame: ImpostorFrame, uv: vec2<f32>) -> vec2<f32> {
    return textureSampleLevel(traced_depths[slot], traced_sampler, impostor_atlas_uv(frame.level, frame.cell, uv), f32(frame.level)).rg;
}

// The coverage at frame-space `s` and whether the point is in the solid behind
// the view's surface: as deep as the box, since what is behind a leaf towards
// the sun is shaded.
fn traced_solid(slot: u32, frame: ImpostorFrame, s: vec3<f32>) -> vec2<f32> {
    if any(s.xy < vec2<f32>(0.0)) || any(s.xy > vec2<f32>(1.0)) {
        return vec2<f32>(0.0);
    }
    let texel = traced_texel(slot, frame, s.xy);
    let solid = texel.g > TRACED_EMPTY && s.z <= texel.r * 2.0 - 1.0;
    return vec2<f32>(texel.g, select(0.0, 1.0, solid));
}

// The rays of thresholds `fract(offset + k / 16)` that `coverage` stops.
fn traced_stopped(coverage: f32, offset: f32) -> u32 {
    let s = fract(offset) * 16.0;
    let first = min(u32(s), 15u);
    let below = u32(clamp(ceil(coverage * 16.0 - (s - f32(first))), 0.0, 16.0));
    if below == 0u { return 0u; }
    let low = (1u << below) - 1u;
    return ((low >> first) | (low << (16u - first))) & TRACED_ALL;
}

// Marches the ray towards the sun `origin + toward * t` (mesh space, unit
// length) against the impostor of `slot`, from the sun's side down to `skip`
// short of `origin`, adding the rays it stops to `ray`. The receiver's own
// surface is not an occluder: seen from the sun's view a lit leaf is its own
// front, and an atlas's views disagree on its depth by texels, so a march
// that ran on to the receiver shadowed every sunlit crown. With
// `TRACED_ONCE`, or a receiver outside the box, the first decision is the
// crown's only one.
fn traced_march(slot: u32, level: u32, origin: vec3<f32>, toward: vec3<f32>, skip: f32, xi: vec2<f32>, ray: ptr<function, TracedRay>) {
    var range = impostor_box_range(origin, toward);
    // The whole box lies towards the sun: the ray crosses all the depth the
    // view's coverage was taken over.
    let once = TRACED_ONCE || range.x > skip;
    range.x = max(range.x, skip);
    if !(range.x < range.y) {
        return;
    }
    (*ray).entered += 1u;
    let blend = impostor_view_blend(impostor.mapping, impostor.grid, toward);
    let cell = blend.cells[impostor_view_drawn(blend, xi.x)];
    let frame = impostor_frame(level, cell, origin + toward * range.y, -toward);
    let length_ = range.y - range.x;
    let span = abs(frame.step.z) * length_;
    let steps = clamp(u32(ceil(span / (0.8 * TRACED_LAYER))), 6u, TRACED_MAX_STEPS);
    let dt = length_ / f32(steps);
    var previous = 0.0;
    var inside = false;
    var next_layer = -1e9;
    var layer = 0.0;
    for (var i = 0u; i <= steps; i++) {
        (*ray).steps += 1u;
        let t = dt * f32(i);
        let s = frame.start + frame.step * t;
        let at = traced_solid(slot, frame, s);
        let solid = at.y > 0.5;
        var coverage = -1.0;
        if inside && solid && s.z <= next_layer {
            // Another layer of leaves deeper in the crown.
            coverage = at.x;
            next_layer = s.z - TRACED_LAYER;
        } else if inside || i == 0u {
            if solid && i == 0u {
                next_layer = s.z - TRACED_LAYER;
                if once {
                    coverage = at.x;
                }
            }
            inside = solid;
            previous = t;
        } else if solid {
            var low = previous;
            var high = t;
            for (var k = 0u; k < TRACED_REFINE_STEPS; k++) {
                let mid = 0.5 * (low + high);
                if traced_solid(slot, frame, frame.start + frame.step * mid).y > 0.5 {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            let c = frame.start + frame.step * high;
            coverage = traced_solid(slot, frame, c).x;
            inside = true;
            next_layer = c.z - TRACED_LAYER;
            previous = t;
        } else {
            previous = t;
        }
        if coverage >= 0.0 {
            // The first decision keeps clear of empty and solid texels.
            if layer == 0.0 {
                coverage = (coverage - 0.03) / 0.94;
            }
            (*ray).mask |= traced_stopped(coverage, xi.y + layer * 0.6180339887);
            layer += 1.0;
            if once || (*ray).mask == TRACED_ALL {
                return;
            }
        }
    }
}

// The ray from frame-space `point` towards the sun against one instance of
// `slot`. `footprint` is the receiving pixel's size (m); `seed` draws the view
// and the thresholds, per instance whatever order they are visited in.
fn traced_instance(index: u32, slot: u32, point: vec3<f32>, footprint: f32, seed: vec3<u32>, ray: ptr<function, TracedRay>) {
    let inst = instances[index];
    impostor = traced_descs[slot];
    let local = impostor_local(inst, point, 1.0);
    let along = impostor_local(inst, traced_frame.toward.xyz, 0.0);
    traced_local(slot, local, along, footprint, impostor_random(vec4<u32>(seed, inst.object_row)), ray);
}

// [`traced_instance`] of a placed caster (`MESH_TRACED_PLACED`): its own placement, its index in the list for
// its draws.
fn traced_placed(tree: TracedTree, index: u32, point: vec3<f32>, footprint: f32, seed: vec3<u32>, ray: ptr<function, TracedRay>) {
    impostor = traced_descs[tree.slot];
    let home = mesh_traced_home(tree);
    let local = home * (point - tree.origin);
    let along = home * traced_frame.toward.xyz;
    traced_local(tree.slot, local, along, footprint, impostor_random(vec4<u32>(seed, index ^ 0x80000000u)), ray);
}

// The ray towards the sun from `local` (mesh space) along `along` (the sun's direction in mesh space, its length
// the mesh units a metre) against the impostor of `slot`, already in `impostor`.
fn traced_local(slot: u32, local: vec3<f32>, along: vec3<f32>, footprint: f32, xi: vec4<f32>, ray: ptr<function, TracedRay>) {
    let scale = length(along);
    // One level finer than the footprint: a crisper dapple.
    let level = impostor_level(0.5 * footprint * scale);
    // The ray leaves the receiver by 5 cm and a quarter pixel (in metres,
    // `footprint`), and a texel of the level marched (mesh units).
    let texel = 2.0 * impostor.radius / f32(impostor.square) * f32(1u << level);
    // One decision a crown needs no such room: the receivers' start offsets
    // keep a leaf off itself, and leaving out the leaves just above a receiver
    // gave a crown more sun than rays do.
    let skip = select((0.05 + 0.25 * footprint) * scale + texel, 0.0, TRACED_ONCE);
    traced_march(slot, level, local, along / scale, skip, xi.xy, ray);
}

// The grid's cell the sun line through `point` crosses: where its casters
// start in the reference list and how many there are (none outside the window
// or without a grid).
fn traced_cell_of(point: vec3<f32>) -> TracedCell {
    if traced_frame.toward.w < 0.5 {
        return TracedCell(0u, 0u);
    }
    let side = u32(traced_frame.window.z);
    let at = vec2<f32>(dot(point, traced_frame.u.xyz), dot(point, traced_frame.v.xyz));
    let cell = floor((at - traced_frame.window.xy) / traced_frame.u.w);
    if any(cell < vec2<f32>(0.0)) || any(cell >= vec2<f32>(f32(side))) {
        return TracedCell(0u, 0u);
    }
    let held = traced_cells[u32(cell.y) * side + u32(cell.x)];
    let capacity = u32(traced_frame.window.w);
    return TracedCell(held.offset, min(held.count, capacity - min(held.offset, capacity)));
}

// Whether the sun line through `point` can meet `tree` on the sun's side of it.
fn traced_covers(tree: TracedTree, point: vec3<f32>) -> bool {
    let off = vec2<f32>(dot(tree.center - point, traced_frame.u.xyz), dot(tree.center - point, traced_frame.v.xyz));
    return dot(off, off) <= tree.radius * tree.radius
        && dot(tree.center, traced_frame.toward.xyz) + tree.radius >= dot(point, traced_frame.toward.xyz);
}

// The share of the sun the grid's casters let through to `point`, as the mask
// of stopped rays. `instances`: the instance rows' casters count (false for a
// receiver whose cascades keep them); placed casters always do (they cast into
// no face).
fn traced_lookup(point: vec3<f32>, footprint: f32, seed: vec3<u32>, instances: bool) -> TracedRay {
    var ray: TracedRay;
    let held = traced_cell_of(point);
    ray.references = held.count;
    let walked = min(held.count, TRACED_MAX_REFS);
    var i = 0u;
    for (; i < walked; i++) {
        if ray.steps >= TRACED_PIXEL_STEPS {
            break;
        }
        let tree = traced_trees[traced_refs[held.offset + i]];
        if !instances && tree.instance != MESH_TRACED_PLACED {
            continue;
        }
        if !traced_covers(tree, point) {
            continue;
        }
        if tree.instance == MESH_TRACED_PLACED {
            traced_placed(tree, traced_refs[held.offset + i], point, footprint, seed, &ray);
        } else {
            traced_instance(tree.instance, tree.slot, point, footprint, seed, &ray);
        }
        if ray.mask == TRACED_ALL {
            break;
        }
    }
    // Casters left unwalked, unless the ray is already stopped for every
    // threshold (nothing further can change it).
    ray.cut = select(0u, 1u, i < held.count && ray.mask != TRACED_ALL);
    return ray;
}
