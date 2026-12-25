//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
//!use light_list
//!use shadow_atlas
//!use shadow_lookup
//!use coarse_sun_frame_row
// The coarse sun map (helio-light-api `coarse_sun`): over a square window of
// the plane across the sun round the eye, one sun line a texel, marched
// through the grid of the traced casters from below them: how much of it they
// stop, and how high. Built again only when the grid's key or the snapped
// window changes, decided here. Comes after `impostor_views.wgsl`,
// `impostor_proxy.wgsl` and `traced_core.wgsl`.

// The window moves by this many texels at a time.
const MAP_SNAP: f32 = 64.0;
// How far below the eye, along the sun, a line starts: under every caster.
const MAP_BELOW: f32 = 2048.0;
// The eye's height along the sun moves that start by this much at a time.
const MAP_BELOW_SNAP: f32 = 1024.0;

// Where the lines start, along the sun. In the build's key: a map built from
// far above the eye would have left out the casters now round it.
fn map_low() -> f32 {
    let height = dot(cameras[0].position_near.xyz, traced_frame.toward.xyz);
    return round(height / MAP_BELOW_SNAP) * MAP_BELOW_SNAP - MAP_BELOW;
}

struct MapParams {
    // Texels along a side (a multiple of 8).
    side: u32,
    // How many of the sun's nearest cascades keep every caster.
    kept_cascades: u32,
    // 1 while the traced casters are left out of the sun's faces.
    traced: u32,
    // Half the window's side (m).
    reach: f32,
}

@group(1) @binding(0) var<uniform> map_params: MapParams;
@group(1) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(1) @binding(2) var<storage, read> lights: array<GpuLight>;
@group(1) @binding(3) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(1) @binding(4) var<storage, read_write> coarse_sun_frame: CoarseSunFrame;
@group(1) @binding(5) var<storage, read_write> coarse_sun_map: array<vec2<f32>>;
// Words 0 to 6 and 8: what the map was built from; word 7: builds.
@group(1) @binding(6) var<storage, read_write> map_state: array<u32, 9>;
@group(1) @binding(7) var<storage, read_write> map_dispatch: array<u32, 3>;

@compute @workgroup_size(1)
fn decide() {
    map_dispatch[0] = 0u;
    map_dispatch[1] = 1u;
    map_dispatch[2] = 1u;
    let row = traced_frame.cascades.y;
    if map_params.traced == 0u || traced_frame.toward.w < 0.5 || row == 0u || row > arrayLength(&lights) {
        coarse_sun_frame.toward = vec4<f32>(0.0);
        return;
    }
    let shadow_index = lights[row - 1u].shadow_index;
    var maps_within = 0.0;
    if map_params.kept_cascades != 0u {
        let splits = shadow_csm_splits(shadow_index);
        maps_within = splits[min(map_params.kept_cascades, 4u) - 1u];
    }
    let side = map_params.side;
    let texel = 2.0 * map_params.reach / f32(side);
    let snap = MAP_SNAP * texel;
    let eye = cameras[0].position_near.xyz;
    let centre = round(vec2<f32>(dot(eye, traced_frame.u.xyz), dot(eye, traced_frame.v.xyz)) / snap) * snap;
    let lower = centre - vec2<f32>(map_params.reach);
    coarse_sun_frame.toward = traced_frame.toward;
    coarse_sun_frame.u = vec4<f32>(traced_frame.u.xyz, texel);
    coarse_sun_frame.v = vec4<f32>(traced_frame.v.xyz, 0.0);
    coarse_sun_frame.window = vec4<f32>(lower, f32(side), maps_within);
    coarse_sun_frame.sun = vec4<u32>(shadow_index, 0u, 0u, 0u);
    let window = bitcast<vec2<u32>>(lower);
    var key = array<u32, 7>(traced_frame.key.x, traced_frame.key.y, traced_frame.key.z, window.x, window.y, side, bitcast<u32>(map_params.reach));
    let low = bitcast<u32>(map_low());
    var same = map_state[8] == low;
    for (var i = 0u; i < 7u; i++) {
        same = same && map_state[i] == key[i];
    }
    if same {
        return;
    }
    for (var i = 0u; i < 7u; i++) {
        map_state[i] = key[i];
    }
    map_state[7] += 1u;
    map_state[8] = low;
    map_dispatch[0] = side / 8u;
    map_dispatch[1] = side / 8u;
}

// The sun line through `point` against every caster of its cell (placed ones
// too: they cast into no shadow map): x the highest caster that stops any of it
// (along the sun), y the share stopped.
fn traced_column(point: vec3<f32>, footprint: f32, seed: vec3<u32>) -> vec2<f32> {
    let held = traced_cell_of(point);
    var mask = 0u;
    var height = -1e30;
    var steps = 0u;
    let walked = min(held.count, TRACED_MAX_REFS);
    for (var i = 0u; i < walked; i++) {
        if steps >= TRACED_PIXEL_STEPS {
            break;
        }
        let index = traced_refs[held.offset + i];
        let tree = traced_trees[index];
        if !traced_covers(tree, point) {
            continue;
        }
        var one: TracedRay;
        if tree.instance == MESH_TRACED_PLACED {
            traced_placed(tree, index, point, footprint, seed, &one);
        } else {
            traced_instance(tree.instance, tree.slot, point, footprint, seed, &one);
        }
        steps += one.steps;
        if one.mask != 0u {
            mask |= one.mask;
            height = max(height, dot(tree.center, traced_frame.toward.xyz));
        }
    }
    return vec2<f32>(height, f32(countOneBits(mask)) / 16.0);
}

@compute @workgroup_size(8, 8)
fn build(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = map_params.side;
    if any(id.xy >= vec2<u32>(side)) { return; }
    let texel = coarse_sun_frame.u.w;
    let at = coarse_sun_frame.window.xy + (vec2<f32>(id.xy) + 0.5) * texel;
    let toward = traced_frame.toward.xyz;
    let point = traced_frame.u.xyz * at.x + traced_frame.v.xyz * at.y + toward * map_low();
    coarse_sun_map[id.y * side + id.x] = traced_column(point, texel, vec3<u32>(id.xy, 0u));
}
