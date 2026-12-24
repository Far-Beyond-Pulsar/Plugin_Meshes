// Casters whose sun shadow their proxy's owner traces per pixel instead of
// casting into the sun's faces (helio-mesh-api `TRACED_SHADOWS_SNIPPET`,
// `//!use mesh_traced_shadows`; with `mesh_draw_rows` and
// `mesh_representation_rows`). The tracer's grid and the shadow caster cull
// both ask `mesh_traced_caster`, so every such caster is in exactly one.

// `helio_mesh_api::TRACED_SLOTS`: proxy slots the tracer can bind.
const MESH_TRACED_SLOTS: u32 = 128u;
// `helio_mesh_api::TRACED_MAX_RADIUS`: larger casters stay in the faces.
const MESH_TRACED_MAX_RADIUS: f32 = 64.0;

// The first 16 bytes of the buffer `ShadowProxyDrawer::traced_sun` returns:
// xyz toward the sun the casters are traced against, w 1 while they are.
struct MeshTracedSun {
    toward: vec4<f32>,
    // x: the first of the sun's cascades the traced casters are left out of.
    // Nearer cascades keep every caster, so the ground near the eye gets the
    // sun flecks of the leaves' own gaps, and the tracer leaves the receivers
    // that read them alone (`impostors.traced_shadow_first_cascade`).
    // y: the sun's light-list row + 1 (0 = none).
    cascades: vec4<u32>,
}

// The tracer's grid as its builder and a `helio_mesh_api::TracedCasterSource` share it: the frame it is built
// for (`traced_frame`), its build counters, its cells and its casters (`helio_mesh_api::TracedTree`).

// `helio_mesh_api::TRACED_GRID_SPAN`: most cells along a side one caster may cover.
const MESH_TRACED_GRID_SPAN: u32 = 32u;
// The build counters' word a source counts its casters in (`helio_mesh_api::TRACED_COUNT_TREES`).
const MESH_TRACED_COUNT_TREES: u32 = 2u;
// The builder's dispatch words (`helio_mesh_api::TracedGather::dispatches`): word 0 is not 0 on a frame that
// builds the grid, the only frames a source lists its casters on.
const MESH_TRACED_DISPATCH_WORDS: u32 = 12u;
// `TracedTree::instance` of a caster with no instance row: placed by its own `origin` and `home`
// (`helio_mesh_api::TRACED_PLACED`).
const MESH_TRACED_PLACED: u32 = 0xffffffffu;

struct TracedFrame {
    // xyz towards the sun, w 1 while a grid is built for it (`MeshTracedSun`).
    toward: vec4<f32>,
    // x: the first cascade the traced casters leave (`MeshTracedSun`).
    cascades: vec4<u32>,
    // xyz the grid's first axis in the plane across the sun, w a cell (m).
    u: vec4<f32>,
    // xyz its second axis.
    v: vec4<f32>,
    // xy the window's lower corner in that plane, z cells along a side, w the references the list holds.
    window: vec4<f32>,
    // What the grid was built from.
    key: vec4<u32>,
}

// A caster in the grid (`helio_mesh_api::TracedTree`, 64 bytes): its box's sphere in frame space, and where it
// lies. An instance row's caster (`instance` its row) is placed by the row; a placed one (`MESH_TRACED_PLACED`)
// by its own fields: a frame-space point goes to mesh space by moving it from `origin` and applying the 3x3
// matrix `home` and `size` hold (`mesh_traced_home`), which may turn, stretch and mirror.
struct TracedTree {
    center: vec3<f32>,
    radius: f32,
    instance: u32,
    slot: u32,
    // The cells its box covers: x | y << 16, both ends inside.
    lo: u32,
    hi: u32,
    origin: vec3<f32>,
    // The largest component of the matrix (a half float) | its last component, over that, as a snorm16 << 16.
    size: u32,
    // Its first eight components, column by column, over the largest: snorm16 pairs.
    home: vec4<u32>,
}

// A placed caster: its box's sphere, its proxy slot, the cells it covers (`mesh_traced_cells`), and the matrix
// `home` that takes an offset from `origin` in frame space to mesh space.
fn mesh_traced_placed(sphere: vec4<f32>, slot: u32, cells: vec2<u32>, origin: vec3<f32>, home: mat3x3<f32>) -> TracedTree {
    let largest = max(max(abs(home[0]), abs(home[1])), abs(home[2]));
    // Rounded up, so that no component is over it as a half float.
    let half_float = pack2x16float(vec2<f32>(clamp(max(largest.x, max(largest.y, largest.z)) * 1.001, 1e-4, 65000.0), 0.0));
    let m = home * (1.0 / unpack2x16float(half_float).x);
    return TracedTree(sphere.xyz, sphere.w, MESH_TRACED_PLACED, slot, cells.x, cells.y, origin,
        half_float | (pack2x16snorm(vec2<f32>(0.0, m[2].z)) & 0xffff0000u),
        vec4<u32>(pack2x16snorm(m[0].xy), pack2x16snorm(vec2<f32>(m[0].z, m[1].x)), pack2x16snorm(m[1].yz), pack2x16snorm(m[2].xy)));
}

// The matrix a placed caster holds (frame to mesh space).
fn mesh_traced_home(tree: TracedTree) -> mat3x3<f32> {
    let a = unpack2x16snorm(tree.home.x);
    let b = unpack2x16snorm(tree.home.y);
    let c = unpack2x16snorm(tree.home.z);
    let d = unpack2x16snorm(tree.home.w);
    return mat3x3<f32>(vec3<f32>(a, b.x), vec3<f32>(b.y, c), vec3<f32>(d, unpack2x16snorm(tree.size).y))
        * unpack2x16float(tree.size).x;
}

// The cells (x | y << 16 of the first and of the last, both inside) a box covers whose extent across the sun
// runs from `lowest` to `highest` (the plane's coordinates, `traced_frame.u` and `.v`); `vec2(1, 0)` (last
// before first) when it misses the window. At most `MESH_TRACED_GRID_SPAN` cells a side.
fn mesh_traced_cells(frame: TracedFrame, lowest: vec2<f32>, highest: vec2<f32>) -> vec2<u32> {
    let side = frame.window.z;
    let lo = floor((lowest - frame.window.xy) / frame.u.w);
    let hi = floor((highest - frame.window.xy) / frame.u.w);
    if any(hi < vec2<f32>(0.0)) || any(lo >= vec2<f32>(side)) {
        return vec2<u32>(1u, 0u);
    }
    let first = vec2<u32>(max(lo, vec2<f32>(0.0)));
    let last = min(vec2<u32>(min(hi, vec2<f32>(side - 1.0))), first + vec2<u32>(MESH_TRACED_GRID_SPAN - 1u));
    return vec2<u32>(first.x | (first.y << 16u), last.x | (last.y << 16u));
}

// `bits` the instance's representation row, `radius` of its bounding sphere in
// frame space, `texels` its proxy slot's (0: nothing resident).
fn mesh_traced_caster(flags: u32, bits: u32, radius: f32, texels: u32) -> bool {
    return (flags & INSTANCE_FLAG_IMPOSTOR_READY) != 0u
        && (flags & INSTANCE_FLAG_MOVABLE) == 0u
        && instance_coordinate_space(flags) == 0u
        && (bits & REPRESENTATION_IMPOSTOR) != 0u
        && (bits >> REPRESENTATION_SLOT_SHIFT) < MESH_TRACED_SLOTS
        && texels != 0u
        && radius <= MESH_TRACED_MAX_RADIUS;
}
