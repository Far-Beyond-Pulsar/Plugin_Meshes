//!use mesh_representation_debug

// The impostor drawer's second program, built only when something asks: the
// same march (`impostor_gbuffer.wgsl`, before this file) that also counts its
// work into the frame statistics, and in the views the drawer paints writes
// their colour into the G-buffer albedo.

struct DrawDebug {
    // The debug view painted, `VIEW_*`; any other value paints none.
    view: u32,
    // The impostor switch in pixels.
    switch_pixels: f32,
    // Instances the draw order view ramps over.
    instances: u32,
    _pad: u32,
}

@group(0) @binding(6) var<uniform> draw_debug: DrawDebug;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;

override STAT_FRAGMENTS: u32 = 0u;
override STAT_PIXELS: u32 = 0u;
override STAT_MARCH_STEPS: u32 = 0u;
// How counted fragments' rays ended (`IMPOSTOR_OUT_*`), by the plant's width
// on screen, and what their marches did.
override STAT_OUT_BOX: u32 = 0u;
override STAT_OUT_CONTENT: u32 = 0u;
override STAT_OUT_TILES: u32 = 0u;
override STAT_OUT_MARCH: u32 = 0u;
override STAT_OUT_HIT: u32 = 0u;
override STAT_WIDTH_SMALL: u32 = 0u;
override STAT_WIDTH_MEDIUM: u32 = 0u;
override STAT_WIDTH_LARGE: u32 = 0u;
override STAT_OTHER_VIEWS: u32 = 0u;
override STAT_REFUSED: u32 = 0u;

// Adds one counted fragment's outcome and work (times sixteen).
fn impostor_count(base: VertexOutput, pixel: ImpostorPixel) {
    let hit = pixel.hit;
    atomicAdd(&stats[STAT_FRAGMENTS], 16u);
    atomicAdd(&stats[STAT_MARCH_STEPS], hit.steps * 16u);
    atomicAdd(&stats[STAT_OTHER_VIEWS], hit.other_steps * 16u);
    atomicAdd(&stats[STAT_REFUSED], hit.refused * 16u);
    var outcome = STAT_OUT_BOX;
    switch hit.outcome {
        case IMPOSTOR_OUT_CONTENT: {
            outcome = STAT_OUT_CONTENT;
        }
        case IMPOSTOR_OUT_TILES: {
            outcome = STAT_OUT_TILES;
        }
        case IMPOSTOR_OUT_MARCH: {
            outcome = STAT_OUT_MARCH;
        }
        case IMPOSTOR_OUT_HIT: {
            outcome = STAT_OUT_HIT;
        }
        default: {}
    }
    atomicAdd(&stats[outcome], 16u);
    // The plant's width in pixels, as `impostor_trace_ray` takes it.
    let inst = instances[base.instance];
    let ray = impostor_ray(inst, vec2<u32>(base.clip.xy), base.instance);
    let width = 2.0 * impostor.radius / max(ray.footprint, 1e-9);
    var bin = STAT_WIDTH_LARGE;
    if width < 8.0 {
        bin = STAT_WIDTH_SMALL;
    } else if width < 16.0 {
        bin = STAT_WIDTH_MEDIUM;
    }
    atomicAdd(&stats[bin], 16u);
}

// `helio_pass_impostor::views`.
const VIEW_ORDER: u32 = 148u;
const VIEW_CELL: u32 = 149u;
const VIEW_MIP: u32 = 150u;
const VIEW_ALBEDO: u32 = 151u;
const VIEW_NORMAL: u32 = 152u;
const VIEW_DEPTH: u32 = 153u;
const VIEW_COVERAGE: u32 = 154u;
const VIEW_OCCLUSION: u32 = 155u;
const VIEW_SURFACE: u32 = 156u;
const VIEW_TRANSMISSION: u32 = 157u;

struct DebugVertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) instance: u32,
    // The instance's place in the frame's list: the order it is drawn in.
    @location(1) @interpolate(flat) order: u32,
}

@vertex
fn vs_debug(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> DebugVertexOutput {
    let base = impostor_vertex(vertex, slot);
    return DebugVertexOutput(base.clip, base.instance, slot);
}

// The near hull's outline with the debug outputs.
@vertex
fn vs_debug_hull(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> DebugVertexOutput {
    let base = impostor_hull_vertex(vertex, slot);
    return DebugVertexOutput(base.clip, base.instance, slot);
}

// The far rectangle with the debug outputs: the drawer's far bands, counted like the near ones.
@vertex
fn vs_debug_far(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> DebugVertexOutput {
    let base = impostor_far_vertex(vertex, slot);
    return DebugVertexOutput(base.clip, base.instance, slot);
}

fn impostor_view_colour(base: VertexOutput, order: u32, pixel: ImpostorPixel) -> vec3<f32> {
    let hit = pixel.hit;
    let level = f32(pixel.level);
    switch draw_debug.view {
        case MESH_DEBUG_REPRESENTATION: {
            return MESH_COLOUR_IMPOSTOR;
        }
        case MESH_DEBUG_SWITCH_BAND: {
            let inst = instances[base.instance];
            let center = (coordinate_spaces[instance_coordinate_space(inst.flags)] * vec4<f32>(inst.bounds.xyz, 1.0)).xyz;
            return mesh_switch_band_colour(mesh_impostor_switch_ratio(cameras[0], inst.bounds.w,
                distance(center, cameras[0].position_near.xyz), globals.screen.y, draw_debug.switch_pixels));
        }
        case VIEW_ORDER: {
            return impostor_heat(f32(order) / f32(max(draw_debug.instances, 1u)));
        }
        case VIEW_CELL: {
            let last = f32(max(impostor.grid, 2u) - 1u);
            let checker = f32((hit.cell.x + hit.cell.y) & 1u);
            return vec3<f32>(f32(hit.cell.x) / last, f32(hit.cell.y) / last, checker);
        }
        case VIEW_MIP: {
            return impostor_heat(level / 6.0);
        }
        case VIEW_ALBEDO: {
            return hit.albedo;
        }
        case VIEW_NORMAL: {
            return hit.normal * 0.5 + 0.5;
        }
        case VIEW_DEPTH: {
            return vec3<f32>(textureSampleLevel(impostor_depth, impostor_sampler, hit.uv, level).r);
        }
        case VIEW_COVERAGE: {
            return vec3<f32>(textureSampleLevel(impostor_depth, impostor_sampler, hit.uv, level).g);
        }
        case VIEW_OCCLUSION: {
            return vec3<f32>(hit.occlusion);
        }
        case VIEW_SURFACE: {
            return textureSampleLevel(impostor_surface, impostor_sampler, hit.uv, impostor_surface_lod(level)).rgb;
        }
        default: {
            return vec3<f32>(hit.transmission);
        }
    }
}

@fragment
fn fs_debug(in: DebugVertexOutput) -> GBufferDepthOutput {
    let base = VertexOutput(in.clip, in.instance);
    if impostor_dissolved(base) {
        discard;
    }
    let pixel = impostor_pixel(base);
    // One fragment in sixteen (one in each 4x4 block of the screen) is counted,
    // for sixteen: three global atomics per fragment cost 5.7 ms on the
    // forest, from every fragment adding to one address.
    let counted = ((u32(in.clip.x) | u32(in.clip.y)) & 3u) == 0u;
    if counted {
        impostor_count(base, pixel);
    }
    if !pixel.hit.hit {
        discard;
    }
    if counted {
        atomicAdd(&stats[STAT_PIXELS], 16u);
    }
    var out = impostor_shade(base, pixel);
    let view = draw_debug.view;
    if view == MESH_DEBUG_REPRESENTATION || view == MESH_DEBUG_SWITCH_BAND
        || (view >= VIEW_ORDER && view <= VIEW_TRANSMISSION) {
        out.albedo = vec4<f32>(impostor_view_colour(base, in.order, pixel), 1.0);
    }
    return out;
}
