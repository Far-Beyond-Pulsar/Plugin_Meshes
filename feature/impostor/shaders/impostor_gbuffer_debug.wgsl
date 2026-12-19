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
override STAT_COARSE_LOOKUPS: u32 = 0u;
override STAT_COARSE_DISMISSED: u32 = 0u;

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
    @location(0) local: vec3<f32>,
    @location(1) @interpolate(flat) instance: u32,
    // The instance's place in the frame's list: the order it is drawn in.
    @location(2) @interpolate(flat) order: u32,
}

@vertex
fn vs_debug(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> DebugVertexOutput {
    let base = impostor_vertex(vertex, slot);
    return DebugVertexOutput(base.clip, base.local, base.instance, slot);
}

// The far rectangle with the debug outputs: the drawer's far bands, counted like the near ones.
@vertex
fn vs_debug_far(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> DebugVertexOutput {
    let base = impostor_far_vertex(vertex, slot);
    return DebugVertexOutput(base.clip, base.local, base.instance, slot);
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
    let base = VertexOutput(in.clip, in.local, in.instance);
    if impostor_dissolved(base) {
        discard;
    }
    let pixel = impostor_pixel(base);
    // One fragment in sixteen (one in each 4x4 block of the screen) is counted,
    // for sixteen: three global atomics per fragment cost 5.7 ms on the
    // forest, from every fragment adding to one address.
    let counted = ((u32(in.clip.x) | u32(in.clip.y)) & 3u) == 0u;
    if counted {
        atomicAdd(&stats[STAT_FRAGMENTS], 16u);
        atomicAdd(&stats[STAT_MARCH_STEPS], pixel.hit.steps * 16u);
        // With the skip grids: the cells looked up, and the fragments they
        // dismissed whole (a march that read no atlas sample).
        if pixel.hit.lookups != 0u {
            atomicAdd(&stats[STAT_COARSE_LOOKUPS], pixel.hit.lookups * 16u);
            if pixel.hit.steps == 0u {
                atomicAdd(&stats[STAT_COARSE_DISMISSED], 16u);
            }
        }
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
