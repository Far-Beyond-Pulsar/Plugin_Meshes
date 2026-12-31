// The indirect light round a layer (`transparent.wgsl`'s `Surroundings`) from
// GI's probes, which hold the sky's light as far as it reaches a point and
// what the surfaces round it bounce, not the direct light `light_forward`
// adds. Glass reads them at the fragment: a pane in a wall takes the side it
// faces. Every other layer (mist, smoke, a veil) takes the light grid's
// (`light_grid.wgsl`, composed ahead of this), four texture samples.
@group(0) @binding(18) var<uniform> frame_gi: GiFrame;
// One record's worth of words at least while GI runs; else a stand-in of one.
@group(0) @binding(19) var<storage, read> gi_probes: array<u32>;
@group(0) @binding(20) var light_grid: texture_3d<f32>;

// `gi_irradiance_filled` from the grid, its rgb multiplied by its a.
fn light_grid_irradiance(from_camera: vec3<f32>, n: vec3<f32>, uv: vec2<f32>) -> vec4<f32> {
    let ends = light_grid_ends();
    let depth = dot(from_camera, normalize(cameras[helio_view].forward_far.xyz));
    let cells = vec3<f32>(LIGHT_GRID);
    let slice = log(max(depth, ends.x) / ends.x) / log(ends.y / ends.x) * cells.z;
    // Half a cell in from each slab's ends: no sample mixes two harmonics.
    let across = clamp(uv, 0.5 / cells.xy, 1.0 - 0.5 / cells.xy);
    let z = clamp(slice, 0.5, cells.z - 0.5);
    let basis = gi_sh_basis(n);
    var sum = vec3<f32>(0.0);
    var held = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let at = vec3<f32>(across, (z + f32(k) * cells.z) / (4.0 * cells.z));
        let harmonic = textureSampleLevel(light_grid, sky_radiance_sampler, at, 0.0);
        sum += harmonic.rgb * basis[k];
        if k == 0u { held = harmonic.a; }
    }
    return vec4<f32>(max(sum, vec3<f32>(0.0)), held);
}

fn transparent_surroundings(
    from_camera: vec3<f32>, n: vec3<f32>, ambient: vec3<f32>, uv: vec2<f32>, glass: bool,
) -> Surroundings {
    let open = surface_ambient(from_camera, n, ambient, true);
    if globals.bounced_light == 0u || arrayLength(&gi_probes) < GI_PROBE_WORDS {
        return transparent_open_sky(open);
    }
    var probes: vec4<f32>;
    if helio_view != 0u {
        // Through a portal: the probes stand round the frame's own eye, in its
        // own world, and the light grid in its own view.
        if !helio_camera_sees_space(cameras[helio_view], 0u) { return transparent_open_sky(open); }
        let from_frame = from_camera + (cameras[helio_view].position_near.xyz - cameras[0].position_near.xyz);
        probes = gi_irradiance_filled(from_frame, n);
        probes = vec4<f32>(probes.rgb * probes.a, probes.a);
    } else if glass || globals.bounced_light == 1u {
        probes = gi_irradiance_filled(from_camera, n);
        probes = vec4<f32>(probes.rgb * probes.a, probes.a);
    } else {
        probes = light_grid_irradiance(from_camera, n, uv);
    }
    if probes.a <= 0.0 { return transparent_open_sky(open); }
    // Beyond the probes' grids, and by the share their edge leaves: the sky.
    let light = open * (1.0 - probes.a) + probes.rgb;
    return Surroundings(
        light,
        clamp(light / max(open, vec3<f32>(1.0e-6)), vec3<f32>(0.0), vec3<f32>(1.0)),
        max(light - open, vec3<f32>(0.0)),
    );
}
