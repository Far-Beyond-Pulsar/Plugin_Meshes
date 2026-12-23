//!use gi_common
//!use gi_sample
// The indirect light round a layer (`transparent.wgsl`'s `Surroundings`) from
// GI's probes, which hold the sky's light as far as it reaches a point and
// what the surfaces round it bounce, not the direct light `light_forward`
// adds. One read of the probes a covered fragment.
@group(0) @binding(18) var<uniform> frame_gi: GiFrame;
// One record's worth of words at least while GI runs; else a stand-in of one.
@group(0) @binding(19) var<storage, read> gi_probes: array<u32>;

fn transparent_surroundings(from_camera: vec3<f32>, n: vec3<f32>, ambient: vec3<f32>) -> Surroundings {
    let open = surface_ambient(from_camera, n, ambient, true);
    if globals.bounced_light == 0u || arrayLength(&gi_probes) < GI_PROBE_WORDS {
        return transparent_open_sky(open);
    }
    let probes = gi_irradiance_filled(from_camera, n);
    if probes.a <= 0.0 { return transparent_open_sky(open); }
    // Beyond the probes' grids, and by the share their edge leaves: the sky.
    let light = mix(open, probes.rgb, probes.a);
    return Surroundings(
        light,
        clamp(light / max(open, vec3<f32>(1.0e-6)), vec3<f32>(0.0), vec3<f32>(1.0)),
        max(light - open, vec3<f32>(0.0)),
    );
}
