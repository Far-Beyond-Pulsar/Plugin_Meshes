// The indirect light round a layer (`transparent.wgsl`'s `Surroundings`) with
// the setting off, or on a device whose fragment stage has no room for the
// probes: the open sky.
fn transparent_surroundings(
    from_camera: vec3<f32>, n: vec3<f32>, ambient: vec3<f32>, uv: vec2<f32>, glass: bool,
) -> Surroundings {
    return transparent_open_sky(surface_ambient(from_camera, n, ambient, true));
}
