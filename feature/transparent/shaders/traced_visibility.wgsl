// `light_visibility` traced, for a graph that draws no shadow maps
// (`//!use light_visibility`, `helio_mesh_api::RayOccluders` at bind group 3;
// with `//!use light_rays` and `//!use mesh_ray_occlusion`): one ray toward
// the light's centre against the frame's meshes, tinted by the glass it
// crosses. The layers are resolved in the frame they are drawn in, with no
// history to average noise away, so the ray is the same every frame: its
// shadow is sharp.
fn light_visibility(light: GpuLight, world_pos: vec3<f32>, N: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    if !light_traces_shadows(light) { return vec3<f32>(1.0); }
    let arrival = light_arrival(light, world_pos);
    let off = scene_surface_offset(world_pos, 0.0);
    let side = select(-N, N, dot(arrival.L, N) >= 0.0);
    let ray = light_shadow_ray(light, arrival, world_pos + side * off, 0.0, 2.0 * off);
    if ray.t_max <= 0.0 { return vec3<f32>(1.0); }
    let cull = mesh_ray_cull(ray);
    if cull.x == 0u { return vec3<f32>(1.0); }
    return mesh_ray_through(ray, helio_pcg(u32(frag_xy.x) ^ helio_pcg(u32(frag_xy.y))), cull).through;
}

// Rays toward local lights a fragment traces at most
// (`TransparencySettings::shadow_rays`).
fn light_visibility_samples() -> u32 {
    return globals.shadow_rays;
}
