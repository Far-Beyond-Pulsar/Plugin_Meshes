//!use frame_ray_stream
//!use mesh_ray_rows

// The meshes' hits of a stream as the points of their material evaluation
// (`helio_mats::compute`): each hit on a mesh names its section row's
// program (`RayInstance::program`).

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> hits: array<SceneHit>;
@group(0) @binding(2) var<storage, read> instances: array<RayInstance>;
// x: the tracer's id.
@group(0) @binding(3) var<uniform> hit_frame: vec4<u32>;

fn material_point_count() -> u32 {
    return min(header.count, arrayLength(&hits));
}

fn material_point_program(i: u32) -> u32 {
    let hit = hits[i];
    if hit.t <= 0.0 || scene_hit_tracer(hit) != hit_frame.x {
        return MATERIAL_POINT_NONE;
    }
    let row = scene_hit_payload(hit);
    if row >= arrayLength(&instances) {
        return 0u;
    }
    return instances[row].program;
}
