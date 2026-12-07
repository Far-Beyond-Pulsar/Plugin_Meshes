// A batch of rays traced against one atlas: the march outside any frame, for
// checking it against the CPU reference and for timing it.

struct BatchRay {
    origin: vec3<f32>,
    level: u32,
    direction: vec3<f32>,
    pad: u32,
    xi: vec4<f32>,
};

struct BatchHit {
    albedo: vec3<f32>,
    t: f32,
    normal: vec3<f32>,
    // 1 when the ray hit.
    hit: u32,
    // Occlusion, roughness, metallic, transmission.
    surface: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> rays: array<BatchRay>;
@group(0) @binding(1) var<storage, read_write> hits: array<BatchHit>;

@compute @workgroup_size(64)
fn cs_trace(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.y * groups.x * 64u + id.x;
    if index >= arrayLength(&rays) {
        return;
    }
    let ray = rays[index];
    let h = impostor_trace(ray.level, ray.origin, ray.direction, ray.xi);
    hits[index] = BatchHit(h.albedo, h.t, h.normal, u32(h.hit), vec4<f32>(h.occlusion, h.roughness, h.metallic, h.transmission));
}
