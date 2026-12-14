// Colours the impostors' debug views share.

// Blue, cyan, green, yellow, red over 0..1 (the legend of the heat views).
fn impostor_heat(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 4.0;
    if x < 1.0 { return mix(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0), x); }
    if x < 2.0 { return mix(vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), x - 1.0); }
    if x < 3.0 { return mix(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.0), x - 2.0); }
    return mix(vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), x - 3.0);
}

// A colour told apart from its neighbours' by `id`.
fn impostor_hash_colour(id: u32) -> vec3<f32> {
    var h = (id + 1u) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h ^= h >> 16u;
    return vec3<f32>(0.15) + 0.85 * vec3<f32>(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0;
}
