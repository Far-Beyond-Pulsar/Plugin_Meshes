//!use mesh_emitter_math
// The emissive meshes' inline evaluation (`//!use frame_light_evaluate`):
// evaluates any emitter triangle in a consumer compute kernel using its
// triangle's mean emission (`tri_records[record_base + t].power / area`).
// Batch consumers (`light_samples::sample`) additionally run `EmitterResolvePass`
// afterwards to replace mean emission with exact textured surface emission.

fn emitters_draw(q: LightQuery, light: u32) -> LightDraw {
    let e = light_id_local(light);
    let p = placed(e);
    if !p.found { return light_draw_none(); }
    let c = light_bottom_choose(q, p.tree, p.x);
    if !c.found || c.record >= p.shape.triangles || !(c.probability > 0.0) {
        return light_draw_none();
    }
    let t = c.record;
    let bottom = c.probability;
    let tri = frame_triangle(p, t);
    let u = light_query_position_uniforms(q);
    var drawn_b: vec3<f32>;
    if by_solid_angle(triangle_solid_angle(tri, q.position)) {
        let drawn_point = spherical_triangle_draw(tri, q.position, u);
        if !drawn_point.found { return light_draw_none(); }
        drawn_b = drawn_point.b;
    } else {
        let s = sqrt(u.x);
        drawn_b = vec3<f32>(1.0 - s, s * (1.0 - u.y), s * u.y);
    }
    let word = emitter_point_word(t, drawn_b, p.shape.triangles);
    let b = emitter_point_of(word, p.shape.triangles).b;
    let y = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    let gap = y - q.position;
    let d = length(gap);
    let cos_l = emitting_cosine(tri, p.two_sided, -gap / max(d, 1e-30));
    if !(d > 0.0) || !(cos_l > 0.0) || !(tri.area > 0.0) || !light_query_faces(q, gap / d) {
        return light_draw_none();
    }
    let L = gap / d;
    let density = point_density(tri, q.position, d, cos_l);
    let emission = emitter_mean_emission(tri_records[p.tree.record_base + t], p, tri);
    if !any(emission > vec3<f32>(0.0)) { return light_draw_none(); }
    return LightDraw(emission / (density * bottom), d, L, density * bottom, word, false);
}

fn emitters_at(q: LightQuery, light: u32, point: u32) -> LightDraw {
    let e = light_id_local(light);
    let p = placed(e);
    if !p.found { return light_draw_none(); }
    let ep = emitter_point_of(point, p.shape.triangles);
    let t = ep.t;
    if t >= p.shape.triangles { return light_draw_none(); }
    let tri = frame_triangle(p, t);
    let b = ep.b;
    let y = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    let gap = y - q.position;
    let d = length(gap);
    let cos_l = emitting_cosine(tri, p.two_sided, -gap / max(d, 1e-30));
    if !(d > 0.0) || !(cos_l > 0.0) || !(tri.area > 0.0) || !light_query_faces(q, gap / d) {
        return light_draw_none();
    }
    let L = gap / d;
    let density = point_density(tri, q.position, d, cos_l);
    let bottom = light_bottom_probability(q, p.tree, p.x, t);
    let emission = emitter_mean_emission(tri_records[p.tree.record_base + t], p, tri);
    return LightDraw(emission * (cos_l / (d * d)), d, L, density * bottom, point, false);
}

fn emitters_density(q: LightQuery, light: u32, point: u32) -> f32 {
    let e = light_id_local(light);
    let p = placed(e);
    if !p.found { return 0.0; }
    let ep = emitter_point_of(point, p.shape.triangles);
    let t = ep.t;
    if t >= p.shape.triangles { return 0.0; }
    let tri = frame_triangle(p, t);
    let b = ep.b;
    let y = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    let gap = y - q.position;
    let d = length(gap);
    let cos_l = emitting_cosine(tri, p.two_sided, -gap / max(d, 1e-30));
    if !(d > 0.0) || !(cos_l > 0.0) || !(tri.area > 0.0) { return 0.0; }
    let bottom = light_bottom_probability(q, p.tree, p.x, t);
    return bottom * point_density(tri, q.position, d, cos_l);
}
