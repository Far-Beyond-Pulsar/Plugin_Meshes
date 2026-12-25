//!use helio_prelude
// The meshes' cut-out test for a ray query's candidate
// (`helio_mesh_api::RAY_CUT_OUT_SNIPPET`, `//!use mesh_ray_cut_out`, with
// `//!use mesh_ray_rows`, `//!use mesh_ray_surface` and the materials'
// cut-out alpha `helio_mats::vg_alpha` spliced in front): whether an
// alpha-tested triangle (`RAY_INSTANCE_MASKED`, non-opaque in its BLAS) is
// there at the candidate. Every reader that queries the frame's TLAS and must
// see leaves, fences and decals as the raster cuts them (the meshes' tracer,
// the sun's rays) tests its cut-out candidates with this one function. The
// reader declares `mesh_ray_surface`'s storage under its names (`instances`
// and the pools).

// Cut-out candidates a ray tests at their hit at most (the cost bound in dense
// canopies); of any further one it takes the material's mean coverage
// (`cut_out_mean`): a leaf card is mostly holes, so a ray that crossed many has
// not met a surface by that.
const MAX_CUT_OUTS: u32 = 16u;

// A hit's row of `instances`: its instance's first row (custom data) plus its
// segment (a BLAS holds a mesh's sections as segments, one row each).
fn ray_row(c: RayIntersection) -> u32 {
    return c.instance_custom_data + c.geometry_index;
}

// Whether row `i` is a cut-out.
fn is_cut_out(i: u32) -> bool {
    return i < arrayLength(&instances) && (instances[i].flags & RAY_INSTANCE_MASKED) != 0u;
}

// Whether the cut-out candidate `c`, met along unit `dir` by a ray whose
// footprint there is `width` across, is its surface: its material's alpha
// at the hit (uv0 by the barycentrics) passes the material's cutoff, as the
// raster's alpha test (`helio_mats::vg_alpha`). The alpha is sampled at the
// mip whose texels match the footprint on the triangle (ray cones). Past
// the finest mip a texel averages many, so the test turns stochastic there
// (alpha against a uniform threshold drawn from `seed`): a canopy then
// stops rays in proportion to its coverage at any distance, where a fixed
// cutoff would let its thin leaves vanish as their mips fall below it. A
// single-sided cut-out is not there from behind (the raster culls it).
fn cut_out_surface(c: RayIntersection, dir: vec3<f32>, width: f32, seed: u32) -> bool {
    return cut_out_test(c, dir, width, seed, false);
}

// The same test for a shadow ray: a cut-out casts from both sides (a
// single-sided card culled from the camera still shadows, as a shadow map's
// caster and a path tracer's do; a sun ray from the ground meets grass and
// leaf cards from behind).
fn cut_out_shadow(c: RayIntersection, dir: vec3<f32>, width: f32, seed: u32) -> bool {
    return cut_out_test(c, dir, width, seed, true);
}

// The share of row `i`'s material that is there, on average: its alpha at the
// coarsest mip. One material read and one texel, no triangle. Of plants' cards
// their pictures' mean.
fn cut_out_mean(i: u32) -> f32 {
    if (instances[i].flags & RAY_INSTANCE_CARD) != 0u { return plant_card_mean(instances[i]); }
    return saturate(vga_alpha_level(vga_load(instances[i].material), vec2<f32>(0.5), 16.0));
}

// Candidate `c`'s own draw in [0, 1), from the ray's `seed`.
fn cut_out_draw(c: RayIntersection, seed: u32) -> f32 {
    return (f32(helio_pcg(seed ^ (c.primitive_index * 0x9e3779b9u) ^ (c.instance_index * 0x85ebca6bu)) >> 8u) + 0.5) / 16777216.0;
}

fn cut_out_test(c: RayIntersection, dir: vec3<f32>, width: f32, seed: u32, both_sides: bool) -> bool {
    let instance = instances[ray_row(c)];
    let t = ray_triangle(instance, c.primitive_index);
    let o = t.corners;
    let uv = t.uv;
    let b = vec3<f32>(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics);
    if !both_sides && (instance.flags & RAY_INSTANCE_TWO_SIDED) == 0u {
        // Its outside in object space, against the ray there.
        let outside = ray_triangle_outside(t, b);
        if dot(outside, c.world_to_object * vec4<f32>(dir, 0.0)) > 0.0 { return false; }
    }
    let u = cut_out_draw(c, seed);
    if (instance.flags & RAY_INSTANCE_CARD) != 0u {
        // Its groups are placed at scale 1 (`plant_scene.rs`): object units are metres.
        let texel = plant_card_texel(instance, c.primitive_index, uv[0] * b.x + uv[1] * b.y + uv[2] * b.z, plant_card_metres(t, 1.0), width);
        // The texel's coverage is a share at every level, the finest too.
        return texel != 0u && plant_card_coverage(texel) > u;
    }
    let a = vga_load(instance.material);
    // Twice the triangle's world area and twice its uv area.
    let w = c.object_to_world;
    let face = cross(w * vec4<f32>(o[1] - o[0], 0.0), w * vec4<f32>(o[2] - o[0], 0.0));
    let area = length(face);
    let du = uv[1] - uv[0];
    let dv = uv[2] - uv[0];
    let uv_area = abs(du.x * dv.y - du.y * dv.x);
    // The footprint on the triangle: wider the more it slants.
    let slant = max(abs(dot(face, dir)) / max(area, 1e-30), 0.05);
    let footprint = max(width * width / slant, 1e-12);
    let lod = vga_lod_for_area(a, uv_area, area / footprint);
    let alpha = vga_alpha_level(a, uv[0] * b.x + uv[1] * b.y + uv[2] * b.z, lod);
    return alpha > 0.001 && alpha >= mix(a.cutoff, u, saturate(lod));
}
