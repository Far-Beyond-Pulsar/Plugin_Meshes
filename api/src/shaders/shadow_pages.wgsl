// The pages of a shadow face a sphere can touch (helio-mesh-api
// `SHADOW_PAGES_SNIPPET`, `//!use mesh_shadow_pages`): what a moved caster
// dirties of a face's dynamic layer, and which casters the redraw of those
// pages needs, are the same question.
/// Pages along a face's side, a bit each in a face's two words.
const PAGE_GRID: u32 = 8u;
const ALL_PAGES: vec2u = vec2u(0xffffffffu, 0xffffffffu);

/// The NDC interval of `v / w` for `v` in [vlo, vhi] and `w` in [wlo, whi],
/// `wlo > 0`.
fn ratio_range(vlo: f32, vhi: f32, wlo: f32, whi: f32) -> vec2f {
    let lo = select(vlo / wlo, vlo / whi, vlo >= 0.0);
    let hi = select(vhi / whi, vhi / wlo, vhi >= 0.0);
    return vec2f(lo, hi);
}

/// Conservative page mask of the world-space sphere (`center`, `radius`) in
/// the clip space `m`. The sphere's clip-space extent is bounded by the
/// radius times the length of each row of `m`, so the NDC rectangle always
/// contains it. A sphere that may reach the camera plane covers everything.
fn sphere_pages(m: mat4x4f, center: vec3f, radius: f32) -> vec2u {
    let c = m * vec4f(center, 1.0);
    let row0 = vec3f(m[0][0], m[1][0], m[2][0]);
    let row1 = vec3f(m[0][1], m[1][1], m[2][1]);
    let row3 = vec3f(m[0][3], m[1][3], m[2][3]);
    let ew = radius * length(row3);
    let wlo = c.w - ew;
    if !(wlo > 1e-4) { return ALL_PAGES; }
    let whi = c.w + ew;
    let ex = radius * length(row0);
    let ey = radius * length(row1);
    let xr = ratio_range(c.x - ex, c.x + ex, wlo, whi);
    let yr = ratio_range(c.y - ey, c.y + ey, wlo, whi);
    // Pad by a fraction of a page for rounding at the edges.
    let pad = 0.01;
    if xr.y < -1.0 - pad || xr.x > 1.0 + pad || yr.y < -1.0 - pad || yr.x > 1.0 + pad {
        return vec2u(0u);
    }
    let g = f32(PAGE_GRID);
    let x0 = u32(clamp(floor((xr.x - pad) * 0.5 * g + 0.5 * g), 0.0, g - 1.0));
    let x1 = u32(clamp(floor((xr.y + pad) * 0.5 * g + 0.5 * g), 0.0, g - 1.0));
    let y0 = u32(clamp(floor((yr.x - pad) * 0.5 * g + 0.5 * g), 0.0, g - 1.0));
    let y1 = u32(clamp(floor((yr.y + pad) * 0.5 * g + 0.5 * g), 0.0, g - 1.0));
    let cols = ((1u << (x1 - x0 + 1u)) - 1u) << x0;
    var lo = 0u;
    var hi = 0u;
    for (var j = y0; j <= y1; j++) {
        if j < 4u { lo |= cols << (j * 8u); } else { hi |= cols << ((j - 4u) * 8u); }
    }
    return vec2u(lo, hi);
}
