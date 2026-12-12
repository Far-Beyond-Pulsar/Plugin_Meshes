//!use helio_prelude
//!use frame_surface
//!use frame_sky
//!use sky_table
//!use frame_indirect_occlusion

// The canopy's sky occlusion (`helio_pass_mesh_rays::canopy_sky`): the share of the sky a point under a
// forest sees through the crowns above it, and the light the crowns it sees instead send it, from the
// canopy cover grid (`helio_mesh_api::RAY_CANOPY_COVER`), into the frame's far occlusion
// (`helio_frame_api::lighting::indirect_occlusion::FAR`).
//
// The crowns are a gap model's: a ray leaving the ground at zenith angle z crosses on average
// `crowns / cos z` crowns (a layer of crowns of cover index `crowns` above the point; the web reference's
// `go_crossings` with its side index equal to its top one) and meets none with probability
// `exp(-crossings)` (its law 0, crowns placed at random); the sky the point sees is that gap fraction
// weighted by the cosine over the hemisphere, in four bands of equal weight (the reference's `far_forest`
// `sky`, the same bands). The crowns above a point are the cell's times how deep in the canopy the point
// is (all of them under its bottom, none at its top), interpolated over the four nearest cells.
//
// The two-stream model takes the crowns along the directions the point sees rather than its column
// (`canopy_view`): each band's paths are marched over the cover grid through the crown layer, so a point
// beside a forest is shaded only toward it, and a point in a clearing only by the trees low around it.
// Under an even canopy the two agree. The first model keeps the column.
//
// Two models of the light the crowns return (`params.model.x`):
//
// - The canopy's two-stream (1, the default). A crown is porous: a ray crossing it is intercepted with
//   probability `1 - exp(-L)` (L its leaf area along the ray's path through it, `leaf_scattering.w`;
//   the diffuse rate 1 a leaf area), so the gap model counts `crowns * (1 - exp(-L))` opaque crossings,
//   and leaves of no area hide nothing: the open sky exactly. The light the crowns return is what leaves
//   the bottom of the whole canopy over the point (leaf area index `crowns * L`) scattered, for the sky's
//   diffuse light and each sun's beam on its top: the canopy two-stream in its closed form for leaves of
//   scattering coefficient sigma = r + t (Goudriaan 1977; Spitters 1986; de Pury and Farquhar 1997):
//   extinction `k sqrt(1 - sigma)` for the beam and the scattered light it feeds, `k` 0.5 / cos sun for
//   spherically spread leaves and 0.78 for the sky's diffuse light, minus the canopy's reflectance
//   (`1 - exp(-2 rho_h k / (1 + k))`, rho_h = (1 - sqrt(1 - sigma)) / (1 + sqrt(1 - sigma))), minus
//   the uncollided share `exp(-k LAI)` (the sky's is the gaps', the sun's is the sun's own light). The
//   point sees that light where it sees crowns: `1 - V`.
// - Per crown (0, the first model): opaque crowns, each passing on `crown_transmittance` of the light on
//   its top. A crown with `t` crowns above it is reached by the sun through the gaps along the sun
//   (`exp(-t / cos sun)`) and by the sky through the gaps over it (`V(t)`). Along band b's directions the
//   first crown met from below lies at depth t with density `exp(-(c - t) / mu_b) / mu_b` (c the crowns
//   above the point, mu_b the band's cosine): so the light returned is, per band, the integral of that
//   density times the crown's light, in closed form (`canopy_first_crowns_lit`).
//
// Either way the sun and the sky at the canopy's top are the frame's sky (`sky_table_eval`, the suns of
// `sky_frame` through the air: `sky_transmittance_towards`), and the returned light comes from above: a
// surface facing n takes `(1 + n.y) / 2` of it (`canopy_return_facing`, the shading normal's).
//
// One draw over the frame, whole texels. A crown (an impostor texel: its occlusion is baked with the
// plant, and it is the canopy itself), a surface drawn through a remap (another space's canopy) and the
// sky are left unoccluded with nothing returned.

struct CanopySkyParams {
    size: vec2<u32>,
    // x: the return model (`CANOPY_RETURN_*`); y unused.
    model: vec2<u32>,
    // What one crown passes on of the light reaching its top (rgb, the per-crown model); w the share of
    // a ray one crown intercepts, `1 - exp(-L)` (the two-stream's).
    crown_transmittance: vec4<f32>,
    // The leaves' scattering coefficient r + t (rgb) and a crown's leaf area L (w).
    leaf_scattering: vec4<f32>,
}

const CANOPY_RETURN_CROWN: u32 = 0u;
const CANOPY_RETURN_TWO_STREAM: u32 = 1u;
// The extinction coefficient of spherically spread black leaves for the sky's diffuse light
// (de Pury and Farquhar 1997).
const CANOPY_DIFFUSE_EXTINCTION: f32 = 0.78;

@group(0) @binding(0) var<uniform> params: CanopySkyParams;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_extra: texture_2d<f32>;
@group(0) @binding(5) var gbuf_surface: texture_2d<f32>;
// vec4 0 = (origin x, origin z, cell, side in cells; 0: none); then side x side cells of
// (canopy bottom, canopy top, cover, crowns), frame-relative metres. One zero vec4 without a grid.
@group(0) @binding(6) var<storage, read> canopy_cover: array<vec4<f32>>;
// The frame's sky (`sky_table_eval` reads both by these names); zeros without a sky.
@group(0) @binding(7) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(8) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;

// Bands of the cosine-weighted hemisphere (each the same share of it).
const CANOPY_SKY_BANDS: u32 = 4u;

// The crowns above a point and where the canopy over it tops out.
struct CanopyAbove {
    // Crowns above the point (the crown cover index times how deep in the canopy it is).
    crowns: f32,
    // The canopy's top over the point (frame-relative metres; the point's own height without canopy).
    top: f32,
}

// The crowns above `p` (frame-relative): each of the four nearest cells' crowns times how deep in its
// canopy `p` lies, bilinear between the cells' centres. 0 without a grid or outside it.
fn canopy_above(p: vec3<f32>) -> CanopyAbove {
    var above = CanopyAbove(0.0, p.y);
    if arrayLength(&canopy_cover) < 2u { return above; }
    let head = canopy_cover[0];
    let side = i32(head.w);
    if side <= 0 || head.z <= 0.0 || arrayLength(&canopy_cover) < 1u + u32(side * side) { return above; }
    let c = (p.xz - head.xy) / head.z - vec2<f32>(0.5);
    let base = floor(c);
    let f = c - base;
    var top = 0.0;
    var weight = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let at = vec2<i32>(base) + o;
        if any(at < vec2<i32>(0)) || any(at >= vec2<i32>(side)) { continue; }
        let cell = canopy_cover[1 + at.y * side + at.x];
        if cell.w <= 0.0 { continue; }
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let deep = clamp((cell.y - p.y) / max(cell.y - cell.x, 1.0), 0.0, 1.0);
        above.crowns += w * cell.w * deep;
        top += w * max(cell.y, p.y);
        weight += w;
    }
    if weight > 0.0 { above.top = top / weight; }
    return above;
}

// Band i's cosine of the zenith angle at its middle.
fn canopy_band_cosine(i: u32) -> f32 {
    let u = (f32(i) + 0.5) / f32(CANOPY_SKY_BANDS);
    return sqrt(1.0 - u);
}

// The cosine-weighted share of the sky seen through `crowns` crowns above (1 with none).
fn canopy_sky_visibility(crowns: f32) -> f32 {
    if crowns <= 0.0 { return 1.0; }
    var sky = 0.0;
    for (var i = 0u; i < CANOPY_SKY_BANDS; i++) {
        sky += exp(-crowns / canopy_band_cosine(i));
    }
    return sky / f32(CANOPY_SKY_BANDS);
}

// Along directions of cosine `mu` from a point under `crowns` crowns, the share whose first crown met is
// lit through gaps of cosine `m` (a sun's, or a sky band's): the integral over the crown's depth t of
// `exp(-(crowns - t) / mu) / mu` (the first crown met lies at t) times `exp(-t / m)` (the light reaching
// it). `e_mu` and `e_m` are `exp(-crowns / mu)` and `exp(-crowns / m)`.
fn canopy_first_crowns_lit(crowns: f32, mu: f32, m: f32, e_mu: f32, e_m: f32) -> f32 {
    let d = 1.0 - mu / m;
    if abs(d) < 1e-3 {
        return crowns / mu * e_mu;
    }
    return (e_m - e_mu) / d;
}

// What the crowns over a point return to it, as irradiance / pi on a surface facing up, for `crowns`
// crowns above it, sky irradiance / pi `sky` on the canopy's top, and suns of irradiance / pi `suns[i]`
// on it (horizontal) from cosines `sun_cosines[i]` (at most four).
struct CanopyLight {
    // The cosine-weighted share of the sky seen through the crowns.
    visibility: f32,
    // The light the crowns seen instead return (irradiance / pi, facing up).
    returned: vec3<f32>,
}

fn canopy_light(crowns: f32, sky: vec3<f32>, suns: array<vec3<f32>, 4>, sun_cosines: vec4<f32>, crown: vec3<f32>) -> CanopyLight {
    if crowns <= 0.0 { return CanopyLight(1.0, vec3<f32>(0.0)); }
    var mu: array<f32, 4>;
    var e: array<f32, 4>;
    var visibility = 0.0;
    for (var i = 0u; i < CANOPY_SKY_BANDS; i++) {
        mu[i] = canopy_band_cosine(i);
        e[i] = exp(-crowns / mu[i]);
        visibility += e[i];
    }
    visibility /= f32(CANOPY_SKY_BANDS);
    // The sky's share reaching the crowns seen: each band b seen through, each band k lighting.
    var sky_lit = 0.0;
    for (var b = 0u; b < CANOPY_SKY_BANDS; b++) {
        for (var k = 0u; k < CANOPY_SKY_BANDS; k++) {
            sky_lit += canopy_first_crowns_lit(crowns, mu[b], mu[k], e[b], e[k]);
        }
    }
    var light = sky * (sky_lit / f32(CANOPY_SKY_BANDS * CANOPY_SKY_BANDS));
    for (var s = 0u; s < 4u; s++) {
        let m = sun_cosines[s];
        if m <= 1e-3 { continue; }
        let e_sun = exp(-crowns / m);
        var sun_lit = 0.0;
        for (var b = 0u; b < CANOPY_SKY_BANDS; b++) {
            sun_lit += canopy_first_crowns_lit(crowns, mu[b], m, e[b], e_sun);
        }
        light += suns[s] * (sun_lit / f32(CANOPY_SKY_BANDS));
    }
    return CanopyLight(visibility, light * crown);
}

// Of a flux of extinction `k` (per leaf area, for black leaves) on a canopy's top, the share leaving its
// bottom, under leaf area index `lai`, scattered (its uncollided share left out), per channel for leaves
// of scattering coefficient `sigma`: `(1 - rho) exp(-k sqrt(1 - sigma) lai) - exp(-k lai)`, rho the
// canopy's reflectance for the flux.
fn canopy_scattered_through(sigma: vec3<f32>, k: f32, lai: f32) -> vec3<f32> {
    let q = sqrt(max(vec3<f32>(1.0) - sigma, vec3<f32>(0.0)));
    let rho_h = (vec3<f32>(1.0) - q) / (vec3<f32>(1.0) + q);
    let rho = vec3<f32>(1.0) - exp(-2.0 * rho_h * k / (1.0 + k));
    let through = (vec3<f32>(1.0) - rho) * exp(-k * q * lai) - vec3<f32>(exp(-k * lai));
    return max(through, vec3<f32>(0.0));
}

// The two-stream model's light (see the header): `crowns` crowns above the point, each intercepting
// `intercept` of a ray crossing it and holding leaf area `leaf_area`, leaves of scattering coefficient
// `sigma`; the sky's irradiance / pi `sky` and the suns' `suns[i]` (horizontal) from cosines
// `sun_cosines[i]` on the canopy's top.
fn canopy_light_two_stream(crowns: f32, intercept: f32, leaf_area: f32, sigma: vec3<f32>, sky: vec3<f32>,
        suns: array<vec3<f32>, 4>, sun_cosines: vec4<f32>) -> CanopyLight {
    let opaque = crowns * intercept;
    if opaque <= 0.0 { return CanopyLight(1.0, vec3<f32>(0.0)); }
    let visibility = canopy_sky_visibility(opaque);
    return CanopyLight(visibility,
        canopy_return_two_stream(visibility, crowns, leaf_area, sigma, sky, suns, sun_cosines));
}

// The two-stream model's returned light for a point seeing `visibility` of the sky through crowns of
// (cosine-weighted mean) column `crowns`: the scattered light leaving the bottom of a canopy of leaf
// area index `crowns * leaf_area`, seen where crowns are, `1 - visibility`.
fn canopy_return_two_stream(visibility: f32, crowns: f32, leaf_area: f32, sigma: vec3<f32>, sky: vec3<f32>,
        suns: array<vec3<f32>, 4>, sun_cosines: vec4<f32>) -> vec3<f32> {
    let lai = crowns * leaf_area;
    var light = sky * canopy_scattered_through(sigma, CANOPY_DIFFUSE_EXTINCTION, lai);
    for (var s = 0u; s < 4u; s++) {
        let m = sun_cosines[s];
        if m <= 1e-3 { continue; }
        // Spherically spread leaves: a beam of cosine m meets 0.5 / m leaf area a unit of depth.
        light += suns[s] * canopy_scattered_through(sigma, 0.5 / max(m, 0.05), lai);
    }
    return light * (1.0 - visibility);
}

// Directions the sky a point sees is taken along: azimuths a band of the cosine-weighted hemisphere, and
// steps along each path at most.
const CANOPY_VIEW_AZIMUTHS: u32 = 3u;
const CANOPY_VIEW_STEPS: u32 = 3u;
// How far above a point the paths look for crowns (metres): past the tallest canopy.
const CANOPY_VIEW_REACH: f32 = 64.0;

// The grid's cell under `xz` (frame-relative), nearest; zeros outside the grid or without one.
fn canopy_cell(xz: vec2<f32>) -> vec4<f32> {
    if arrayLength(&canopy_cover) < 2u { return vec4<f32>(0.0); }
    let head = canopy_cover[0];
    let side = i32(head.w);
    if side <= 0 || head.z <= 0.0 || arrayLength(&canopy_cover) < 1u + u32(side * side) { return vec4<f32>(0.0); }
    let at = vec2<i32>(floor((xz - head.xy) / head.z));
    if any(at < vec2<i32>(0)) || any(at >= vec2<i32>(side)) { return vec4<f32>(0.0); }
    return canopy_cover[1 + at.y * side + at.x];
}

// What a point sees of the canopy: the cosine-weighted share of the sky its directions reach through
// the crowns, and the crowns they cross as a column's (each path's crossings times its cosine, the mean
// over the directions: under an even canopy, the crowns above the point).
struct CanopyView {
    visibility: f32,
    crowns: f32,
}

// The canopy `p` (frame-relative) sees, each crown intercepting `intercept` of a ray crossing it: along
// each band's directions, the path through the crown layer marched over the cover grid. A step spans a
// stretch of the path's horizontal distance (a cell, or a third of the path's reach) and takes the cell
// under its middle: the crowns of that cell's column times the share of its layer, bottom to top, the
// path's heights in the step cover. A point under an even canopy sees what its own column says (the
// first model's visibility, `canopy_sky_visibility`); one beside a forest sees it only toward the
// forest, and one in a clearing only low over the trees around it.
fn canopy_view(p: vec3<f32>, intercept: f32) -> CanopyView {
    if arrayLength(&canopy_cover) < 2u { return CanopyView(1.0, 0.0); }
    let cell = canopy_cover[0].z;
    if cell <= 0.0 || intercept <= 0.0 { return CanopyView(1.0, 0.0); }
    var visibility = 0.0;
    var crowns = 0.0;
    for (var i = 0u; i < CANOPY_SKY_BANDS; i++) {
        let mu = canopy_band_cosine(i);
        let slope = sqrt(1.0 - mu * mu) / mu;
        let reach = slope * CANOPY_VIEW_REACH;
        let steps = clamp(u32(ceil(reach / cell)), 1u, CANOPY_VIEW_STEPS);
        let stride = reach / f32(steps);
        for (var j = 0u; j < CANOPY_VIEW_AZIMUTHS; j++) {
            // Each band's azimuths turned by a share of the gap between them, so the bands interleave.
            let azimuth = 6.2831853 * (f32(j) + f32(i) / f32(CANOPY_SKY_BANDS)) / f32(CANOPY_VIEW_AZIMUTHS);
            let along = vec2<f32>(cos(azimuth), sin(azimuth));
            var column = 0.0;
            for (var k = 0u; k < steps; k++) {
                let near = f32(k) * stride;
                let c = canopy_cell(p.xz + along * (near + 0.5 * stride));
                if c.w <= 0.0 { continue; }
                let lo = max(near / slope, c.x - p.y);
                let hi = min((near + stride) / slope, c.y - p.y);
                if hi > lo { column += c.w * (hi - lo) / max(c.y - c.x, 1.0); }
            }
            visibility += exp(-column * intercept / mu);
            crowns += column;
        }
    }
    let n = f32(CANOPY_SKY_BANDS * CANOPY_VIEW_AZIMUTHS);
    return CanopyView(visibility / n, crowns / n);
}

// The share of light from the canopy overhead (radiance even over the upper hemisphere) a surface
// facing `normal` takes, against one facing up.
fn canopy_return_facing(normal: vec3<f32>) -> f32 {
    return 0.5 + 0.5 * clamp(normal.y, -1.0, 1.0);
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(position.xy);
    let depth = textureLoad(gbuf_depth, px, 0);
    if helio_is_sky(depth) {
        return indirect_occlusion_far_texel(1.0, vec3<f32>(0.0));
    }
    let flags = u32(round(max(textureLoad(gbuf_extra, px, 0).a, 0.0)));
    // A thin two-sided surface (a leaf, a blade, a crown) is part of the foliage the gap model counts as
    // opaque crowns: it is lit through and between its neighbours, which the model does not hold.
    let foliage = (flags & (SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION)) != 0u;
    let remapped = gbuffer_remap_of(textureLoad(gbuf_surface, px, 0).xy) >= 0;
    if foliage || remapped {
        return indirect_occlusion_far_texel(1.0, vec3<f32>(0.0));
    }
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(params.size);
    let p = helio_world_from_depth(cameras[0].view_proj_inv, uv, depth);
    let above = canopy_above(p);
    // The two-stream model takes the canopy the point sees (beside a forest, in a clearing); the first
    // model the column over it.
    let two_stream = params.model.x == CANOPY_RETURN_TWO_STREAM;
    var view = CanopyView(1.0, 0.0);
    if two_stream {
        view = canopy_view(p, params.crown_transmittance.w);
        if view.visibility >= 1.0 {
            return indirect_occlusion_far_texel(1.0, vec3<f32>(0.0));
        }
    } else if above.crowns <= 0.0 {
        return indirect_occlusion_far_texel(1.0, vec3<f32>(0.0));
    }
    // The sky and the suns on the canopy's top over the point (km from the camera, as the sky's tables
    // take it).
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let top = (vec3<f32>(p.x, above.top, p.z) - cameras[0].position_near.xyz) * 0.001;
    let sky = sky_table_eval(top, up);
    var suns: array<vec3<f32>, 4>;
    var sun_cosines = vec4<f32>(0.0);
    for (var i = 0u; i < min(sky_frame.directional_light_count.x, 4u); i++) {
        let toward = sky_frame.directional_lights[i * 3u].xyz;
        let cosine = toward.y;
        if cosine <= 0.0 { continue; }
        sun_cosines[i] = cosine;
        suns[i] = sky_frame.directional_lights[i * 3u + 1u].rgb
            * sky_transmittance_towards(sky_frame, top, toward) * (cosine / HELIO_PI);
    }
    var light: CanopyLight;
    if two_stream {
        light = CanopyLight(view.visibility, canopy_return_two_stream(view.visibility, view.crowns,
            params.leaf_scattering.w, params.leaf_scattering.rgb, sky, suns, sun_cosines));
    } else {
        light = canopy_light(above.crowns, sky, suns, sun_cosines, params.crown_transmittance.rgb);
    }
    // The crowns are overhead: the shading normal takes the light from above.
    let normal = helio_gbuffer_normal(textureLoad(gbuf_normal, px, 0).xyz);
    return indirect_occlusion_far_texel(light.visibility, light.returned * canopy_return_facing(normal));
}
