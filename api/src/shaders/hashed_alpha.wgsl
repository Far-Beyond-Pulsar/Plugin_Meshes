// The hashed cut-out threshold (hashed alpha testing, Wyman and McGuire 2017): a hash of the texture
// coordinates at the scale of their change over a pixel, blended between the two nearest scales so it
// does not step. A surface then covers on average as much as its alpha says at any size, where a fixed
// threshold thins it out as its texture is minified; the temporal pass settles the noise. The one test of
// the classic drawer and of the virtual-geometry rasters. `max_deriv` is the longer of the coordinates'
// changes over one pixel across and one pixel down.

fn mesh_hash2(v: vec2<f32>) -> f32 {
    return fract(1.0e4 * sin(17.0 * v.x + 0.1 * v.y) * (0.1 + abs(sin(13.0 * v.y + v.x))));
}

fn mesh_hashed_threshold(uv: vec2<f32>, max_deriv: f32) -> f32 {
    let pix_scale = 1.0 / max(max_deriv, 1.0e-6);
    let scales = vec2<f32>(exp2(floor(log2(pix_scale))), exp2(ceil(log2(pix_scale))));
    let alpha = vec2<f32>(mesh_hash2(floor(scales.x * uv)), mesh_hash2(floor(scales.y * uv)));
    let lerp_factor = fract(log2(pix_scale));
    let x = (1.0 - lerp_factor) * alpha.x + lerp_factor * alpha.y;
    let a = min(lerp_factor, 1.0 - lerp_factor);
    let cases = vec3<f32>(x * x / (2.0 * a * (1.0 - a)), (x - 0.5 * a) / (1.0 - a), 1.0 - (1.0 - x) * (1.0 - x) / (2.0 * a * (1.0 - a)));
    var threshold = cases.z;
    if x < 1.0 - a {
        threshold = cases.y;
    }
    if x < a {
        threshold = cases.x;
    }
    return clamp(threshold, 1.0e-6, 1.0);
}
