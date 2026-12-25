// A pixel's ray against one instance's impostor, and the draws it uses: what
// every pass that shades impostor pixels shares (the G-buffer drawer, its debug
// views and the compute march). The includer binds `cameras` and `globals`.

struct Globals {
    screen: vec2<f32>,
    frame: u32,
    // `ImpostorSettings::drawn_leaf_normals`.
    drawn_normals: u32,
    // `ImpostorSwitch`: the switch in pixels and the dissolve band past it.
    switch_pixels: f32,
    dissolve_band: f32,
    // The share of the display's resolution the frame renders at.
    render_scale: f32,
    _pad: u32,
}

struct ImpostorRay {
    // Mesh space, unit direction.
    origin: vec3<f32>,
    direction: vec3<f32>,
    // A pixel's size at the mesh, in mesh units.
    footprint: f32,
    level: u32,
    lod: f32,
    xi: vec4<f32>,
    // How far along it a surface can still be seen (`impostor_march`).
    reach: f32,
}

// A pixel's size at a mesh `reach` from the eye (the length of the view
// direction, in mesh space, of an orthographic camera), in mesh units.
fn impostor_footprint(reach: f32) -> f32 {
    return reach * 2.0 / (abs(cameras[0].proj[1][1]) * globals.screen.y);
}

// The ray of the pixel `pixel` (its integer coordinates), through its centre.
// It is made from the camera and the pixel alone, so whatever launched the
// pixel (a proxy's fragment or the compute march) it is the same to the last
// bit. It comes from the projection's own terms, so that its jitter is the
// rasteriser's. `key` is the instance's index in its list.
fn impostor_ray(inst: GpuInstanceData, pixel: vec2<u32>, key: u32) -> ImpostorRay {
    let camera = cameras[0];
    let p = camera.proj;
    impostor_scale_bias = bitcast<f32>(camera.view_info.x);
    let ndc = vec2<f32>(
        (f32(pixel.x) + 0.5) / globals.screen.x * 2.0 - 1.0,
        1.0 - (f32(pixel.y) + 0.5) / globals.screen.y * 2.0,
    );
    // The view matrix is rigid: its transpose turns view space back.
    let turn = transpose(mat3x3<f32>(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz));
    let eye = impostor_local(inst, camera.position_near.xyz, 1.0);
    var origin = eye;
    var direction: vec3<f32>;
    var reach = distance(eye, impostor.center);
    if p[3][3] != 0.0 {
        let along = impostor_local(inst, camera.forward_far.xyz, 0.0);
        direction = normalize(along);
        // The pixel's point of the camera plane, taken along the ray to four
        // radii before the mesh, however far the plane is.
        let at = vec3<f32>((ndc.x - p[3][0]) / p[0][0], (ndc.y - p[3][1]) / p[1][1], 0.0);
        let through = impostor_local(inst, turn * (at - camera.view[3].xyz), 1.0);
        origin = through + direction * (dot(impostor.center - through, direction) - 4.0 * impostor.radius);
        reach = length(along);
    } else {
        // Turned as a vector: the difference of two near points would lose it
        // to rounding.
        let z = p[2][3];
        let toward = vec3<f32>(
            (ndc.x - p[2][0] * z - p[3][0]) / p[0][0],
            (ndc.y - p[2][1] * z - p[3][1]) / p[1][1],
            z,
        );
        direction = normalize(impostor_local(inst, turn * toward, 0.0));
    }
    let footprint = impostor_footprint(reach);

    let seed = vec4<u32>(pixel, globals.frame, key);
    var xi = impostor_random(seed);
    // The view and the coverage threshold are what a pixel's colour is most sensitive to: they
    // come from the stratified draws, the normal's spread stays random.
    let strata = impostor_stratified(pixel, globals.frame, key);
    xi.x = strata.x;
    xi.y = strata.y;
    if IMPOSTOR_COHERENT_VIEW {
        // One draw a plant: its pixels and frames agree on the view.
        xi.x = fract(f32(key & 0xffffu) * 0.7548776662);
    }
    if globals.drawn_normals == 0u {
        // The cap's own axis.
        xi.z = 0.0;
    }
    // Magnified atlas: the threshold settles instead of dithering (`impostor_settled_random`).
    xi.y = impostor_settled_random(xi.y, footprint);
    xi.z = impostor_settled_spread(xi.z, footprint);
    let level = impostor_level(footprint);
    let lod = impostor_shade_lod(footprint, level);
    return ImpostorRay(origin, direction, footprint, level, lod, xi, IMPOSTOR_NO_REACH);
}

// What the ray finds: the march, or for a plant small on screen its cheaper
// forms (`IMPOSTOR_FLAT_SIZE`, `IMPOSTOR_SMALL_SIZE`).
fn impostor_trace_ray(ray: ImpostorRay) -> ImpostorHit {
    // The plant's width on screen, in pixels.
    let width = 2.0 * impostor.radius / max(ray.footprint, 1e-9);
    if width < IMPOSTOR_FLAT_SIZE * globals.render_scale {
        return impostor_flat(ray.level, ray.lod, ray.origin, ray.direction, ray.xi);
    }
    let views = select(IMPOSTOR_VIEWS, 1u, width < IMPOSTOR_SMALL_SIZE * globals.render_scale);
    return impostor_march(ray.level, ray.lod, ray.origin, ray.direction, ray.xi, views, ray.reach);
}

// Whether the geometry owns the pixel in the switch's dissolve band
// (`mesh_dissolve_level`; the geometry, virtual geometry and classic, keeps the
// complementary pixels). Never of a row that is its whole instance
// (`INSTANCE_FLAG_IMPOSTOR_ALONE`): no geometry keeps the other pixels.
fn impostor_dissolved_at(inst: GpuInstanceData, pixel: vec2<u32>) -> bool {
    if globals.dissolve_band <= 0.0 || (inst.flags & INSTANCE_FLAG_IMPOSTOR_ALONE) != 0u {
        return false;
    }
    let center = (coordinate_spaces[instance_coordinate_space(inst.flags)] * vec4<f32>(inst.bounds.xyz, 1.0)).xyz;
    let ratio = mesh_impostor_switch_ratio(cameras[0], inst.bounds.w, distance(center, cameras[0].position_near.xyz),
        globals.screen.y, globals.switch_pixels);
    let level = mesh_dissolve_level(ratio, globals.dissolve_band);
    return !mesh_dissolve_keeps_impostor(pixel, mesh_dissolve_key(inst.bounds.xyz), cameras[0], globals.frame, level);
}
