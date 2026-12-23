// The sun under a far canopy, from the meshes' cover grid (helio-mesh-api
// `CANOPY_COVER_SNIPPET`, `//!use mesh_canopy_cover`). The reader declares
//   canopy_cover: array<vec4<f32>>   (`helio_mesh_api::RAY_CANOPY_COVER`)
// or a stand-in of one zeroed vec4 where the frame has none.

// What a fully covered, fully deep cell takes of the sun.
const CANOPY_COVER_ABSORB: f32 = 0.8;

// The share of the sun that reaches frame point `p`: each of the four nearest
// cells' cover dims it by how far down into its canopy `p` is (the ground
// fully, the crown tops not at all), bilinear between the cells' centres, so
// a cell's border is no edge. 1 where there is no grid, no cover, or outside.
fn canopy_cover_sun(p: vec3<f32>) -> f32 {
    if arrayLength(&canopy_cover) < 2u { return 1.0; }
    let head = canopy_cover[0];
    let side = i32(head.w);
    if side <= 0 || head.z <= 0.0 || arrayLength(&canopy_cover) < 1u + u32(side * side) { return 1.0; }
    let g = (p.xz - head.xy) / head.z;
    if any(g < vec2<f32>(0.0)) || any(g >= vec2<f32>(head.w)) { return 1.0; }
    let c = g - vec2<f32>(0.5);
    let base = floor(c);
    let f = c - base;
    var taken = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let at = vec2<i32>(base) + o;
        if any(at < vec2<i32>(0)) || any(at >= vec2<i32>(side)) { continue; }
        let cell = canopy_cover[1 + at.y * side + at.x];
        if cell.z <= 0.0 { continue; }
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let deep = clamp((cell.y - p.y) / max(cell.y - cell.x, 1.0), 0.0, 1.0);
        taken += w * min(cell.z, 1.0) * deep;
    }
    return 1.0 - CANOPY_COVER_ABSORB * taken;
}
