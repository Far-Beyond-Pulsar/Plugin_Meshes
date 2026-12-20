// An atlas's occupancy, built once from the depth map as the sampler reads it
// (so a block compressed atlas needs no decoding of our own). A tile's bit is
// set where any texel a bilinear sample within the tile could read has
// coverage; a filtered value is never above the texels it blends, so an unset
// tile holds nothing the march could find solid. Each row also keeps, for every
// segment of its columns, the range of the depth texels of its occupied tiles:
// a filtered depth lies within it. Layout: `impostor_tile_row` and
// `impostor_tile_depth` (`impostor_views.wgsl`), appended before this file.

@group(0) @binding(0) var<uniform> impostor: ImpostorDesc;
@group(0) @binding(1) var atlas_depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> tiles: array<u32>;

// The march's `solid` is coverage over 0.02: a little under, for the filter's
// rounding.
const COVERED: f32 = 0.019;

// One row of one view at one level.
@compute @workgroup_size(64)
fn cs_tiles(@builtin(global_invocation_id) id: vec3<u32>) {
    let grid = impostor.grid;
    let rows = grid * grid * IMPOSTOR_TILE_SIDE;
    let index = id.x;
    if index >= rows * impostor.mips {
        return;
    }
    if index == 0u {
        tiles[0] = 1u;
    }
    let level = index / rows;
    let view = (index % rows) / IMPOSTOR_TILE_SIDE;
    let row = index % IMPOSTOR_TILE_SIDE;
    // The level the sampler reads (clamped to what the texture holds), and the
    // frame's texel size the march's atlas coordinates are made with.
    let lod = min(level, textureNumLevels(atlas_depth) - 1u);
    let dims = vec2<f32>(textureDimensions(atlas_depth, lod));
    let frame = max(vec2<f32>(impostor.frame >> vec2<u32>(level)), vec2<f32>(1.0));
    let cell = vec2<f32>(vec2<u32>(view % grid, view / grid));
    let side = f32(IMPOSTOR_TILE_SIDE);
    let last_texel = vec2<i32>(dims) - 1;
    let to_texel = dims / (frame * f32(grid));
    let edge = frame - 0.5;
    let y0 = (cell.y * frame.y + clamp(f32(row) / side * frame.y, 0.5, max(edge.y, 0.5))) * to_texel.y - 0.5;
    let y1 = (cell.y * frame.y + clamp(f32(row + 1u) / side * frame.y, 0.5, max(edge.y, 0.5))) * to_texel.y - 0.5;
    let first_y = clamp(i32(floor(y0 - 0.01)), 0, last_texel.y);
    let last_y = clamp(i32(floor(y1 + 0.01)) + 1, 0, last_texel.y);
    var mask = 0u;
    // Per segment, the least and most depth of its occupied tiles.
    var segments = array<vec2<u32>, 4>(
        vec2<u32>(255u, 0u), vec2<u32>(255u, 0u), vec2<u32>(255u, 0u), vec2<u32>(255u, 0u),
    );
    for (var c = 0u; c < IMPOSTOR_TILE_SIDE; c++) {
        let x0 = (cell.x * frame.x + clamp(f32(c) / side * frame.x, 0.5, max(edge.x, 0.5))) * to_texel.x - 0.5;
        let x1 = (cell.x * frame.x + clamp(f32(c + 1u) / side * frame.x, 0.5, max(edge.x, 0.5))) * to_texel.x - 0.5;
        let first_x = clamp(i32(floor(x0 - 0.01)), 0, last_texel.x);
        let last_x = clamp(i32(floor(x1 + 0.01)) + 1, 0, last_texel.x);
        var found = false;
        var low = 1.0;
        var high = 0.0;
        for (var y = first_y; y <= last_y; y++) {
            for (var x = first_x; x <= last_x; x++) {
                let texel = textureLoad(atlas_depth, vec2<i32>(x, y), i32(lod)).rg;
                found = found || texel.g > COVERED;
                low = min(low, texel.r);
                high = max(high, texel.r);
            }
        }
        if found {
            mask |= 1u << c;
            let segment = c / IMPOSTOR_TILE_SEGMENT;
            segments[segment] = vec2<u32>(
                min(segments[segment].x, u32(floor(saturate(low) * 255.0))),
                max(segments[segment].y, u32(ceil(saturate(high) * 255.0))),
            );
        }
    }
    tiles[impostor_tile_row(level, view, row)] = mask;
    let ranges = impostor_tile_depth(level, view, row);
    tiles[ranges] = segments[0].x | (segments[0].y << 8u) | (segments[1].x << 16u) | (segments[1].y << 24u);
    tiles[ranges + 1u] = segments[2].x | (segments[2].y << 8u) | (segments[3].x << 16u) | (segments[3].y << 24u);
}
