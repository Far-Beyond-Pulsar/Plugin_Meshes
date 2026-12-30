// Clusters of volume cells (`GpuCluster::FLAG_CELLS`): one vertex a triangle, drawn as a rectangle
// that faces the view, in the shape of what is in the cell, on as many of its pixels as its cover
// says. What the stages that draw, cut out and shade a cell agree on. Requires vg_format.wgsl and
// vg_decode.wgsl.

fn vg_is_cells(cl: VgCluster) -> bool {
    return (cl.flags & VG_CLUSTER_FLAG_CELLS) != 0u;
}

// The edge of the cluster's cells, in asset units (`GpuCluster::cell_size`).
fn vg_cell_size(cl: VgCluster) -> f32 {
    return exp2(f32(cl.flags >> 16u) / VG_CELL_SIZE_STEPS - 16.0);
}

// How far uv0 goes over an asset unit of the surface it stands for (`GpuCluster::cell_uv_density`).
fn vg_cell_uv_density(cl: VgCluster) -> f32 {
    return exp2(f32((cl.flags >> 8u) & 0xffu) / VG_CELL_DENSITY_STEPS - 32.0);
}

// How large the unit of an object placed by `m` is, as a cube of the same volume.
fn vg_cell_scale(m: mat4x4<f32>) -> f32 {
    return pow(abs(dot(cross(m[0].xyz, m[1].xyz), m[2].xyz)), 1.0 / 3.0);
}

// A cell as stored (`helio_vg_format::cell_record`), asset space.
struct VgCell {
    normal: vec3<f32>,
    // The share of its square it covers.
    cover: f32,
    // The way what is in it is longest, across the normal: its tangent.
    axis: vec3<f32>,
    // How long that is along the axis, and how wide across it, in cell sizes.
    shape: vec2<f32>,
}

fn vg_cell_surface(cluster_slot: u32, p: VgdPos, v: u32) -> VgCell {
    let at = vgd_page_word(cluster_slot) + (p.attr_byte >> 2u) + v * (VGD_ATTR_STRIDE / 4u);
    let first = vg_page_pool[at];
    let second = vg_page_pool[at + 1u];
    let shape = vec2<f32>(f32((second >> 27u) & 15u), f32((second >> 24u) & 7u)) / VG_CELL_SHAPE_STEPS;
    return VgCell(unpack4x8snorm(first).xyz, f32(first >> 24u) / 255.0, unpack4x8snorm(second).xyz, shape);
}

// The rectangle a cell is drawn as, in the plane of the view.
struct VgCellFootprint {
    // The way it is longest there.
    along: vec2<f32>,
    // Its length and width, in cell sizes.
    size: vec2<f32>,
    // The share of its pixels it keeps.
    keep: f32,
}

// How a cell of `shape` that hides `seen` of its square is drawn where its axis looks like `on`,
// which is as long as the axis is turned across the view (`helio_vg_format::cell_footprint`).
//
// It is what is in the cell, seen as a block: a twig is a strip, thinned no more than it has gaps.
// Where the block is too small to hide as much, it is wider, then longer.
fn vg_cell_footprint(on: vec2<f32>, shape: vec2<f32>, seen: f32) -> VgCellFootprint {
    let seen_long = length(on);
    let across = min(seen_long, 1.0);
    var out: VgCellFootprint;
    out.along = select(vec2<f32>(1.0, 0.0), on / max(seen_long, 1.0e-4), seen_long > 1.0e-4);
    out.size = vec2<f32>(length(vec2<f32>(shape.x * across, shape.y * sqrt(1.0 - across * across))), shape.y);
    if out.size.x * out.size.y < seen {
        out.size.y = min(seen / max(out.size.x, 1.0e-4), 1.0);
        out.size.x = max(out.size.x, seen / out.size.y);
    }
    out.keep = seen / max(out.size.x * out.size.y, 1.0e-6);
    return out;
}

// How far the surface of asset-space normal `n` placed by `m` turns its front along `toward` (to
// the eye): the cosine between the two. A cell has no winding to say so.
fn vg_cell_turned(n: vec3<f32>, m: mat4x4<f32>, toward: vec3<f32>) -> f32 {
    // The determinant times the inverse transpose.
    let normal = cross(m[1].xyz, m[2].xyz) * n.x + cross(m[2].xyz, m[0].xyz) * n.y + cross(m[0].xyz, m[1].xyz) * n.z;
    let along = dot(normalize(normal), normalize(toward));
    return select(-along, along, dot(cross(m[0].xyz, m[1].xyz), m[2].xyz) > 0.0);
}

// The share of its square that a cell of `cover` covers for a view its leaf is `turned` to.
//
// A flat leaf shows as much of its area as that cosine says, half on average, so its cell covers
// up to twice its cover, or nothing where the leaf is seen on edge. Drawn alike from everywhere,
// the leaves on edge, which the light behind the eye misses and the light before it finds, would
// count as much as those that hide them. A cell that is more than half full has room for the rest
// of its square only and gives up as much, so its cover stays right on average and a full one is
// always full.
fn vg_cell_seen(cover: f32, turned: f32) -> f32 {
    return cover + min(cover, 1.0 - cover) * (2.0 * abs(turned) - 1.0);
}

// From `p` to the eye, or against the view's direction where every pixel looks along it.
fn vg_toward_eye(view: mat4x4<f32>, proj: mat4x4<f32>, eye: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    return select(eye - p, vec3<f32>(view[0].z, view[1].z, view[2].z), proj[3][3] != 0.0);
}
