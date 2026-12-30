// Clusters of volume cells (`GpuCluster::FLAG_CELLS`): one vertex a triangle, drawn as a square
// that faces the view, on as many of its pixels as its cover says. What the stages that draw,
// cut out and shade a cell agree on. Requires vg_format.wgsl and vg_decode.wgsl.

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

// The cell's normal, and the share of its square it covers.
fn vg_cell_surface(cluster_slot: u32, p: VgdPos, v: u32) -> vec4<f32> {
    let word = vg_page_pool[vgd_page_word(cluster_slot) + (p.attr_byte >> 2u) + v * (VGD_ATTR_STRIDE / 4u)];
    return vec4<f32>(unpack4x8snorm(word).xyz, f32(word >> 24u) / 255.0);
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
