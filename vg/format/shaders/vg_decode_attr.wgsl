// Attribute decode (requires vg_decode.wgsl before it). Separate because
// `unpack2x16float` needs the float16-in-float32 shader capability, which
// position-only passes (raster tiers) should not depend on.

struct VgVertexAttr {
    normal: vec3<f32>,
    tangent: vec3<f32>,
    bitangent_sign: f32,
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    // The top byte of the normal's word (`VertexAttr::facet`; a cell's cover).
    facet: u32,
}

fn vgd_attr(cluster_slot: u32, p: VgdPos, v: u32) -> VgVertexAttr {
    let w = vgd_page_word(cluster_slot) + (p.attr_byte >> 2u) + v * (VGD_ATTR_STRIDE / 4u);
    let normal = vg_page_pool[w];
    let n = unpack4x8snorm(normal);
    let t = unpack4x8snorm(vg_page_pool[w + 1u]);
    var a: VgVertexAttr;
    a.normal = n.xyz;
    a.facet = normal >> 24u;
    a.tangent = t.xyz;
    a.bitangent_sign = select(-1.0, 1.0, t.w >= 0.0);
    a.uv0 = unpack2x16float(vg_page_pool[w + 2u]);
    a.uv1 = unpack2x16float(vg_page_pool[w + 3u]);
    return a;
}

// The words of the vertex colours at the corners `tri` (`helio_vg_format::pack_color`), white
// where the asset has none.
fn vgd_colors(cluster_slot: u32, c: VgCluster, p: VgdPos, tri: vec3<u32>) -> vec3<u32> {
    if (c.flags & VG_CLUSTER_FLAG_COLORED) == 0u {
        return vec3<u32>(0xffffffffu);
    }
    let w = vgd_page_word(cluster_slot) + ((p.attr_byte + vgd_vert_count(c) * VGD_ATTR_STRIDE) >> 2u);
    return vec3<u32>(vg_page_pool[w + tri.x], vg_page_pool[w + tri.y], vg_page_pool[w + tri.z]);
}
