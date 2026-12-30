//! CPU-side asset payloads used to author SceneDB components.
//!
//! These types intentionally contain no GPU buffers, handles, arenas, or
//! renderer state. Frontends convert them into SceneDB component rows.
//!
//! Generic: a vertex-interchange layout (position/normal/tangent/uv packing)
//! any mesh-owning pass can use to author geometry, not a specific pass's
//! resource — the same tier as `GpuCameraUniforms`.

use bytemuck::{Pod, Zeroable};

/// A mesh pool vertex ([`crate::MESH_VERTICES`]), 36 bytes. The meshes own
/// both ends of it: their components write it and their passes read it.
///
/// Draws bind it through [`PackedVertex::LAYOUT`] (or one of the attributes
/// below); shaders that read the pool as storage decode it with the
/// `mesh_ray_surface` snippet. Saved `.mesh` files keep their own layout
/// (`meshes_component::mesh_cache`), so this one can change without them.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PackedVertex {
    pub position: [f32; 3],
    /// UV0: materials. It may tile far from zero, so it stays `f32`.
    pub tex_coords0: [f32; 2],
    /// UV1: the second uv set (lightmaps, tiled layers), two half floats
    /// ([`Self::lightmap_uv`]).
    pub tex_coords1: [u16; 2],
    /// snorm8x4: xyz, and in the top byte the vertex's facet ([`Self::facet`]).
    pub normal: u32,
    /// snorm8x4: xyz, and in w the bitangent's sign, +1 or -1
    /// ([`Self::bitangent_sign`]).
    pub tangent: u32,
    /// The colour painted on the vertex, [`Self::WHITE`] where none is
    /// ([`Self::linear_color`]).
    pub color: u32,
}

/// Zero, and white: a vertex nobody painted leaves its material's colour as it is.
impl Default for PackedVertex {
    fn default() -> Self {
        Self {
            color: Self::WHITE,
            ..Zeroable::zeroed()
        }
    }
}

unsafe impl pulsar_scenedb::Pod for PackedVertex {}

/// The bit of [`PackedVertex::tangent`] that is its w component's sign.
const TANGENT_W_NEGATIVE: u32 = 0x8000_0000;

impl PackedVertex {
    /// Bytes from one vertex to the next.
    pub const STRIDE: u64 = std::mem::size_of::<Self>() as u64;

    /// [`Self::color`] of a vertex that has none.
    pub const WHITE: u32 = u32::MAX;

    pub fn from_components(
        position: [f32; 3],
        normal: [f32; 3],
        tex_coords: [f32; 2],
        tangent: [f32; 3],
        bitangent_sign: f32,
    ) -> Self {
        let mut vertex = Self {
            position,
            tex_coords0: tex_coords,
            tex_coords1: [0, 0],
            normal: pack_snorm4x8([normal[0], normal[1], normal[2], 0.0]),
            tangent: pack_snorm4x8([tangent[0], tangent[1], tangent[2], 0.0]),
            color: Self::WHITE,
        };
        vertex.set_bitangent_sign(bitangent_sign);
        vertex
    }

    /// +1 or -1.
    pub fn bitangent_sign(&self) -> f32 {
        if self.tangent & TANGENT_W_NEGATIVE == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// The stored normal, as close to unit length as a byte a channel keeps it.
    pub fn unpacked_normal(&self) -> [f32; 3] {
        unpack_snorm3(self.normal)
    }

    /// How narrow the flat facet the vertex belongs to is and how far the
    /// surface turns at its sides, as [`crate::mark_facets`] stores it
    /// ([`crate::unpack_facet`]); 0: nothing to know.
    pub fn facet(&self) -> u8 {
        (self.normal >> 24) as u8
    }

    pub fn set_facet(&mut self, facet: u8) {
        self.normal = (self.normal & 0x00ff_ffff) | u32::from(facet) << 24;
    }

    /// The stored tangent's direction ([`Self::bitangent_sign`] is its w).
    pub fn unpacked_tangent(&self) -> [f32; 3] {
        unpack_snorm3(self.tangent)
    }

    /// Keeps only whether `sign` is negative.
    pub fn set_bitangent_sign(&mut self, sign: f32) {
        let w = if sign < 0.0 { -1.0 } else { 1.0 };
        self.tangent = (self.tangent & 0x00ff_ffff) | pack_snorm4x8([0.0, 0.0, 0.0, w]);
    }

    /// The vertex colour: linear red, green and blue, and alpha.
    pub fn linear_color(&self) -> [f32; 4] {
        helio_vg_format::unpack_color(self.color)
    }

    /// Takes a linear colour, each channel kept within `0..=1`.
    pub fn set_linear_color(&mut self, color: [f32; 4]) {
        self.color = helio_vg_format::pack_color(color);
    }

    pub fn lightmap_uv(&self) -> [f32; 2] {
        self.tex_coords1.map(|c| half::f16::from_bits(c).to_f32())
    }

    /// Kept as half floats, as cluster data keeps it: a set that tiles leaves
    /// `0..=1`, and one a material tiles must not be clamped.
    pub fn set_lightmap_uv(&mut self, uv: [f32; 2]) {
        self.tex_coords1 = uv.map(|c| half::f16::from_f32(c).to_bits());
    }
}

/// How a draw binds the vertex.
#[cfg(feature = "gpu")]
impl PackedVertex {
    /// Shader location 0: `vec3<f32>`.
    pub const POSITION: wgpu::VertexAttribute = attribute(
        wgpu::VertexFormat::Float32x3,
        std::mem::offset_of!(Self, position),
        0,
    );
    /// Shader location 2: `vec2<f32>`.
    pub const UV0: wgpu::VertexAttribute = attribute(
        wgpu::VertexFormat::Float32x2,
        std::mem::offset_of!(Self, tex_coords0),
        2,
    );
    /// Shader location 5: `vec2<f32>`.
    pub const UV1: wgpu::VertexAttribute = attribute(
        wgpu::VertexFormat::Float16x2,
        std::mem::offset_of!(Self, tex_coords1),
        5,
    );
    /// Shader location 3: the packed `u32`.
    pub const NORMAL: wgpu::VertexAttribute = attribute(
        wgpu::VertexFormat::Uint32,
        std::mem::offset_of!(Self, normal),
        3,
    );
    /// Shader location 4: the packed `u32`, the bitangent's sign in its top
    /// byte.
    pub const TANGENT: wgpu::VertexAttribute = attribute(
        wgpu::VertexFormat::Uint32,
        std::mem::offset_of!(Self, tangent),
        4,
    );
    /// Shader location 6: the packed `u32` (`mesh_vertex_color` decodes it).
    pub const COLOR: wgpu::VertexAttribute = attribute(
        wgpu::VertexFormat::Uint32,
        std::mem::offset_of!(Self, color),
        6,
    );
    /// Every attribute, for a draw that reads the whole vertex.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 6] = [
        Self::POSITION,
        Self::UV0,
        Self::UV1,
        Self::NORMAL,
        Self::TANGENT,
        Self::COLOR,
    ];
}

#[cfg(feature = "gpu")]
const fn attribute(
    format: wgpu::VertexFormat,
    offset: usize,
    shader_location: u32,
) -> wgpu::VertexAttribute {
    wgpu::VertexAttribute {
        format,
        offset: offset as u64,
        shader_location,
    }
}

/// The xyz of a [`pack_snorm4x8`] word.
fn unpack_snorm3(packed: u32) -> [f32; 3] {
    let [x, y, z, _] = packed.to_le_bytes();
    [x, y, z].map(|c| (f32::from(c as i8) / 127.0).max(-1.0))
}

fn pack_snorm4x8(v: [f32; 4]) -> u32 {
    let to_i8 = |x: f32| -> u32 {
        let scaled = (x.clamp(-1.0, 1.0) * 127.0).round() as i8;
        scaled as u8 as u32
    };
    to_i8(v[0]) | (to_i8(v[1]) << 8) | (to_i8(v[2]) << 16) | (to_i8(v[3]) << 24)
}

/// Per-vertex four-influence skin data of [`crate::rows::SKELETAL_SKIN_VERTICES`]. Kept in
/// a storage buffer parallel to [`crate::MESH_VERTICES`], so static geometry keeps
/// its established vertex ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinVertex {
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}
unsafe impl pulsar_scenedb::page::Pod for SkinVertex {}

#[derive(Debug, Clone)]
pub struct MeshUpload {
    pub vertices: Vec<PackedVertex>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct SectionedMeshUpload {
    pub vertices: Vec<PackedVertex>,
    pub sections: Vec<Vec<u32>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vertex_is_36_bytes_and_keeps_the_sign_beside_the_tangent() {
        assert_eq!(PackedVertex::STRIDE, 36);
        for sign in [1.0, -1.0] {
            let v = PackedVertex::from_components(
                [1.0, 2.0, 3.0],
                [0.0, 1.0, 0.0],
                [7.25, -3.5],
                [1.0, 0.0, 0.0],
                sign,
            );
            assert_eq!(v.bitangent_sign(), sign);
            // The tangent's xyz is as it was packed.
            assert_eq!(v.tangent & 0x00ff_ffff, 0x0000_007f);
            assert_eq!(v.tex_coords0, [7.25, -3.5]);
        }
    }

    #[test]
    fn a_colour_keeps_its_byte_and_nothing_painted_is_white() {
        assert_eq!(PackedVertex::default().linear_color(), [1.0; 4]);
        for byte in 0..=255u8 {
            let word = u32::from_le_bytes([byte, 255 - byte, 0, byte]);
            let vertex = PackedVertex {
                color: word,
                ..Default::default()
            };
            let mut again = PackedVertex::default();
            again.set_linear_color(vertex.linear_color());
            assert_eq!(again.color, word);
        }
    }

    #[test]
    fn a_second_uv_keeps_its_repeat() {
        let mut v = PackedVertex::default();
        for uv in [[0.0, 1.0], [0.5, 0.125], [-14.5, 5.9], [-1.0, 2.0]] {
            v.set_lightmap_uv(uv);
            for (got, want) in v.lightmap_uv().into_iter().zip(uv) {
                // Half floats: 11 bits of the value's own size.
                assert!((got - want).abs() <= want.abs() / 2048.0, "{got} {want}");
            }
        }
    }
}
