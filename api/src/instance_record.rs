//! One placement in 32 bytes: any affine matrix and a random value.
//!
//! For any kind that places geometry freely (turned, stretched, sheared or
//! mirrored); mesh instance sets ([`crate::instance_sets`]) are one. The WGSL
//! half is `shaders/instance_record.wgsl` (`//!use mesh_instance_record`).

#[cfg(feature = "gpu")]
pub const MESH_INSTANCE_RECORD_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_instance_record", "shaders/instance_record.wgsl");

/// The largest component of an axis a record holds.
const AXIS_ONE: f32 = 32767.0;

/// One placement: the affine matrix from mesh space to the set's space. 32
/// bytes, the same in the file and on the GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshInstanceRecord {
    pub position: [f32; 3],
    /// The three columns of the 3x3 matrix, over `2^exponent`, as snorm16.
    pub axes: [i16; 9],
    pub exponent: i8,
    /// What a material's per-instance variation is keyed by.
    pub random: u8,
}

const _: () = assert!(std::mem::size_of::<MeshInstanceRecord>() == 32);

/// `2^exponent`, exact for every exponent a record holds but the lowest two
/// (which are subnormal).
fn power(exponent: i32) -> f32 {
    2f32.powi(exponent)
}

impl MeshInstanceRecord {
    /// The record of a placement whose matrix has `axes` as its columns, or
    /// `None` when a value is not finite or too large to hold.
    pub fn new(position: [f32; 3], axes: [[f32; 3]; 3], random: u8) -> Option<Self> {
        let values: [f32; 9] = std::array::from_fn(|i| axes[i / 3][i % 3]);
        if !position.iter().chain(&values).all(|v| v.is_finite()) {
            return None;
        }
        let largest = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        let mut exponent = largest.max(power(-126)).log2().ceil() as i32;
        // The logarithm rounds: settle on the smallest power that holds it.
        while exponent > -126 && power(exponent - 1) >= largest {
            exponent -= 1;
        }
        while power(exponent) < largest {
            exponent += 1;
        }
        let exponent = i8::try_from(exponent).ok()?;
        let scale = power(i32::from(exponent));
        Some(Self {
            position,
            axes: values.map(|v| (v / scale * AXIS_ONE).round() as i16),
            exponent,
            random,
        })
    }

    /// The matrix's columns.
    pub fn columns(&self) -> [[f32; 3]; 3] {
        let scale = power(i32::from(self.exponent)) / AXIS_ONE;
        std::array::from_fn(|c| std::array::from_fn(|r| f32::from(self.axes[c * 3 + r]) * scale))
    }

    /// Where the record puts a point of the mesh.
    pub fn place(&self, p: [f32; 3]) -> [f32; 3] {
        let m = self.columns();
        std::array::from_fn(|r| {
            m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + self.position[r]
        })
    }
}

/// A random value for a placement that has none of its own: from its position,
/// so it does not depend on the order of the records.
pub fn random_of(position: [f32; 3]) -> u8 {
    let w = position.map(f32::to_bits);
    let mut h = w[0].wrapping_mul(0x9e37_79b1);
    for word in &w[1..] {
        h = (h ^ (h >> 15) ^ word).wrapping_mul(0x85eb_ca6b);
    }
    (h ^ (h >> 16)) as u8
}
