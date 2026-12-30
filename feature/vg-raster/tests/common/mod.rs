//! What the tests read back of the raster's targets.
#![allow(
    dead_code,
    reason = "each test links the whole module and reads part of it"
)]

use helio_pass_vg_raster::VgTargets;

/// The words of a texture's first level: one per texel, of four bytes.
pub fn texels(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u32> {
    let size = texture.size();
    let row = (size.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("texture readback"),
        size: u64::from(row) * u64::from(size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: if texture.format().has_depth_aspect() {
                wgpu::TextureAspect::DepthOnly
            } else {
                wgpu::TextureAspect::All
            },
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([enc.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = readback.slice(..).get_mapped_range().unwrap();
    bytes
        .chunks_exact(row as usize)
        .flat_map(|row| bytemuck::pod_collect_to_vec::<u8, u32>(&row[..size.width as usize * 4]))
        .collect()
}

/// The id Tier 1 drew at each pixel; `None` where its depth is still the cleared one, which is all
/// that tells that it drew nothing there.
pub fn tier1_ids(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    targets: &VgTargets,
) -> Vec<Option<u32>> {
    texels(device, queue, &targets.vis)
        .into_iter()
        .zip(texels(device, queue, &targets.depth))
        .map(|(id, depth)| (depth != 0).then_some(id))
        .collect()
}

/// How many software keys (`depth bits << 32 | id`) differ between two kernels: another triangle,
/// or its depth by more than a few roundings (an adapter may fuse or reorder either kernel's
/// sums). With it the largest difference in depth, in roundings, where the triangle is the same.
pub fn keys_that_differ(a: &[u64], b: &[u64]) -> (usize, u64) {
    let (mut differ, mut most) = (0, 0);
    for (&a, &b) in a.iter().zip(b) {
        let same = a as u32 == b as u32;
        let depth = (a >> 32).abs_diff(b >> 32);
        differ += usize::from(!same || depth > 4);
        if same {
            most = most.max(depth);
        }
    }
    (differ, most)
}
