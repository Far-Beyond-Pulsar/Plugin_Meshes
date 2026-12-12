//! An atlas that goes up in slices: the same texels as in one write, no more
//! than the budget in a call, the host's copy released with the last slice,
//! and one set of textures for every renderer on the device.
//!
//! Needs a GPU; skipped without one.

use std::sync::Arc;

use common::device;
use glam::Vec3;
use helio_impostor_format::{Impostor, ImpostorDesc, ViewMapping, MAPS};
use helio_pass_impostor::{
    live_atlases, release_idle_atlases_at, AtlasGpu, AtlasKey, AtlasTexels, RETAIN_IDLE,
};

mod common;

fn atlas() -> Impostor {
    let desc = ImpostorDesc {
        mapping: ViewMapping::Sphere,
        grid: 3,
        frame: [8, 8],
        square: 8,
        mips: 2,
        center: Vec3::ZERO,
        radius: 1.0,
        bounds_min: -Vec3::ONE,
        bounds_max: Vec3::ONE,
    };
    let levels = (0..desc.mips)
        .map(|level| {
            std::array::from_fn(|map| {
                (0..desc.level_texels(level))
                    .map(|i| {
                        [
                            (i % 251) as u8,
                            (i / 251) as u8,
                            level as u8,
                            map as u8 + 1,
                        ]
                    })
                    .collect()
            })
        })
        .collect();
    Impostor { desc, levels }
}

/// A level of a map as the GPU holds it.
fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gpu: &AtlasGpu,
    map: usize,
    level: u32,
) -> Vec<[u8; 4]> {
    let [width, height] = gpu.desc().level_size(level);
    // Rows are padded to 256 bytes.
    let padded = (width * 4).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(padded * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu.textures()[map],
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let mut texels = Vec::new();
    for row in 0..height as usize {
        let start = row * padded as usize;
        let bytes = &data[start..start + width as usize * 4];
        texels.extend(bytes.chunks_exact(4).map(|t| [t[0], t[1], t[2], t[3]]));
    }
    texels
}

#[test]
fn slices_make_the_same_textures_as_one_write_and_release_the_texels() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let impostor = atlas();
    let texels = Arc::new(AtlasTexels::raw(&impostor));
    let gpu = AtlasGpu::new(&device, &queue, texels.clone(), "staged", None);
    assert_eq!(Arc::strong_count(&texels), 2, "the atlas holds the texels");
    assert!(!gpu.is_complete());

    // A budget of a third of the atlas: several calls, each within it.
    let budget = texels.bytes() / 3;
    let mut calls = 0;
    while !gpu.is_complete() {
        let written = gpu.advance(&queue, budget);
        assert!(written > 0 && written <= budget, "{written} of {budget}");
        calls += 1;
        assert!(calls < 100, "it finishes");
    }
    assert!(calls >= 3);
    assert_eq!(gpu.advance(&queue, budget), 0, "nothing more goes up");
    assert_eq!(Arc::strong_count(&texels), 1, "the texels are released");

    for level in 0..texels.desc.mips {
        for map in 0..MAPS {
            assert_eq!(
                read(&device, &queue, &gpu, map, level),
                impostor.levels[level as usize][map],
                "map {map} level {level}"
            );
        }
    }
}

#[test]
fn no_budget_uploads_everything_in_one_call() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let texels = Arc::new(AtlasTexels::raw(&atlas()));
    let gpu = AtlasGpu::new(&device, &queue, texels.clone(), "all at once", None);
    assert_eq!(gpu.advance(&queue, 0), texels.bytes());
    assert!(gpu.is_complete());
}

#[test]
fn a_key_finds_the_textures_already_on_the_device_and_a_version_does_not() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let key = AtlasKey {
        content: 0x5eed_0001,
        version: 1,
    };
    assert!(AtlasGpu::shared(&device, key).is_none());
    let first = AtlasGpu::new(&device, &queue, Arc::new(AtlasTexels::raw(&atlas())), "shared", Some(key));
    let found = AtlasGpu::shared(&device, key).expect("found");
    assert!(Arc::ptr_eq(&first, &found));
    assert!(AtlasGpu::shared(&device, AtlasKey { version: 2, ..key }).is_none());
    assert_eq!(
        live_atlases().iter().filter(|a| a.key == key).count(),
        1,
        "one copy a device however many renderers hold it"
    );
    drop((first, found));
    // The textures are kept for a renderer rebuilt within the retention window...
    let now = std::time::Instant::now();
    release_idle_atlases_at(RETAIN_IDLE, now);
    release_idle_atlases_at(RETAIN_IDLE, now + RETAIN_IDLE / 2);
    assert!(AtlasGpu::shared(&device, key).is_some(), "found again within the window");
    // ...and go once nobody has held them for the whole window.
    release_idle_atlases_at(RETAIN_IDLE, now + RETAIN_IDLE * 2);
    assert!(AtlasGpu::shared(&device, key).is_none(), "gone after the window");
    assert!(live_atlases().iter().all(|a| a.key != key));
}
