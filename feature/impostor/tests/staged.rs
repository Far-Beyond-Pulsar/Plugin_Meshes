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
    live_atlases, release_idle_atlases_at, AtlasGpu, AtlasKey, AtlasMap, AtlasTexels, TexelFormat,
    RETAIN_IDLE,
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
        emissive: 0.0,
        light_through: Default::default(),
    };
    let levels = (0..desc.mips)
        .map(|level| {
            std::array::from_fn(|map| {
                (0..desc.level_texels(level))
                    .map(|i| [(i % 251) as u8, (i / 251) as u8, level as u8, map as u8 + 1])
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
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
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
    let first = AtlasGpu::new(
        &device,
        &queue,
        Arc::new(AtlasTexels::raw(&atlas())),
        "shared",
        Some(key),
    );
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
    assert!(
        AtlasGpu::shared(&device, key).is_some(),
        "found again within the window"
    );
    // ...and go once nobody has held them for the whole window.
    release_idle_atlases_at(RETAIN_IDLE, now + RETAIN_IDLE * 2);
    assert!(
        AtlasGpu::shared(&device, key).is_none(),
        "gone after the window"
    );
    assert!(live_atlases().iter().all(|a| a.key != key));
}

/// The raw bytes of a mip of a texture of the atlas, rows unpadded: texels or
/// blocks.
fn read_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    format: TexelFormat,
    mip: u32,
    [width, height]: [u32; 2],
) -> Vec<u8> {
    let (columns, rows) = (width / format.block(), height / format.block());
    let tight = columns * format.unit_bytes();
    let padded = tight.next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(padded * rows),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: mip,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(rows),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    data.chunks_exact(padded as usize)
        .flat_map(|row| row[..tight as usize].iter().copied())
        .collect()
}

/// A device that samples BC, as the editor's does where the card can.
fn bc_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
        ..Default::default()
    }))
    .ok()
}

/// Block compressed as the host uploads it: the material map a level down.
/// The blocks are any bytes: only their place is checked.
fn compressed() -> AtlasTexels {
    let desc = ImpostorDesc {
        frame: [16, 16],
        square: 16,
        grid: 2,
        ..atlas().desc
    };
    let maps = std::array::from_fn(|map| {
        let format = if map == 1 || map == 2 {
            TexelFormat::Bc5
        } else {
            TexelFormat::Bc7
        };
        let first_level = u32::from(map == 3);
        AtlasMap {
            format,
            first_level,
            levels: (first_level..desc.mips)
                .map(|level| {
                    let [w, h] = desc.level_size(level);
                    (0..(w / 4 * h / 4 * 16))
                        .map(|i| (i * 7 + level * 31 + map as u32 * 59) as u8)
                        .collect()
                })
                .collect(),
        }
    });
    AtlasTexels {
        desc,
        bounds: Vec::new(),
        maps,
    }
}

#[test]
fn compressed_slices_put_every_block_in_its_place() {
    let Some((device, queue)) = bc_device() else {
        common::skipped("no GPU that samples BC");
        return;
    };
    let texels = Arc::new(compressed());
    texels.validate().unwrap();
    let gpu = AtlasGpu::new(&device, &queue, texels.clone(), "compressed", None);
    // A row of blocks at a time, about.
    let budget = 512;
    let mut calls = 0;
    while !gpu.is_complete() {
        assert!(gpu.advance(&queue, budget) > 0);
        calls += 1;
        assert!(calls < 1000, "it finishes");
    }
    assert!(calls > 4);
    assert_eq!(Arc::strong_count(&texels), 1, "the texels are released");
    for (map, held) in texels.maps.iter().enumerate() {
        for (mip, level) in held.levels.iter().enumerate() {
            let size = texels.desc.level_size(held.first_level + mip as u32);
            let read = read_bytes(
                &device,
                &queue,
                &gpu.textures()[map],
                held.format,
                mip as u32,
                size,
            );
            assert_eq!(&read, level, "map {map} mip {mip}");
        }
    }
}

#[test]
fn an_atlas_left_off_its_finest_levels_uploads_the_rest() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let mut whole = atlas();
    whole.desc = ImpostorDesc {
        grid: 1,
        frame: [256, 256],
        square: 256,
        mips: 3,
        ..whole.desc
    };
    whole.levels = (0..3u32)
        .map(|level| {
            std::array::from_fn(|map| {
                (0..whole.desc.level_texels(level))
                    .map(|i| [(i % 251) as u8, (i / 251) as u8, level as u8, map as u8])
                    .collect()
            })
        })
        .collect();
    let coarse = Arc::new(AtlasTexels::raw(&whole).from_level(2));
    let gpu = AtlasGpu::new(&device, &queue, coarse.clone(), "coarse", None);
    while !gpu.is_complete() {
        assert!(gpu.advance(&queue, coarse.bytes() / 3) > 0);
    }
    assert_eq!(gpu.desc().square, 64);
    for map in 0..MAPS {
        assert_eq!(
            read(&device, &queue, &gpu, map, 0),
            whole.levels[2][map],
            "map {map}"
        );
    }
}
