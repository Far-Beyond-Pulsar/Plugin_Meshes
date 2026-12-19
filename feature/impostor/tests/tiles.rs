//! Skipping empty tiles changes no hit: the same rays against the same atlas
//! before and after its occupancy is built, bit for bit, on a sparse mesh
//! where many rays are rejected.

use common::{bake, device, Paint};
use glam::{Vec2, Vec3, Vec4};
use helio_core::CommandRecorder;
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::ViewMapping;
use helio_pass_impostor::{BatchRay, BatchTracer, ImpostorAtlas, TileBuilder};

mod common;

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// The occupancy buffer's words.
fn words(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    bytemuck::pod_collect_to_vec(&readback.slice(..).get_mapped_range().expect("mapped").to_vec())
}

#[test]
fn a_built_occupancy_changes_no_hit() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    // Small clumps far apart and a thin upright card: mostly empty views.
    let mut state = 17u32;
    let mut next = move || random(&mut state) * 2.0 - 1.0;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut materials = Vec::new();
    for centre in [Vec3::new(-0.8, 1.6, 0.3), Vec3::new(0.9, 0.4, -0.6), Vec3::new(0.2, 1.0, 0.9)] {
        for _ in 0..120 {
            let a = centre + Vec3::new(next(), next(), next()) * 0.2;
            let b = a + Vec3::new(next(), next(), next()) * 0.1;
            let c = a + Vec3::new(next(), next(), next()) * 0.1;
            positions.extend([a, b, c]);
            normals.extend([(b - a).cross(c - a).normalize_or(Vec3::Y); 3]);
            materials.push(0);
        }
    }
    for [a, b, c] in [
        [Vec3::new(-0.02, 0.0, 0.0), Vec3::new(0.02, 0.0, 0.0), Vec3::new(0.02, 1.5, 0.0)],
        [Vec3::new(-0.02, 0.0, 0.0), Vec3::new(0.02, 1.5, 0.0), Vec3::new(-0.02, 1.5, 0.0)],
    ] {
        positions.extend([a, b, c]);
        normals.extend([Vec3::Z; 3]);
        materials.push(0);
    }
    let uvs = vec![Vec2::ZERO; positions.len()];
    let tangents = vec![Vec4::ZERO; positions.len()];
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        tangents: &tangents,
        indices: &indices,
        materials: &materials,
    };
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 8,
        resolution: 128,
        supersample: 2,
        occlusion_rays: 0,
        ..Default::default()
    };
    let impostor = bake(&device, &queue, &mesh, &[Paint { colour: [0.3, 0.6, 0.2], hole: false }], &options);
    let desc = impostor.desc;
    let tracer = BatchTracer::new(&device);
    let atlas = ImpostorAtlas::new(&device, &queue, tracer.atlas_layout(), &impostor, "");

    let mut state = 5u32;
    let rays: Vec<BatchRay> = (0..100_000u32)
        .map(|i| {
            let mut next = || random(&mut state);
            let y = 2.0 * next() - 1.0;
            let a = std::f32::consts::TAU * next();
            let r = (1.0 - y * y).sqrt();
            let from = Vec3::new(r * a.cos(), y, r * a.sin());
            let target = desc.center + (Vec3::new(next(), next(), next()) * 2.0 - 1.0) * (1.1 * desc.radius);
            let origin = desc.center + from * (3.0 * desc.radius);
            BatchRay {
                origin: origin.to_array(),
                level: i % desc.mips,
                direction: (target - origin).normalize().to_array(),
                pad: 0,
                xi: [next(), next(), next(), next()],
            }
        })
        .collect();
    let (marched, _) = tracer.trace(&device, &queue, &atlas, &rays);

    let builder = TileBuilder::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut cmds = CommandRecorder::from_encoder(&mut encoder);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        assert!(builder.record(&device, &mut pass, atlas.gpu()));
        assert!(!builder.record(&device, &mut pass, atlas.gpu()), "built once");
    }
    queue.submit([encoder.finish()]);
    let tiles = words(&device, &queue, atlas.gpu().tiles());
    assert_eq!(tiles[0], 1, "built");
    let empty = tiles[1..].iter().filter(|row| **row == 0).count();
    println!("{empty} of {} tile rows empty", tiles.len() - 1);
    assert!(empty > 0, "nothing to skip");
    assert!(tiles[1..].iter().any(|row| *row != 0 && *row != u32::MAX));

    let (skipped, _) = tracer.trace(&device, &queue, &atlas, &rays);
    let hits = marched.iter().filter(|h| h.hit != 0).count();
    let differ = marched
        .iter()
        .zip(&skipped)
        .filter(|(a, b)| bytemuck::bytes_of(*a) != bytemuck::bytes_of(*b))
        .count();
    println!("{hits} hits, {differ} rays differ");
    assert!(hits > 500);
    assert_eq!(differ, 0, "an occupied tile was skipped");
}
