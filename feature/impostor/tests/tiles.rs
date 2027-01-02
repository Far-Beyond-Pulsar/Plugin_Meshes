//! Skipping empty tiles drops no hit. The march only takes a ray through the
//! tiles its atlas's occupancy marks, so the occupancy has to hold every
//! texel a march could meet, at every resolution the streaming can have
//! resident: checked against the bake's own texels, and ray for ray against
//! the same atlas before its occupancy is built.

use std::sync::Arc;

use common::{bake, device, Paint};
use glam::{Vec2, Vec3, Vec4};
use helio_core::CommandRecorder;
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::{Impostor, ImpostorDesc, ViewMapping, MAP_DEPTH};
use helio_pass_impostor::{
    coarsest_base, AtlasGpu, AtlasTexels, BatchRay, BatchTracer, ImpostorAtlas, TileBuilder,
};

mod common;

/// `IMPOSTOR_TILE_SIDE` and `IMPOSTOR_TILE_SEGMENT` of `impostor_views.wgsl`
/// (`tiles.rs` checks them against the shader).
const TILE_SIDE: u32 = 32;
const TILE_SEGMENT: u32 = 8;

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
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    bytemuck::pod_collect_to_vec(
        &readback
            .slice(..)
            .get_mapped_range()
            .expect("mapped")
            .to_vec(),
    )
}

/// Small clumps far apart and a thin upright card: mostly empty views.
fn sparse_bake(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    resolution: u32,
    supersample: u32,
) -> Impostor {
    let mut state = 17u32;
    let mut next = move || random(&mut state) * 2.0 - 1.0;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut materials = Vec::new();
    for centre in [
        Vec3::new(-0.8, 1.6, 0.3),
        Vec3::new(0.9, 0.4, -0.6),
        Vec3::new(0.2, 1.0, 0.9),
    ] {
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
        [
            Vec3::new(-0.02, 0.0, 0.0),
            Vec3::new(0.02, 0.0, 0.0),
            Vec3::new(0.02, 1.5, 0.0),
        ],
        [
            Vec3::new(-0.02, 0.0, 0.0),
            Vec3::new(0.02, 1.5, 0.0),
            Vec3::new(-0.02, 1.5, 0.0),
        ],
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
        colors: &[],
        indices: &indices,
        materials: &materials,
    };
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 8,
        resolution,
        supersample,
        occlusion_rays: 0,
        ..Default::default()
    };
    bake(
        device,
        queue,
        &mesh,
        &[Paint {
            colour: [0.3, 0.6, 0.2],
            hole: false,
        }],
        &options,
    )
}

/// Rays at the mesh from all round, through `desc`'s levels in turn.
fn rays(desc: &ImpostorDesc) -> Vec<BatchRay> {
    let mut state = 5u32;
    (0..100_000u32)
        .map(|i| {
            let mut next = || random(&mut state);
            let y = 2.0 * next() - 1.0;
            let a = std::f32::consts::TAU * next();
            let r = (1.0 - y * y).sqrt();
            let from = Vec3::new(r * a.cos(), y, r * a.sin());
            let target =
                desc.center + (Vec3::new(next(), next(), next()) * 2.0 - 1.0) * (1.1 * desc.radius);
            let origin = desc.center + from * (3.0 * desc.radius);
            BatchRay {
                origin: origin.to_array(),
                level: i % desc.mips,
                direction: (target - origin).normalize().to_array(),
                pad: 0,
                xi: [next(), next(), next(), next()],
            }
        })
        .collect()
}

fn build(device: &wgpu::Device, queue: &wgpu::Queue, builder: &TileBuilder, atlas: &ImpostorAtlas) {
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut cmds = CommandRecorder::from_encoder(&mut encoder);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        assert!(builder.record(device, &mut pass, atlas.gpu()));
        assert!(
            !builder.record(device, &mut pass, atlas.gpu()),
            "built once"
        );
    }
    queue.submit([encoder.finish()]);
}

/// Every texel of the bake with coverage a march could meet (its solid test
/// is above 0.02, its lowest threshold 0.03) is in every tile its square
/// touches, and its depth in that tile's segment's range. `tiles` is the
/// occupancy of the atlas whose finest level is the bake's level `base`.
/// Returns the covered texels checked.
fn assert_holds_the_bake(
    tiles: &[u32],
    impostor: &Impostor,
    desc: &ImpostorDesc,
    base: u32,
) -> u64 {
    let views = desc.grid * desc.grid;
    let rows = desc.mips * views * TILE_SIDE;
    let mut covered = 0;
    for level in 0..desc.mips {
        let texels = &impostor.levels[(base + level) as usize][MAP_DEPTH];
        let [width, _] = desc.level_size(level);
        let [w, h] = desc.frame.map(|side| side >> level);
        for view in 0..views {
            let (cx, cy) = (view % desc.grid, view / desc.grid);
            for y in 0..h {
                for x in 0..w {
                    let [depth, coverage, ..] =
                        texels[((cy * h + y) * width + cx * w + x) as usize];
                    if f32::from(coverage) / 255.0 <= 0.02 {
                        continue;
                    }
                    covered += 1;
                    for row in y * TILE_SIDE / h..((y + 1) * TILE_SIDE).div_ceil(h) {
                        let at = (level * views + view) * TILE_SIDE + row;
                        for column in x * TILE_SIDE / w..((x + 1) * TILE_SIDE).div_ceil(w) {
                            assert!(
                                tiles[(1 + at) as usize] & (1 << column) != 0,
                                "base {base} level {level} view {view}: texel {x},{y} is not in tile {column},{row}"
                            );
                            let segment = column / TILE_SEGMENT;
                            let range = tiles[(1 + rows + 2 * at + segment / 2) as usize]
                                >> (16 * (segment & 1));
                            let (far, near) = (range & 0xff, (range >> 8) & 0xff);
                            assert!(
                                far <= u32::from(depth) && u32::from(depth) <= near,
                                "base {base} level {level} view {view}: depth {depth} of texel {x},{y} outside {far}..{near}"
                            );
                        }
                    }
                }
            }
        }
    }
    covered
}

#[test]
fn every_streamed_resolution_s_occupancy_holds_the_bake() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let impostor = sparse_bake(&device, &queue, 256, 1);
    let full = AtlasTexels::raw(&impostor);
    let coarsest = coarsest_base(&impostor.desc);
    assert!(coarsest >= 2, "the atlas streams: {:?}", impostor.desc);
    let tracer = BatchTracer::new(&device);
    let builder = TileBuilder::new(&device);
    for base in 0..=coarsest {
        // What the streaming uploads for this resolution.
        let texels = full.from_level(base);
        let desc = texels.desc;
        let gpu = AtlasGpu::new(&device, &queue, Arc::new(texels), "", None);
        gpu.advance(&queue, 0);
        let atlas = ImpostorAtlas::bind(&device, tracer.atlas_layout(), gpu);
        let rays = rays(&desc);
        let (marched, _) = tracer.trace(&device, &queue, &atlas, &rays);

        build(&device, &queue, &builder, &atlas);
        let tiles = words(&device, &queue, atlas.gpu().tiles());
        assert_eq!(tiles[0], 1, "built");
        let covered = assert_holds_the_bake(&tiles, &impostor, &desc, base);
        assert!(covered > 0);

        let (skipped, _) = tracer.trace(&device, &queue, &atlas, &rays);
        let hits = marched.iter().filter(|h| h.hit != 0).count();
        let dropped = marched
            .iter()
            .zip(&skipped)
            .filter(|(a, b)| a.hit != 0 && bytemuck::bytes_of(*a) != bytemuck::bytes_of(*b))
            .count();
        println!("base {base}: {covered} covered texels, {hits} hits, {dropped} lost or moved");
        assert!(hits > 500);
        assert_eq!(dropped, 0, "base {base}: the occupancy lost or moved a hit");
    }
}

#[test]
fn a_built_occupancy_changes_no_hit() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let impostor = sparse_bake(&device, &queue, 128, 2);
    let tracer = BatchTracer::new(&device);
    let atlas = ImpostorAtlas::new(&device, &queue, tracer.atlas_layout(), &impostor, "");
    let rays = rays(&impostor.desc);
    let (marched, _) = tracer.trace(&device, &queue, &atlas, &rays);

    build(&device, &queue, &TileBuilder::new(&device), &atlas);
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
