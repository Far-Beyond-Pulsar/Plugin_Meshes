//! The march's skip grids (`helio_impostor_format::CoarseDepth`) on a baked atlas: the CPU reference
//! and the device's march each answer every ray the same, bit for bit, with the grids and without,
//! and with the grids they read less. Needs a GPU (the bake); skipped without one.

use std::sync::Arc;

use common::{bake, device, Paint};
use glam::{Vec2, Vec3, Vec4};
use helio_impostor_bake::reference::check_skip;
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::{frame_bounds, CoarseDepth, Impostor, ViewMapping};
use helio_pass_impostor::{AtlasGpu, AtlasTexels, BatchRay, BatchTracer, ImpostorAtlas};

mod common;

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// A crown of leaf cards over a trunk, and beside it a second, smaller crown: views with empty space
/// between and around what they hold.
fn crowns(device: &wgpu::Device, queue: &wgpu::Queue, mapping: ViewMapping) -> Impostor {
    let mut state = 23u32;
    let mut next = move || random(&mut state) * 2.0 - 1.0;
    let (mut positions, mut normals) = (Vec::new(), Vec::new());
    let mut card = |centre: Vec3, a: Vec3, b: Vec3| {
        let normal = a.cross(b).normalize_or(Vec3::Y);
        for corner in [centre - a - b, centre + a - b, centre + a + b, centre - a - b, centre + a + b, centre - a + b] {
            positions.push(corner);
            normals.push(normal);
        }
    };
    for (centre, size, cards) in [(Vec3::new(0.0, 7.0, 0.0), Vec3::new(3.5, 3.0, 3.0), 500), (Vec3::new(4.5, 3.0, 1.0), Vec3::splat(1.2), 120)] {
        for _ in 0..cards {
            let offset = Vec3::new(next(), next(), next());
            if offset.length() > 1.0 {
                continue;
            }
            let a = Vec3::new(next(), next(), next()).normalize_or(Vec3::X) * 0.35;
            let b = a.cross(Vec3::new(next(), next(), next())).normalize_or(Vec3::Z) * 0.35;
            card(centre + offset * size, a, b);
        }
    }
    card(Vec3::new(0.0, 2.5, 0.0), Vec3::new(0.25, 0.0, 0.0), Vec3::new(0.0, 2.5, 0.0));
    card(Vec3::new(0.0, 2.5, 0.0), Vec3::new(0.0, 0.0, 0.25), Vec3::new(0.0, 2.5, 0.0));
    let uvs = vec![Vec2::ZERO; positions.len()];
    let tangents = vec![Vec4::ZERO; positions.len()];
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let materials = vec![0u32; positions.len() / 3];
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        tangents: &tangents,
        indices: &indices,
        materials: &materials,
    };
    let options = BakeOptions {
        mapping,
        grid: 8,
        resolution: 128,
        supersample: 2,
        occlusion_rays: 0,
        ..Default::default()
    };
    bake(device, queue, &mesh, &[Paint { colour: [0.2, 0.5, 0.15], hole: false }], &options)
}

/// Rays from all around the atlas's sphere, inside it too, towards points of its box, over its levels.
fn rays(impostor: &Impostor, count: u32) -> Vec<BatchRay> {
    let desc = impostor.desc;
    let mut state = 5u32;
    (0..count)
        .map(|i| {
            let mut next = || random(&mut state);
            let y = 2.0 * next() - 1.0;
            let a = std::f32::consts::TAU * next();
            let r = (1.0 - y * y).sqrt();
            let origin = desc.center + Vec3::new(r * a.cos(), y, r * a.sin()) * (desc.radius * (0.3 + 4.0 * next()));
            let target = desc.bounds_min + (desc.bounds_max - desc.bounds_min) * Vec3::new(next(), next(), next());
            BatchRay {
                origin: origin.to_array(),
                level: i % desc.mips,
                direction: (target - origin).normalize_or(Vec3::NEG_Y).to_array(),
                pad: 0,
                xi: [next(), next(), next(), next()],
            }
        })
        .collect()
}

#[test]
fn the_reference_march_answers_the_same_with_a_baked_atlas_s_skip_grids() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    for mapping in [ViewMapping::Hemisphere, ViewMapping::Sphere] {
        let impostor = crowns(&device, &queue, mapping);
        let coarse = CoarseDepth::of(&impostor);
        // The texels a renderer uploads carry the same grids.
        assert_eq!(AtlasTexels::raw(&impostor).with_coarse().coarse.as_ref(), Some(&coarse));
        let found = check_skip(&impostor, &frame_bounds(&impostor), &coarse, 1_000_000, 11)
            .unwrap_or_else(|error| panic!("{mapping:?}: {error}"));
        println!(
            "{mapping:?}: {found:?}; {:.2} of the atlas reads left, {} KiB of grids beside {} KiB of RGBA8 texels",
            found.samples_skipping as f64 / found.samples_plain.max(1) as f64,
            coarse.bytes() / 1024,
            impostor.bytes() / 1024
        );
        assert!(found.hits > found.rays / 50, "{found:?}");
        assert!(found.samples_skipping < found.samples_plain, "{found:?}");
        assert!(found.dismissed > 0, "{found:?}");
    }
}

#[test]
fn the_device_s_march_answers_the_same_with_the_skip_grids_on_off_and_absent() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let impostor = crowns(&device, &queue, ViewMapping::Hemisphere);
    let tracer = BatchTracer::new(&device);
    let bind = |texels: AtlasTexels| {
        let gpu = AtlasGpu::new(&device, &queue, Arc::new(texels), "skip test", None);
        gpu.advance(&queue, 0);
        ImpostorAtlas::bind(&device, tracer.atlas_layout(), gpu)
    };
    let without = bind(AtlasTexels::raw(&impostor));
    let with = bind(AtlasTexels::raw(&impostor).with_coarse());
    assert_eq!(without.gpu().coarse_bytes(), 0);
    assert!(with.gpu().coarse_bytes() > 0);
    let rays = rays(&impostor, 400_000);
    let trace = |atlas: &ImpostorAtlas| {
        let (hits, ms) = tracer.trace(&device, &queue, atlas, &rays);
        (bytemuck::cast_slice::<_, u8>(&hits).to_vec(), hits.iter().filter(|hit| hit.hit != 0).count(), ms)
    };
    let (plain, hits, plain_ms) = trace(&without);
    let (skipping, _, skipping_ms) = trace(&with);
    println!("{hits} of {} rays hit; {plain_ms:?} ms without the grids, {skipping_ms:?} ms with", rays.len());
    assert!(hits > rays.len() / 50, "{hits} hits");
    let differing = plain.chunks_exact(48).zip(skipping.chunks_exact(48)).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "rays answered differently with the skip grids");
    // The live setting: off reads every sample, on again skips, the answers never move.
    with.gpu().set_coarse_skip(&queue, false);
    assert!(trace(&with).0 == plain, "the setting off");
    with.gpu().set_coarse_skip(&queue, true);
    assert!(trace(&with).0 == plain, "the setting on again");
    // An atlas without grids takes the setting as nothing.
    without.gpu().set_coarse_skip(&queue, true);
    assert!(trace(&without).0 == plain);
}
