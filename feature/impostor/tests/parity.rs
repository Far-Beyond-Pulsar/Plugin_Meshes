//! The WGSL march against the CPU reference, ray for ray: the same atlas, the
//! same rays and the same random values.

use common::{device, Paint};
use glam::{Vec2, Vec3, Vec4};
use helio_impostor_bake::reference::{sample, Reconstruction, SHELL};
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::{Impostor, ViewMapping};
use helio_pass_impostor::{BatchRay, BatchTracer, ImpostorAtlas, MARCH_WGSL};

mod common;

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// Clumps of small triangles: foliage's shape, in six materials.
fn clumps(device: &wgpu::Device, queue: &wgpu::Queue) -> Impostor {
    let mut state = 11u32;
    let mut next = move || random(&mut state) * 2.0 - 1.0;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut materials = Vec::new();
    for clump in 0..6u32 {
        let centre = Vec3::new(next(), next() * 0.7 + 1.0, next());
        for _ in 0..250 {
            let a = centre + Vec3::new(next(), next(), next()) * 0.35;
            let b = a + Vec3::new(next(), next(), next()) * 0.12;
            let c = a + Vec3::new(next(), next(), next()) * 0.12;
            let n = (b - a).cross(c - a).normalize_or(Vec3::Y);
            positions.extend([a, b, c]);
            normals.extend([n; 3]);
            materials.push(clump);
        }
    }
    let uvs = vec![Vec2::ZERO; positions.len()];
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let tangents = vec![Vec4::ZERO; positions.len()];
    let mesh = Mesh {
        tangents: &tangents,
        colors: &[],
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        indices: &indices,
        materials: &materials,
    };
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 8,
        resolution: 128,
        supersample: 2,
        occlusion_rays: 2,
        ..Default::default()
    };
    let paints: Vec<Paint> = (0..6)
        .map(|k| Paint {
            colour: [0.2 + 0.1 * k as f32, 0.8 - 0.1 * k as f32, 0.4],
            hole: false,
        })
        .collect();
    common::bake(device, queue, &mesh, &paints, &options)
}

#[test]
fn the_shader_is_valid_and_agrees_on_the_hidden_depth() {
    let module = naga::front::wgsl::parse_str(&BatchTracer::shader_source()).expect("WGSL");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("valid WGSL");
    // The hidden depth is a pipeline constant (`impostors.depth_shell`) whose default
    // is the reference's.
    assert!(MARCH_WGSL.contains(&format!("override IMPOSTOR_SHELL: f32 = {SHELL:?};")));
}

#[test]
fn the_gpu_march_matches_the_cpu_reference() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let impostor = clumps(&device, &queue);
    let desc = impostor.desc;
    let tracer = BatchTracer::new(&device);
    let atlas = ImpostorAtlas::new(&device, &queue, tracer.atlas_layout(), &impostor, "");

    let mut state = 5u32;
    let rays: Vec<BatchRay> = (0..40_000)
        .map(|i| {
            let mut next = || random(&mut state);
            let y = 2.0 * next() - 1.0;
            let a = std::f32::consts::TAU * next();
            let r = (1.0 - y * y).sqrt();
            let from = Vec3::new(r * a.cos(), y, r * a.sin());
            let target =
                desc.center + (Vec3::new(next(), next(), next()) * 2.0 - 1.0) * (0.6 * desc.radius);
            let origin = desc.center + from * (3.0 * desc.radius);
            BatchRay {
                origin: origin.to_array(),
                level: (i % 2) as u32,
                direction: (target - origin).normalize().to_array(),
                pad: 0,
                xi: [next(), next(), next(), next()],
            }
        })
        .collect();
    let (hits, _) = tracer.trace(&device, &queue, &atlas, &rays);

    // The march is bounded by each view's content, as the runtime uploads it.
    let bounds = helio_impostor_format::frame_bounds(&impostor);
    let (mut cpu_hits, mut disagreed, mut both, mut close) = (0u32, 0u32, 0u32, 0u32);
    for (ray, hit) in rays.iter().zip(&hits) {
        let cpu = sample(
            &impostor,
            &bounds,
            ray.level,
            Reconstruction::Stochastic,
            Vec3::from_array(ray.origin),
            Vec3::from_array(ray.direction),
            ray.xi,
        );
        cpu_hits += cpu.is_some() as u32;
        disagreed += (cpu.is_some() != (hit.hit != 0)) as u32;
        if let (Some(cpu), 1) = (cpu, hit.hit) {
            both += 1;
            close += ((cpu.t - hit.t).abs() < 0.01 * desc.radius
                && (cpu.albedo - Vec3::from_array(hit.albedo))
                    .abs()
                    .max_element()
                    < 0.03
                && cpu.normal.dot(Vec3::from_array(hit.normal)) > 0.99) as u32;
        }
    }
    println!("{cpu_hits} CPU hits, {disagreed} rays disagree on hit, {close}/{both} close");
    assert!(cpu_hits > 4000);
    // Texture filtering weights are quantised on the GPU, so rays at a
    // silhouette or a threshold may fall either side.
    assert!(disagreed < rays.len() as u32 / 100);
    assert!(close > both - both / 50);
}
