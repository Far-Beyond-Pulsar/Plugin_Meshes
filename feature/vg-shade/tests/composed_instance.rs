//! A composed instance (`helio_vg_format::composed`) whose part is enlarged,
//! moving under a moving camera: its motion vectors and normals, against the CPU
//! twin of the part's placement (`composed::part_placed`, what the raster
//! applies). The shade takes the enlargement without asking whether the part
//! survives, solves the pixel's barycentrics itself and carries both frames'
//! positions; a slip in any of them moves the vectors, which the upscaler
//! follows. Skips (passes) when no adapter is available.

mod common;

use common::*;
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use helio_pass_vg_shade::{
    cpu_ref, VgShade, VgShadeGlobals, VgShadeInputs, VgShadeTargets, VgVisibleCluster,
};
use helio_vg_format::composed::{
    part_placed, part_rank, ComposedHeader, ComposedPart, ROW_PARTS_WORD, ROW_RANK_WORD,
};
use helio_vg_format::{vis_pack, GpuVgInstance, INST_COMPOSED, INST_PUBLISHED};
use wgpu::util::DeviceExt;

/// `MP_KIND_NEEDLE | MP_KIND_FOLIAGE`: enlarged across its axis only.
const NEEDLE_FOLIAGE: u32 = 1 | 4;
/// The words of a row's previous transform.
const ROW_PREV_TRANSFORM: usize = 20;

#[test]
fn an_enlarged_part_keeps_exact_motion_and_normals() {
    let Some(gpu) = gpu() else { return };
    let device = &gpu.device;
    let init = |label: &str, data: &[u8], usage: wgpu::BufferUsages| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let (w, h) = (N as f32, N as f32);
    let size = Vec2::new(w, h);

    // ── both frames' cameras and transforms ──
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let vp = proj * view;
    let prev_vp = proj * Mat4::from_translation(Vec3::new(0.03, -0.02, 0.0));
    let cam = helio_core::GpuCameraUniforms::new(
        view,
        proj,
        Vec3::ZERO,
        0.1,
        100.0,
        0,
        [0.0; 2],
        prev_vp,
    );
    let camera = init("camera", bytemuck::cast_slice(&[cam, cam]), storage);
    let rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.2, -0.3, 0.4);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.2),
        rotation,
        Vec3::new(0.1, -0.05, -3.0),
    );
    let prev_transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.2),
        rotation,
        Vec3::new(0.17, -0.11, -3.05),
    );

    // ── the part: small enough on screen to be thinned, and kept by its rank ──
    let axis = Vec3::new(0.6, 0.0, 0.8);
    let part = ComposedPart {
        centre: [0.02, -0.01, 0.03],
        radius: 0.06,
        axis: axis.to_array(),
        tube_radius: 0.0,
        piece: 7,
        kind: NEEDLE_FOLIAGE,
        level_widen: 1.0,
        exponents: 0,
    };
    let header = ComposedHeader {
        // `MpTuning`: only the foliage rule acts.
        tuning: [0.5, 1.0, 4.0, 3.0, 0.0, 32.0, 16.0, 0.0],
        ..Default::default()
    };
    // Rank 0: drawn at any density.
    let offset = part_rank(part.piece, 0).wrapping_neg();
    let placed = part_placed(
        &header,
        offset,
        &part,
        &transform.to_cols_array_2d(),
        &vp.to_cols_array_2d(),
        h,
    )
    .expect("a part of rank 0 is drawn");
    let enlarge = Mat4::from_cols_array_2d(&[
        [placed[0][0], placed[1][0], placed[2][0], 0.0],
        [placed[0][1], placed[1][1], placed[2][1], 0.0],
        [placed[0][2], placed[1][2], placed[2][2], 0.0],
        [placed[0][3], placed[1][3], placed[2][3], 1.0],
    ]);
    let across = enlarge.transform_vector3(Vec3::Y).length();
    let along = enlarge.transform_vector3(axis).length();
    assert!(
        across > 1.2 && (along - 1.0).abs() < 1e-3,
        "the part must be enlarged across its axis: {across} / {along}"
    );

    // ── one cluster holding the part (its rows: the cluster's own, the part's) ──
    let positions = [[-0.45, -0.45, 0.1], [0.5, -0.4, -0.1], [0.0, 0.55, 0.05]];
    let attrs = attr_rows([[0, 0], [0x3c00, 0], [0, 0x3c00]]);
    let page = helio_vg_format::testing::TestPage::build_with_parts(
        0,
        &[helio_vg_format::testing::TestCluster {
            positions: &positions,
            tris: &[[0, 1, 2]],
            material: 0,
            attrs: Some(&attrs),
        }],
        &[Some((0, vec![1, 1, 1]))],
    );
    let vertices: Vec<Vec3> = page.decoded[0]
        .iter()
        .map(|p| Vec3::from_array(*p))
        .collect();
    let mut table = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::bytes_of(&ComposedPart::cluster(&[part])));
    table.extend_from_slice(bytemuck::bytes_of(&part));
    let composed_parts = init("composed parts", &table, storage);
    let mut row = object_row_with(0, transform);
    for (i, v) in prev_transform.to_cols_array().into_iter().enumerate() {
        row[ROW_PREV_TRANSFORM + i] = v.to_bits();
    }
    row[ROW_PARTS_WORD as usize] = 0;
    row[ROW_RANK_WORD as usize] = offset;
    let composed_rows = init("composed rows", bytemuck::cast_slice(&row), storage);
    // The plain rows hold nothing: the instance's row is the composed one.
    let static_objects = init("static_objects", &[0; 240], storage);

    let pages = init("pages", &page.pool(), storage);
    let asset_quant = init("asset_quant", bytemuck::bytes_of(&page.quant), storage);
    let instances = init(
        "instances",
        bytemuck::bytes_of(&GpuVgInstance {
            asset_slot: 0,
            flags: 1 | INST_COMPOSED | INST_PUBLISHED,
            lod_error_scale: 1.0,
            object_row: 0,
        }),
        storage,
    );
    let visible = init(
        "visible",
        bytemuck::bytes_of(&VgVisibleCluster {
            instance: 0,
            cluster_slot: page.slots[0],
        }),
        storage,
    );
    let materials = init(
        "materials",
        bytemuck::cast_slice(&material([0.8, 0.4, 0.2, 1.0], 0)),
        storage,
    );
    let mut spaces = vec![0f32; 256 * 16];
    spaces[..16].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
    let coordinate_spaces = init("spaces", bytemuck::cast_slice(&spaces), storage);

    let binding = helio_mats::MaterialBindingConfig::for_device(device);
    let mut fallback = [0u32; 88];
    fallback[87] = (-1.0f32).to_bits();
    let material_textures = init(
        "material textures",
        bytemuck::cast_slice(&fallback),
        storage,
    );
    let white = texture(
        device,
        "white",
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(&gpu, &white, &vec![255u8; (N * N * 4) as usize], 4);
    let white_view = white.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let entries = helio_mats::create_identity_entries(device, binding.max_textures);
    let graph_textures = helio_mats::create_empty_graph_textures(device);
    let demand = helio_mats::create_demand_buffer(device, binding.max_textures);
    let feedback = helio_mats::create_feedback_buffer(device);
    let views: Vec<&wgpu::TextureView> = (0..binding.max_textures).map(|_| &white_view).collect();

    // ── the raster's result and what the shade must write, on the CPU ──
    let model = transform * enlarge;
    let prev_model = prev_transform * enlarge;
    let world: [Vec3; 3] = std::array::from_fn(|k| model.transform_point3(vertices[k]));
    let clips = world.map(|v| cpu_ref::clip(view, proj, v));
    // The vertices' normal (asset +z) through the whole placement's inverse transpose.
    let normal = (Mat3::from_mat4(model).inverse().transpose() * Vec3::Z).normalize();
    let inv = vp.inverse();
    let mut hw_vis = vec![u32::MAX; (N * N) as usize];
    let mut hw_depth = vec![0f32; (N * N) as usize];
    let mut motion: Vec<Option<Vec2>> = vec![None; (N * N) as usize];
    for y in 0..N {
        for x in 0..N {
            let i = (y * N + x) as usize;
            let pixel = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let ndc = cpu_ref::pixel_ndc(pixel, size);
            let p = inv * Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
            let Some(b) =
                cpu_ref::bary_from_ray(world, Vec3::ZERO, (p.truncate() / p.w).normalize())
            else {
                continue;
            };
            if b.iter().any(|v| *v < 1e-3) {
                continue;
            }
            hw_vis[i] = vis_pack(0, 0);
            hw_depth[i] = cpu_ref::depth_at(clips, b);
            let at = vertices[0] * b[0] + vertices[1] * b[1] + vertices[2] * b[2];
            let prev = prev_vp * prev_model * at.extend(1.0);
            let prev_ndc = Vec2::new(prev.x, prev.y) / prev.w;
            let prev_pixel = Vec2::new((prev_ndc.x * 0.5 + 0.5) * w, (0.5 - prev_ndc.y * 0.5) * h);
            motion[i] = Some(pixel - prev_pixel);
        }
    }
    let covered = motion.iter().flatten().count();
    assert!(covered > 100, "the part covers only {covered} pixels");
    assert!(
        motion.iter().flatten().all(|m| m.length() > 0.5),
        "the part must move on screen"
    );

    let hw_vis_tex = texture(
        device,
        "hw vis",
        wgpu::TextureFormat::R32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(&gpu, &hw_vis_tex, bytemuck::cast_slice(&hw_vis), 4);
    let hw_depth_tex = depth_texture(&gpu, "hw depth", &hw_depth);
    let scene_depth_tex = depth_texture(&gpu, "scene depth", &vec![0.0; (N * N) as usize]);

    use wgpu::TextureFormat as F;
    let target = |label: &str, format| {
        texture(
            device,
            label,
            format,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        )
    };
    let albedo = target("albedo", F::Rgba8Unorm);
    let normal_tex = target("normal", F::Rgba16Float);
    let orm = target("orm", F::Rgba8Unorm);
    let emissive = target("emissive", F::Rgba16Float);
    let surface_tag = texture(
        device,
        "surface tag",
        F::Rg16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let sss = target("sss", F::Rgba16Float);
    let extra = target("extra", F::Rgba16Float);
    let velocity = target("velocity", F::Rgba16Float);
    let v = |t: &wgpu::Texture| t.create_view(&Default::default());
    let (albedo_v, normal_v, orm_v, emissive_v, surface_v, sss_v, extra_v, velocity_v) = (
        v(&albedo),
        v(&normal_tex),
        v(&orm),
        v(&emissive),
        v(&surface_tag),
        v(&sss),
        v(&extra),
        v(&velocity),
    );
    let hw_vis_v = v(&hw_vis_tex);
    let depth_view = |t: &wgpu::Texture| {
        t.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        })
    };
    let (hw_depth_v, scene_depth_v) = (depth_view(&hw_depth_tex), depth_view(&scene_depth_tex));

    let mut pass = VgShade::new(device, &gpu.queue);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(
        device,
        &gpu.queue,
        &mut encoder,
        N,
        N,
        &VgShadeInputs {
            camera: &camera,
            static_objects: &static_objects,
            published: Some((&composed_rows, &composed_parts)),
            coordinate_spaces: &coordinate_spaces,
            coordinate_spaces_prev: &coordinate_spaces,
            materials: &materials,
            material_textures: helio_mats::MaterialTextureBindings {
                material_textures: &material_textures,
                texture_views: &views,
                sampler: &sampler,
                entries: &entries,
                graph_textures: &graph_textures,
                demand: &demand,
                feedback: &feedback,
                feedback_origin: [0, 0],
                version: 1,
            },
            visible: &visible,
            asset_quant: &asset_quant,
            instances: &instances,
            pages: &pages,
            hw_vis: &hw_vis_v,
            hw_depth: &hw_depth_v,
            scene_depth: &scene_depth_v,
            sw_keys: None,
            remaps: None,
            view_remaps: None,
            debug: None,
        },
        &VgShadeTargets {
            albedo: &albedo_v,
            normal: &normal_v,
            orm: &orm_v,
            emissive: &emissive_v,
            surface_tag: &surface_v,
            sss: &sss_v,
            extra: &extra_v,
            velocity: &velocity_v,
            depth: &scene_depth_v,
        },
        &VgShadeGlobals {
            screen_width: w,
            screen_height: h,
            ..Default::default()
        },
    );
    gpu.queue.submit([encoder.finish()]);

    let velocity_px = read_texture(&gpu, &velocity, 8, wgpu::TextureAspect::All);
    let normal_px = read_texture(&gpu, &normal_tex, 8, wgpu::TextureAspect::All);
    let (mut worst_motion, mut worst_normal) = (0.0f32, 0.0f32);
    for (i, want) in motion.iter().enumerate() {
        let got = f16s(&velocity_px, i);
        let Some(want) = want else {
            assert_eq!(got, [0.0; 4], "pixel {i}: stray motion");
            continue;
        };
        worst_motion = worst_motion.max((Vec2::new(got[0], got[1]) - *want).length());
        // Valid (2), moving by itself (1).
        assert_eq!(got[3], 3.0, "pixel {i}: the motion's marker");
        let n = f16s(&normal_px, i);
        worst_normal = worst_normal.max((Vec3::new(n[0], n[1], n[2]) - normal).length());
    }
    eprintln!("{covered} pixels, across {across:.3}: worst motion error {worst_motion} px, worst normal error {worst_normal}");
    assert!(
        worst_motion < 0.01,
        "a motion vector is off by {worst_motion} px"
    );
    assert!(worst_normal < 0.01, "a normal is off by {worst_normal}");
}
