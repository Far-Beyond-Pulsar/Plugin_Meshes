//! A virtual-geometry pixel whose row names a material graph is shaded by
//! that graph's program, as the classic drawer shades it: the graph's albedo,
//! not the row's table-driven factors. Skips (passes) without an adapter.

mod common;

use common::*;
use glam::{Mat4, Vec2, Vec3, Vec4};
use helio_pass_vg_shade::{
    cpu_ref, VgShade, VgShadeGlobals, VgShadeInputs, VgShadeTargets, VgVisibleCluster,
};
use helio_vg_format::{vis_pack, GpuVgInstance};
use wgpu::util::DeviceExt;

/// The graph: a red surface whatever the row's base colour.
const RED_GRAPH: u64 = 0x5eed_0f0c_1ade_0001;
/// `StaticObjectRow::graph_hash_lo` / `_hi` (`helio_mesh_api::rows`).
const ROW_GRAPH_LO: usize = 56;
const ROW_GRAPH_HI: usize = 57;

#[test]
fn a_graph_material_shades_virtual_geometry_with_its_graph() {
    let Some(gpu) = gpu() else { return };
    let device = &gpu.device;
    let init = |label: &str, data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    helio_mats::register_graph_source(
        RED_GRAPH,
        "    albedo = vec4<f32>(1.0, 0.0, 0.0, 1.0);\n".to_string(),
    );

    let (w, h) = (N as f32, N as f32);
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let vp = proj * view;
    let cam =
        helio_core::GpuCameraUniforms::new(view, proj, Vec3::ZERO, 0.1, 100.0, 0, [0.0; 2], vp);
    let camera = init("camera", bytemuck::cast_slice(&[cam, cam]));

    // One triangle filling most of the view, in the row's one section.
    let tri = [
        Vec3::new(-1.6, -1.4, -2.5),
        Vec3::new(1.6, -1.4, -2.5),
        Vec3::new(0.0, 1.6, -2.5),
    ];
    let positions: Vec<[f32; 3]> = tri.iter().map(|v| v.to_array()).collect();
    let one = 0x3c00u16;
    let attrs = attr_rows([[0, 0], [one, 0], [0, one]]);
    let page = helio_vg_format::testing::TestPage::build(
        0,
        &[helio_vg_format::testing::TestCluster {
            positions: &positions,
            tris: &[[0, 1, 2]],
            material: 0,
            attrs: Some(&attrs),
        }],
    );
    let pages = init("pages", &page.pool());
    let asset_quant = init("asset_quant", bytemuck::bytes_of(&page.quant));
    let instances = init(
        "instances",
        bytemuck::bytes_of(&GpuVgInstance {
            asset_slot: 0,
            flags: 1,
            lod_error_scale: 1.0,
            object_row: 0,
        }),
    );
    let visible = init(
        "visible",
        bytemuck::bytes_of(&VgVisibleCluster {
            instance: 0,
            cluster_slot: page.slots[0],
        }),
    );
    let mut row = object_row(0);
    row[ROW_GRAPH_LO] = RED_GRAPH as u32;
    row[ROW_GRAPH_HI] = (RED_GRAPH >> 32) as u32;
    let static_objects = init("static_objects", bytemuck::cast_slice(&row));
    // Green by its table-driven factors: what the template alone shades.
    let materials = init(
        "materials",
        bytemuck::cast_slice(&material([0.1, 0.8, 0.1, 1.0], 0)),
    );
    let mut spaces = vec![0f32; 256 * 16];
    spaces[..16].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
    let coordinate_spaces = init("spaces", bytemuck::cast_slice(&spaces));

    let binding = helio_mats::MaterialBindingConfig::for_device(device);
    let mut fallback = [0u32; 88];
    fallback[87] = (-1.0f32).to_bits();
    let material_textures = init("material textures", bytemuck::cast_slice(&fallback));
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

    // The hardware raster's result, simulated on the CPU.
    let inv = vp.inverse();
    let mut hw_vis = vec![u32::MAX; (N * N) as usize];
    let mut hw_depth = vec![0f32; (N * N) as usize];
    let mut covered = vec![false; (N * N) as usize];
    for y in 0..N {
        for x in 0..N {
            let i = (y * N + x) as usize;
            let ndc =
                cpu_ref::pixel_ndc(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), Vec2::new(w, h));
            let p = inv * Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
            let dir = (p.truncate() / p.w).normalize();
            let Some(r) = cpu_ref::bary_from_ray(tri, Vec3::ZERO, dir) else {
                continue;
            };
            if r.iter().any(|v| *v < 1e-3) {
                continue;
            }
            hw_vis[i] = vis_pack(0, 0);
            hw_depth[i] = cpu_ref::depth_at(tri.map(|v| cpu_ref::clip(view, proj, v)), r);
            covered[i] = true;
        }
    }
    let count = covered.iter().filter(|c| **c).count();
    assert!(count > 500, "the triangle must cover the view: {count}");

    let hw_vis_tex = texture(
        device,
        "hw vis",
        wgpu::TextureFormat::R32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(&gpu, &hw_vis_tex, bytemuck::cast_slice(&hw_vis), 4);
    let hw_depth_tex = depth_texture(&gpu, "hw depth", &hw_depth);
    let scene_depth_tex = depth_texture(&gpu, "scene depth", &vec![0f32; (N * N) as usize]);
    use helio_frame_api::gbuffer as G;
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
    let others = [
        target("normal", G::NORMAL_FORMAT),
        target("orm", F::Rgba8Unorm),
        target("emissive", G::EMISSIVE_FORMAT),
        target("lobes", G::LOBES_FORMAT),
        target("specular", G::SPECULAR_FORMAT),
        target("velocity", F::Rgba16Float),
    ];
    let surface_tag = texture(
        device,
        "surface tag",
        F::Rg16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let v = |t: &wgpu::Texture| t.create_view(&Default::default());
    let depth_only = |t: &wgpu::Texture| {
        t.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        })
    };
    let (albedo_v, surface_v) = (v(&albedo), v(&surface_tag));
    let o: Vec<wgpu::TextureView> = others.iter().map(v).collect();
    let (hw_vis_v, hw_depth_v, scene_depth_v) = (
        v(&hw_vis_tex),
        depth_only(&hw_depth_tex),
        depth_only(&scene_depth_tex),
    );

    // Shades one frame of `static_objects`; the covered pixels' (red, green) counts and one's albedo.
    let shade = |pass: &mut VgShade, static_objects: &wgpu::Buffer| {
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(
            device,
            &gpu.queue,
            &mut encoder,
            N,
            N,
            &VgShadeInputs {
                camera: &camera,
                static_objects,
                published: None,
                poses: None,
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
                normal: &o[0],
                orm: &o[1],
                emissive: &o[2],
                surface_tag: &surface_v,
                lobes: &o[3],
                specular: &o[4],
                velocity: &o[5],
                depth: &scene_depth_v,
            },
            &VgShadeGlobals {
                screen_width: w,
                screen_height: h,
                ..Default::default()
            },
        );
        gpu.queue.submit([encoder.finish()]);
        let albedo_px = read_texture(&gpu, &albedo, 4, wgpu::TextureAspect::All);
        let (mut red, mut green) = (0, 0);
        let mut one = [0u8; 3];
        for (i, &c) in covered.iter().enumerate() {
            if !c {
                continue;
            }
            let rgba = &albedo_px[i * 4..i * 4 + 4];
            one.copy_from_slice(&rgba[..3]);
            if rgba[0] > 200 && rgba[1] < 40 {
                red += 1;
            } else if rgba[1] > 150 && rgba[0] < 60 {
                green += 1;
            }
        }
        (red, green, one)
    };

    // No program listed: the template alone, the row's factors (green). This is
    // what the shade did before it evaluated graphs.
    let mut pass = VgShade::new(device, &gpu.queue);
    let (red, green, plain) = shade(&mut pass, &static_objects);
    assert_eq!(
        (red, green),
        (0, count),
        "unlisted, the table-driven program shades every pixel"
    );

    // A row with a plant's tint seed: its leaves in the seed's shade (`impostor_tree_tint`), as its impostor.
    // This seed is the yellowest and brightest: (1.25, 1.03, 0.55) x 1.26.
    let mut seeded = row.clone();
    seeded[54] = 0x1fff;
    seeded[58] |= helio_mesh_api::INSTANCE_FLAG_TINT_SEED;
    let seeded = init("seeded objects", bytemuck::cast_slice(&seeded));
    let (_, _, tinted) = shade(&mut pass, &seeded);
    let expected = [1.575f32, 1.2978, 0.693];
    for c in 0..3 {
        let want = (f32::from(plain[c]) * expected[c]).min(255.0);
        assert!(
            (f32::from(tinted[c]) - want).abs() <= 2.0,
            "{plain:?} tinted is {tinted:?}, channel {c} wants {want}"
        );
    }

    // A row with a plant's hidden light (half floats: 0, 0, 0, 0.5 at every point): the surface's
    // own occlusion scaled by what is left of it. Without one it is the material's.
    let orm = &others[1];
    let occlusion = |pass: &mut VgShade, static_objects: &wgpu::Buffer| {
        shade(pass, static_objects);
        let px = read_texture(&gpu, orm, 4, wgpu::TextureAspect::All);
        covered
            .iter()
            .enumerate()
            .filter(|(_, c)| **c)
            .map(|(i, _)| px[i * 4])
            .collect::<Vec<u8>>()
    };
    let open = occlusion(&mut pass, &static_objects);
    assert!(
        open.iter().all(|&ao| ao == 255),
        "a row without a crown is open"
    );
    let mut crowned = row.clone();
    crowned[43] = 0x3800 << 16;
    let crowned = init("crowned objects", bytemuck::cast_slice(&crowned));
    let wants = 0.5 * 255.0;
    let dark = occlusion(&mut pass, &crowned);
    assert!(
        dark.iter().all(|&ao| (f32::from(ao) - wants).abs() <= 1.0),
        "wants {wants}, is {:?}",
        dark.first()
    );
    // A slope along x: read at the pixel's own point of the triangle, so the occlusion varies over it.
    let mut sloped = row.clone();
    sloped[39] = 0x3400; // 0.25 a metre
    sloped[43] = 0x3800 << 16;
    let sloped = init("sloped objects", bytemuck::cast_slice(&sloped));
    let varied = occlusion(&mut pass, &sloped);
    assert!(
        varied.iter().max() > varied.iter().min(),
        "the occlusion follows the position"
    );

    // The graph's program listed (as the graph pass lists the rows' keys) and
    // compiled: the graph's albedo (red), as the classic drawer shades it.
    let mut programs = helio_mats::MaterialPrograms::default();
    programs.index(helio_mats::MaterialProgram {
        template: 0,
        graph_hash: RED_GRAPH,
    });
    pass.set_programs(&programs);
    pass.compile_programs(device);
    let (red, green, _) = shade(&mut pass, &static_objects);
    assert_eq!(
        red, count,
        "every covered pixel takes the graph's albedo (red); {green} of {count} took the row's factors (green)"
    );
}
