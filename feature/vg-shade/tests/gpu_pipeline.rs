//! Headless end-to-end test of resolve -> bin -> shade -> final depth on a
//! synthetic two-triangle scene. Skips (passes) when no adapter / device with
//! the required capabilities is available.

mod common;

use common::*;
use glam::{Mat4, Vec2, Vec3, Vec4};
use helio_pass_vg_shade::{
    cpu_ref, VgShade, VgShadeGlobals, VgShadeInputs, VgShadeTargets, VgVisibleCluster,
};
use helio_vg_format::{vis_pack, GpuVgInstance};
use wgpu::util::DeviceExt;

const HIDDEN_FROM_ROW: u32 = 52;
const CLASSIC_DEPTH: f32 = 0.5;
/// The handle of the first material's base colour texture, and the slot of the
/// bound table that holds its image after an update.
const COLOUR_TEXTURE: u32 = 1;
const UPDATED_SLOT: u32 = 2;

fn word(bytes: &[u8], i: usize) -> u32 {
    let word = bytes[i * 4..].first_chunk().expect("a whole word");
    u32::from_le_bytes(*word)
}

/// A texture of one colour, half as wide as [`texture`] makes them.
fn coarse_texture(gpu: &Gpu, colour: [u8; 4]) -> wgpu::Texture {
    const HALF: u32 = N / 2;
    gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some("updated"),
            size: wgpu::Extent3d {
                width: HALF,
                height: HALF,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &colour.repeat((HALF * HALF) as usize),
    )
}

#[test]
fn resolve_bin_shade_and_final_depth() {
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

    // ── camera: at the origin, looking down -Z ──
    let (w, h) = (N as f32, N as f32);
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let vp = proj * view;
    let cam = helio_core::GpuCameraUniforms::new(
        view,
        proj,
        glam::Vec3::ZERO,
        0.1,
        100.0,
        0,
        [0.0; 2],
        vp,
    );
    let camera = init("camera", bytemuck::cast_slice(&[cam, cam]), storage);

    // ── scene: two triangles in two material sections of one instance ──
    let tri_a = [
        Vec3::new(0.1, -1.0, -2.5),
        Vec3::new(1.6, -0.9, -3.5),
        Vec3::new(0.3, 1.1, -3.0),
    ];
    let tri_b = [
        Vec3::new(-1.7, -1.0, -3.2),
        Vec3::new(-0.2, -1.1, -2.6),
        Vec3::new(-0.9, 1.2, -3.0),
    ];
    let one = 0x3c00u16;
    let pos = |t: &[Vec3; 3]| t.iter().map(|v| v.to_array()).collect::<Vec<[f32; 3]>>();
    let (pa, pb) = (pos(&tri_a), pos(&tri_b));
    let uvs = [[0, 0], [one, 0], [0, one]];
    let (aa, ab) = (attr_rows(uvs), attr_rows(uvs));
    let page = helio_vg_format::testing::TestPage::build(
        0,
        &[
            helio_vg_format::testing::TestCluster {
                positions: &pa,
                tris: &[[0, 1, 2]],
                material: 0,
                attrs: Some(&aa),
            },
            helio_vg_format::testing::TestCluster {
                positions: &pb,
                tris: &[[0, 1, 2]],
                material: 1,
                attrs: Some(&ab),
            },
        ],
    );
    let pages = init("pages", &page.pool(), storage);
    let asset_quant = init("asset_quant", bytemuck::bytes_of(&page.quant), storage);
    let instances = init(
        "instances",
        bytemuck::bytes_of(&GpuVgInstance {
            asset_slot: 0,
            flags: 1,
            lod_error_scale: 1.0,
            object_row: 0,
        }),
        storage,
    );
    let visible = init(
        "visible",
        bytemuck::cast_slice(&[
            VgVisibleCluster {
                instance: 0,
                cluster_slot: page.slots[0],
            },
            VgVisibleCluster {
                instance: 0,
                cluster_slot: page.slots[1],
            },
        ]),
        storage,
    );
    let mut rows = object_row(0);
    let mut row_b = object_row(1);
    // Section 1's row names the clear-coat class (`StaticObjectRow::material_class`),
    // as the scene join writes the key the drawers bin by.
    row_b[55] = 1;
    rows.extend(row_b);
    let static_objects = init("static_objects", bytemuck::cast_slice(&rows), storage);
    let mut mat_a = material([0.8, 0.4, 0.2, 1.0], 0);
    mat_a[12] = COLOUR_TEXTURE; // white: exercises textureSampleGrad
    let mut materials_words = mat_a.to_vec();
    materials_words.extend(material([0.2, 0.6, 0.9, 1.0], 1)); // clear-coat class
    let materials = init("materials", bytemuck::cast_slice(&materials_words), storage);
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
    // What the colour texture becomes once it is updated: green, and as coarse as
    // an update arrives, without the largest level.
    let updated_view = coarse_texture(&gpu, [0, 255, 0, 255]).create_view(&Default::default());
    let views: Vec<&wgpu::TextureView> = (0..binding.max_textures)
        .map(|slot| match slot as u32 {
            UPDATED_SLOT => &updated_view,
            _ => &white_view,
        })
        .collect();

    // ── raster results, simulated on the CPU ──
    struct Expect {
        id: u32,
        bary: [f32; 3],
        depth: f32,
        tri: usize,
    }
    let inv = vp.inverse();
    let mut expect: Vec<Option<Expect>> = (0..N * N).map(|_| None).collect();
    let mut hw_vis = vec![0u32; (N * N) as usize];
    let mut hw_depth = vec![0f32; (N * N) as usize];
    let mut sw_keys = vec![0u32; (N * N * 2) as usize];
    let mut classic = vec![0f32; (N * N) as usize];
    for y in 0..N {
        for x in 0..N {
            let i = (y * N + x) as usize;
            if y >= HIDDEN_FROM_ROW {
                classic[i] = CLASSIC_DEPTH;
            }
            let ndc =
                cpu_ref::pixel_ndc(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), Vec2::new(w, h));
            let p = inv * Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
            let dir = (p.truncate() / p.w).normalize();
            for (t, tri) in [tri_a, tri_b].iter().enumerate() {
                let Some(r) = cpu_ref::bary_from_ray(*tri, Vec3::ZERO, dir) else {
                    continue;
                };
                if r.iter().any(|v| *v < 1e-3) {
                    continue;
                }
                let c = tri.map(|v| cpu_ref::clip(view, proj, v));
                let depth = cpu_ref::depth_at(c, r);
                let id = vis_pack(t as u32, 0);
                if t == 0 {
                    hw_vis[i] = id;
                    hw_depth[i] = depth;
                } else {
                    sw_keys[i * 2] = id;
                    sw_keys[i * 2 + 1] = depth.to_bits();
                }
                if y < HIDDEN_FROM_ROW {
                    expect[i] = Some(Expect {
                        id,
                        bary: r,
                        depth,
                        tri: t,
                    });
                }
            }
        }
    }
    let covered = expect.iter().flatten().count();
    let in_a = expect.iter().flatten().filter(|e| e.tri == 0).count();
    let in_b = covered - in_a;
    assert!(
        in_a > 100 && in_b > 100,
        "scene must cover both triangles: {in_a} / {in_b}"
    );

    let hw_vis_tex = texture(
        device,
        "hw vis",
        wgpu::TextureFormat::R32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(&gpu, &hw_vis_tex, bytemuck::cast_slice(&hw_vis), 4);
    let hw_depth_tex = depth_texture(&gpu, "hw depth", &hw_depth);
    let scene_depth_tex = depth_texture(&gpu, "scene depth", &classic);
    let sw_buffer = init("sw keys", bytemuck::cast_slice(&sw_keys), storage);

    // ── targets ──
    let target = |label: &str, format| {
        texture(
            device,
            label,
            format,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        )
    };
    use helio_frame_api::gbuffer as G;
    use wgpu::TextureFormat as F;
    let albedo = target("albedo", F::Rgba8Unorm);
    let normal = target("normal", G::NORMAL_FORMAT);
    let orm = target("orm", F::Rgba8Unorm);
    let emissive = target("emissive", G::EMISSIVE_FORMAT);
    let surface_tag = texture(
        device,
        "lightmap uv",
        F::Rg16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let lobes = target("lobes", G::LOBES_FORMAT);
    let specular = target("specular", G::SPECULAR_FORMAT);
    let velocity = target("velocity", F::Rgba16Float);
    let v = |t: &wgpu::Texture| t.create_view(&Default::default());
    let (albedo_v, normal_v, orm_v, emissive_v, surface_v, lobes_v, specular_v, velocity_v) = (
        v(&albedo),
        v(&normal),
        v(&orm),
        v(&emissive),
        v(&surface_tag),
        v(&lobes),
        v(&specular),
        v(&velocity),
    );
    let hw_vis_v = v(&hw_vis_tex);
    let hw_depth_v = hw_depth_tex.create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    });
    let scene_depth_v = scene_depth_tex.create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    });

    eprintln!("material binding: {:?}", binding.mode);
    macro_rules! inputs {
        ($debug:expr) => {
            VgShadeInputs {
                camera: &camera,
                static_objects: &static_objects,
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
                sw_keys: Some(&sw_buffer),
                remaps: None,
                view_remaps: None,
                debug: $debug,
            }
        };
    }
    let mut pass = VgShade::new(device, &gpu.queue);
    // The frame's programs, as the graph pass lists them from the rows' keys.
    let mut programs = helio_mats::MaterialPrograms::default();
    let clear_coat = programs.index(helio_mats::MaterialProgram {
        template: 1,
        graph_hash: 0,
    });
    pass.set_programs(&programs);
    pass.compile_programs(device);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(
        device,
        &gpu.queue,
        &mut encoder,
        N,
        N,
        &inputs!(None),
        &VgShadeTargets {
            albedo: &albedo_v,
            normal: &normal_v,
            orm: &orm_v,
            emissive: &emissive_v,
            surface_tag: &surface_v,
            lobes: &lobes_v,
            specular: &specular_v,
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

    // ── resolve: payload, depth ──
    let payload = read_texture(
        &gpu,
        pass.payload_texture().unwrap(),
        4,
        wgpu::TextureAspect::All,
    );
    let resolved = read_texture(
        &gpu,
        pass.resolved_depth_texture().unwrap(),
        4,
        wgpu::TextureAspect::All,
    );
    for i in 0..(N * N) as usize {
        let id = u32::from_le_bytes(payload[i * 4..i * 4 + 4].try_into().unwrap());
        let depth = f32::from_le_bytes(resolved[i * 4..i * 4 + 4].try_into().unwrap());
        match &expect[i] {
            Some(e) => {
                assert_eq!(id, e.id, "pixel {i}");
                assert_eq!(
                    depth, e.depth,
                    "pixel {i} resolved depth (merged raster depth)"
                );
            }
            None => {
                assert_eq!(id, u32::MAX, "pixel {i} must be left to classic geometry");
                assert_eq!(depth, 0.0, "pixel {i}");
            }
        }
    }

    // ── resolve: the per-pixel source of each winner ──
    // Triangle A reached the resolve through the hardware vis target and triangle
    // B through the software keys; pixels left to classic geometry have no source.
    {
        use helio_vg_format::debug_view::pixel_source;
        let source = read_texture(
            &gpu,
            pass.source_texture().unwrap(),
            4,
            wgpu::TextureAspect::All,
        );
        let (mut hw, mut sw) = (0, 0);
        for i in 0..(N * N) as usize {
            let got = u32::from_le_bytes(source[i * 4..i * 4 + 4].try_into().unwrap());
            let want = match &expect[i] {
                Some(e) if e.tri == 0 => {
                    hw += 1;
                    pixel_source::HW
                }
                Some(_) => {
                    sw += 1;
                    pixel_source::SW
                }
                None => pixel_source::NONE,
            };
            assert_eq!(got, want, "pixel {i}: recorded source");
        }
        assert!(
            hw > 100 && sw > 100,
            "both sources must be exercised: {hw} hardware / {sw} software"
        );
    }

    // ── each pixel's program, and a bin a program ──
    let pixel_programs = read_buffer(
        &gpu,
        pass.pixel_program_buffer().unwrap(),
        u64::from(N * N * 4),
    );
    for i in 0..(N * N) as usize {
        let want = match &expect[i] {
            Some(e) if e.tri == 0 => 0,
            Some(_) => clear_coat,
            None => u32::MAX,
        };
        let point = cpu_ref::point_of([i as u32 % N, i as u32 / N], [N, N]) as usize;
        assert_eq!(word(&pixel_programs, point), want, "pixel {i}: program");
    }
    assert_eq!(
        pass.bin_count(),
        2,
        "the table-driven program and the clear coat's"
    );

    // ── shaded G-buffer ──
    let albedo_px = read_texture(&gpu, &albedo, 4, wgpu::TextureAspect::All);
    let normal_px = read_texture(&gpu, &normal, 4, wgpu::TextureAspect::All);
    let orm_px = read_texture(&gpu, &orm, 4, wgpu::TextureAspect::All);
    let specular_px = read_texture(&gpu, &specular, 4, wgpu::TextureAspect::All);
    let lm_px = read_texture(&gpu, &surface_tag, 4, wgpu::TextureAspect::All);
    let velocity_px = read_texture(&gpu, &velocity, 8, wgpu::TextureAspect::All);
    let near = |a: f32, b: f32, tol: f32, what: &str, i: usize| {
        assert!((a - b).abs() <= tol, "pixel {i} {what}: {a} vs {b}");
    };
    let (mut shaded_a, mut shaded_b) = (0, 0);
    for i in 0..(N * N) as usize {
        let rgba = &albedo_px[i * 4..i * 4 + 4];
        match &expect[i] {
            Some(e) if e.tri == 0 => {
                // class 0 (default PBR): base colour, +Z normal, roughness 0.5, metallic 0.1.
                for (k, want) in [0.8f32, 0.4, 0.2, 1.0].into_iter().enumerate() {
                    near(f32::from(rgba[k]) / 255.0, want, 1.5 / 255.0, "albedo", i);
                }
                let n = helio_frame_api::rays::stream::unpack_unit(u32::from_le_bytes(
                    normal_px[i * 4..i * 4 + 4].try_into().unwrap(),
                ));
                near(n[0], 0.0, 0.01, "normal.x", i);
                near(n[1], 0.0, 0.01, "normal.y", i);
                near(n[2], 1.0, 0.01, "normal.z", i);
                let f0 = u32::from_le_bytes(specular_px[i * 4..i * 4 + 4].try_into().unwrap());
                near(
                    (f0 & 0x3ff) as f32 / 1023.0,
                    0.04 + (0.8 - 0.04) * 0.1,
                    0.01,
                    "F0.r",
                    i,
                );
                near(
                    f32::from(orm_px[i * 4 + 1]) / 255.0,
                    0.5,
                    1.5 / 255.0,
                    "roughness",
                    i,
                );
                near(
                    f32::from(orm_px[i * 4 + 2]) / 255.0,
                    0.1,
                    1.5 / 255.0,
                    "metallic",
                    i,
                );
                // Static scene, same view: no motion. Valid-correction marker set.
                let vel = f16s(&velocity_px, i);
                near(vel[0], 0.0, 0.02, "velocity.x", i);
                near(vel[1], 0.0, 0.02, "velocity.y", i);
                near(
                    f16_to_f32(u16::from_le_bytes([lm_px[i * 4], lm_px[i * 4 + 1]])),
                    -1.0,
                    0.001,
                    "lightmap u",
                    i,
                );
                shaded_a += 1;
            }
            Some(_) => {
                // class 1 (clear coat template): evaluated through its override.
                assert!(
                    rgba[3] > 0 && rgba[2] > 0,
                    "pixel {i} was not shaded by the class-1 pipeline"
                );
                shaded_b += 1;
            }
            None => assert_eq!(rgba, &[0, 0, 0, 0], "pixel {i}: stray G-buffer write"),
        }
    }
    assert_eq!((shaded_a, shaded_b), (in_a, in_b));

    // ── final depth: VG where it won, classic where it was nearer ──
    let final_depth = read_texture(&gpu, &scene_depth_tex, 4, wgpu::TextureAspect::DepthOnly);
    for i in 0..(N * N) as usize {
        let d = f32::from_le_bytes(final_depth[i * 4..i * 4 + 4].try_into().unwrap());
        match &expect[i] {
            Some(e) => assert_eq!(d, e.depth, "pixel {i} final depth"),
            None => assert_eq!(d, classic[i], "pixel {i} must keep the classic depth"),
        }
    }

    // ── an updated texture: the same handle, another image in another slot ──
    // The material row did not change, so its pixels show the new image at once, and
    // the level they need is still named by that handle, counted from the whole image
    // though the new one lacks its largest level.
    let demanded = |label: &str| {
        let words = read_buffer(&gpu, &demand, u64::from(UPDATED_SLOT + 1) * 4);
        let named = word(&words, COLOUR_TEXTURE as usize);
        assert_ne!(named, helio_mats::TEXTURE_DEMAND_UNSEEN, "{label}: unseen");
        assert_ne!(
            named,
            helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
            "{label}: read while it had no image"
        );
        assert_eq!(
            word(&words, UPDATED_SLOT as usize),
            helio_mats::TEXTURE_DEMAND_UNSEEN,
            "{label}: the slot is no handle"
        );
        named
    };
    let before = demanded("before the update");
    let entry = pulsar_scenedb::gpu::texture_entry::TextureEntry {
        physical: UPDATED_SLOT,
        first_level: 1,
        ..Default::default()
    };
    gpu.queue.write_buffer(
        &entries,
        u64::from(COLOUR_TEXTURE) * 8,
        bytemuck::cast_slice(&entry.pack()),
    );
    gpu.queue
        .write_buffer(&demand, 0, &[0xff; 4 * (UPDATED_SLOT as usize + 1)]);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(
        device,
        &gpu.queue,
        &mut encoder,
        N,
        N,
        &inputs!(None),
        &VgShadeTargets {
            albedo: &albedo_v,
            normal: &normal_v,
            orm: &orm_v,
            emissive: &emissive_v,
            surface_tag: &surface_v,
            lobes: &lobes_v,
            specular: &specular_v,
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
    let updated_px = read_texture(&gpu, &albedo, 4, wgpu::TextureAspect::All);
    for (i, _) in (0..)
        .zip(&expect)
        .filter(|(_, e)| matches!(e, Some(e) if e.tri == 0))
    {
        let rgba = &updated_px[i * 4..i * 4 + 4];
        assert_eq!((rgba[0], rgba[2]), (0, 0), "pixel {i} shows the old image");
        assert!(rgba[1].abs_diff(102) <= 2, "pixel {i}: {rgba:?}");
    }
    assert_eq!(demanded("after the update"), before);

    // ── debug views: every view runs clean and writes what it should ──
    let zeros = |label: &str, bytes: usize| init(label, &vec![0u8; bytes], storage);
    let residency = zeros("residency", 256);
    let nodes = zeros("nodes", 1024);
    let group_refs = zeros("group refs", 256);
    let asset_headers = zeros("asset headers", 256);
    let mut bases = [0u32; 4];
    bases[3] = 1;
    let asset_bases = init("asset bases", bytemuck::cast_slice(&bases), storage);
    let feedback = zeros("feedback", 256);
    let cull_state = zeros("cull state", 128 * 4);
    let tiles = N / 16;
    let mut counters = Vec::new();
    for t in 0..tiles * tiles {
        counters.extend_from_slice(&[1 + (t % 7) * 9, (t % 5) * 300]);
    }
    let tile_counters = init("tile counters", bytemuck::cast_slice(&counters), storage);
    let targets = VgShadeTargets {
        albedo: &albedo_v,
        normal: &normal_v,
        orm: &orm_v,
        emissive: &emissive_v,
        surface_tag: &surface_v,
        lobes: &lobes_v,
        specular: &specular_v,
        velocity: &velocity_v,
        depth: &scene_depth_v,
    };
    use helio_vg_format::debug_view::VgDebugView as D;
    // Distinct colours expected over the VG pixels (tile views and the mask:
    // over every pixel). The synthetic scene has one instance, equal normals
    // and no error, so those views are legitimately uniform.
    let expected_distinct = |view: D| match view {
        D::TriangleId | D::ClusterId | D::RasterTier | D::MaterialBin => 2,
        D::Barycentrics => 8,
        D::SwOverdraw | D::SwTileTriangles | D::VgMask => 2,
        _ => 1,
    };
    for view in helio_vg_format::debug_view::ALL {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(
            device,
            &gpu.queue,
            &mut encoder,
            N,
            N,
            &inputs!(Some(helio_pass_vg_shade::VgShadeDebug {
                mode: view.id(),
                switch_pixels: 0.0,
                stream: helio_vg_stream::VgStreamBuffers {
                    page_pool: &pages,
                    residency: &residency,
                    nodes: &nodes,
                    group_refs: &group_refs,
                    asset_headers: &asset_headers,
                    asset_bases: &asset_bases,
                    asset_quant: &asset_quant,
                    feedback: &feedback,
                },
                cull_state: &cull_state,
                bin_capacity: 1,
                tile_counters: &tile_counters,
                tiles: [tiles, tiles],
                tau_px: 1.0,
            })),
            &targets,
            &VgShadeGlobals {
                screen_width: w,
                screen_height: h,
                ..Default::default()
            },
        );
        gpu.queue.submit([encoder.finish()]);
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "{view:?}: GPU validation error: {error:?}");
        let px = read_texture(&gpu, &albedo, 4, wgpu::TextureAspect::All);
        let whole_frame = matches!(view, D::SwOverdraw | D::SwTileTriangles | D::VgMask);
        let colours: std::collections::HashSet<[u8; 4]> = (0..(N * N) as usize)
            .filter(|&i| whole_frame || expect[i].is_some())
            .map(|i| px[i * 4..i * 4 + 4].try_into().unwrap())
            .collect();
        assert!(
            colours.len() >= expected_distinct(view),
            "{view:?}: {} distinct colours, wanted >= {}",
            colours.len(),
            expected_distinct(view)
        );
        eprintln!("{view:?}: {} distinct colours", colours.len());
        if view == D::Barycentrics {
            for (i, e) in expect
                .iter()
                .enumerate()
                .filter_map(|(i, e)| Some((i, e.as_ref()?)))
            {
                for k in 0..3 {
                    let got = f32::from(px[i * 4 + k]) / 255.0;
                    assert!(
                        (got - e.bary[k]).abs() < 0.6 / 255.0 + 1e-3,
                        "pixel {i} barycentric {k}: {got} vs {}",
                        e.bary[k]
                    );
                }
            }
        }
    }

    // The mask separates VG from classic pixels exactly.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(
        device,
        &gpu.queue,
        &mut encoder,
        N,
        N,
        &inputs!(Some(helio_pass_vg_shade::VgShadeDebug {
            mode: D::VgMask.id(),
            switch_pixels: 0.0,
            stream: helio_vg_stream::VgStreamBuffers {
                page_pool: &pages,
                residency: &residency,
                nodes: &nodes,
                group_refs: &group_refs,
                asset_headers: &asset_headers,
                asset_bases: &asset_bases,
                asset_quant: &asset_quant,
                feedback: &feedback,
            },
            cull_state: &cull_state,
            bin_capacity: 1,
            tile_counters: &tile_counters,
            tiles: [tiles, tiles],
            tau_px: 1.0,
        })),
        &targets,
        &VgShadeGlobals {
            screen_width: w,
            screen_height: h,
            ..Default::default()
        },
    );
    gpu.queue.submit([encoder.finish()]);
    assert!(pollster::block_on(scope.pop()).is_none());
    let px = read_texture(&gpu, &albedo, 4, wgpu::TextureAspect::All);
    for i in 0..(N * N) as usize {
        let rgba = &px[i * 4..i * 4 + 4];
        if expect[i].is_some() {
            assert_eq!(rgba, &[38, 217, 89, 255], "pixel {i} is VG");
        } else {
            assert_eq!(rgba, &[46, 46, 46, 255], "pixel {i} is classic");
        }
    }

    // "Ray Trace vs Raster" (renderer mode 33): VG pixels are painted from the
    // source the resolve recorded (hardware orange, compute micro-raster yellow);
    // everything else is left for the lighting pass (its albedo is untouched).
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(
        device,
        &gpu.queue,
        &mut encoder,
        N,
        N,
        &inputs!(Some(helio_pass_vg_shade::VgShadeDebug {
            mode: D::RayVsRaster.id(),
            switch_pixels: 0.0,
            stream: helio_vg_stream::VgStreamBuffers {
                page_pool: &pages,
                residency: &residency,
                nodes: &nodes,
                group_refs: &group_refs,
                asset_headers: &asset_headers,
                asset_bases: &asset_bases,
                asset_quant: &asset_quant,
                feedback: &feedback,
            },
            cull_state: &cull_state,
            bin_capacity: 1,
            tile_counters: &tile_counters,
            tiles: [tiles, tiles],
            tau_px: 1.0,
        })),
        &targets,
        &VgShadeGlobals {
            screen_width: w,
            screen_height: h,
            ..Default::default()
        },
    );
    gpu.queue.submit([encoder.finish()]);
    assert!(pollster::block_on(scope.pop()).is_none());
    let px = read_texture(&gpu, &albedo, 4, wgpu::TextureAspect::All);
    // Painted pixels carry albedo alpha 0, the marker the lighting pass looks for;
    // a classic pixel keeps its own albedo and alpha.
    let near = |got: &[u8], want: [u8; 3]| {
        got[..3].iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 1) && got[3] == 0
    };
    for i in 0..(N * N) as usize {
        let rgba = &px[i * 4..i * 4 + 4];
        match &expect[i] {
            Some(e) if e.tri == 0 => assert!(
                near(rgba, [255, 92, 20]),
                "pixel {i}: hardware raster {rgba:?}"
            ),
            Some(_) => assert!(
                near(rgba, [255, 217, 26]),
                "pixel {i}: micro-raster {rgba:?}"
            ),
            None => assert_eq!(
                rgba,
                &[46, 46, 46, 255],
                "pixel {i}: left to the lighting pass"
            ),
        }
    }
}
