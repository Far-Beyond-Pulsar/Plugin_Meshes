//! One triangle of an instance shaded alone, the raster's result for it made on the CPU: what
//! the shade writes of its motion and normals, against corners the test placed itself.

use crate::common::*;
use glam::{Mat4, Vec2, Vec3, Vec4};
use helio_pass_vg_shade::{
    cpu_ref, VgShade, VgShadeGlobals, VgShadeInputs, VgShadeTargets, VgVisibleCluster,
};
use helio_vg_format::testing::TestPage;
use helio_vg_format::{vis_pack, GpuVgInstance};
use wgpu::util::DeviceExt;

pub struct Triangle<'a> {
    /// Its first cluster is the triangle.
    pub page: &'a TestPage,
    pub instance: GpuVgInstance,
    /// The plain object rows.
    pub objects: &'a [u32],
    /// The published rows and the composed parts.
    pub published: Option<(&'a [u32], &'a [u8])>,
    /// The pose table.
    pub poses: Option<&'a [u8]>,
    pub view: Mat4,
    pub proj: Mat4,
    /// The flags of its material (`helio_mats::FLAG_DOUBLE_SIDED`).
    pub material_flags: u32,
    /// The view-projection of the frame before.
    pub prev_vp: Mat4,
    /// Where the corners are, where they were the frame before, and their normals.
    pub world: [Vec3; 3],
    pub before: [Vec3; 3],
    pub normals: [Vec3; 3],
}

/// The most the shade is off by, over every pixel of the triangle.
#[derive(Debug)]
pub struct Shaded {
    pub pixels: usize,
    /// In pixels.
    pub worst_motion: f32,
    pub worst_normal: f32,
    /// The least and the most roughness of its pixels.
    pub roughness: [f32; 2],
}

impl Shaded {
    pub fn check(&self) {
        assert!(self.worst_motion < 0.01, "a motion vector is off: {self:?}");
        assert!(self.worst_normal < 0.01, "a normal is off: {self:?}");
        // The material's (`common::material`), which nothing makes smoother.
        assert!(self.roughness[0] > 0.495, "the roughness is off: {self:?}");
    }
}

/// Shades `t`; asserts that it covers and moves enough to say anything, that no pixel outside
/// it moves, and that each inside is marked as moving by itself.
pub fn shade(gpu: &Gpu, t: &Triangle<'_>) -> Shaded {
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
    let (view, proj, vp) = (t.view, t.proj, t.proj * t.view);
    let cam = helio_core::GpuCameraUniforms::new(
        view,
        proj,
        Vec3::ZERO,
        0.1,
        100.0,
        0,
        [0.0; 2],
        t.prev_vp,
    );
    let camera = init("camera", bytemuck::cast_slice(&[cam, cam]), storage);
    let static_objects = init("static_objects", bytemuck::cast_slice(t.objects), storage);
    let published = t.published.map(|(rows, parts)| {
        (
            init("published rows", bytemuck::cast_slice(rows), storage),
            init("composed parts", parts, storage),
        )
    });
    let poses = t.poses.map(|poses| init("poses", poses, storage));
    let instances = init("instances", bytemuck::bytes_of(&t.instance), storage);

    let pages = init("pages", &t.page.pool(), storage);
    let asset_quant = init("asset_quant", bytemuck::bytes_of(&t.page.quant), storage);
    let visible = init(
        "visible",
        bytemuck::bytes_of(&VgVisibleCluster {
            instance: 0,
            cluster_slot: t.page.slots[0],
        }),
        storage,
    );
    let mut material = material([0.8, 0.4, 0.2, 1.0], 0);
    material[18] = t.material_flags;
    let materials = init("materials", bytemuck::cast_slice(&material), storage);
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
    upload(gpu, &white, &vec![255u8; (N * N * 4) as usize], 4);
    let white_view = white.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let entries = helio_mats::create_identity_entries(device, binding.max_textures);
    let graph_textures = helio_mats::create_empty_graph_textures(device);
    let demand = helio_mats::create_demand_buffer(device, binding.max_textures);
    let feedback = helio_mats::create_feedback_buffer(device);
    let views: Vec<&wgpu::TextureView> = (0..binding.max_textures).map(|_| &white_view).collect();

    // ── the raster's result and what the shade must write, on the CPU ──
    let clips = t.world.map(|v| cpu_ref::clip(view, proj, v));
    let inv = vp.inverse();
    let mut hw_vis = vec![0u32; (N * N) as usize];
    let mut hw_depth = vec![0f32; (N * N) as usize];
    let mut want: Vec<Option<(Vec2, Vec3)>> = vec![None; (N * N) as usize];
    for y in 0..N {
        for x in 0..N {
            let i = (y * N + x) as usize;
            let pixel = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let ndc = cpu_ref::pixel_ndc(pixel, size);
            let p = inv * Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
            let Some(b) =
                cpu_ref::bary_from_ray(t.world, Vec3::ZERO, (p.truncate() / p.w).normalize())
            else {
                continue;
            };
            if b.iter().any(|v| *v < 1e-3) {
                continue;
            }
            hw_vis[i] = vis_pack(0, 0);
            hw_depth[i] = cpu_ref::depth_at(clips, b);
            let of =
                |corners: &[Vec3; 3]| corners[0] * b[0] + corners[1] * b[1] + corners[2] * b[2];
            let prev = t.prev_vp * of(&t.before).extend(1.0);
            let prev_ndc = Vec2::new(prev.x, prev.y) / prev.w;
            let prev_pixel = Vec2::new((prev_ndc.x * 0.5 + 0.5) * w, (0.5 - prev_ndc.y * 0.5) * h);
            want[i] = Some((pixel - prev_pixel, of(&t.normals).normalize()));
        }
    }
    let covered = want.iter().flatten().count();
    assert!(covered > 100, "the triangle covers only {covered} pixels");
    // A triangle that turns has a point that stands still.
    let moves = want.iter().flatten().map(|(m, _)| m.length()).sum::<f32>() / covered as f32;
    assert!(moves > 0.5, "the triangle moves only {moves} pixels");

    let hw_vis_tex = texture(
        device,
        "hw vis",
        wgpu::TextureFormat::R32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(gpu, &hw_vis_tex, bytemuck::cast_slice(&hw_vis), 4);
    let hw_depth_tex = depth_texture(gpu, "hw depth", &hw_depth);
    let scene_depth_tex = depth_texture(gpu, "scene depth", &vec![0.0; (N * N) as usize]);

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
    let normal_tex = target("normal", G::NORMAL_FORMAT);
    let orm = target("orm", F::Rgba8Unorm);
    let emissive = target("emissive", G::EMISSIVE_FORMAT);
    let surface_tag = texture(
        device,
        "surface tag",
        F::Rg16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let lobes = target("lobes", G::LOBES_FORMAT);
    let specular = target("specular", G::SPECULAR_FORMAT);
    let velocity = target("velocity", F::Rgba16Float);
    let v = |t: &wgpu::Texture| t.create_view(&Default::default());
    let (albedo_v, normal_v, orm_v, emissive_v, surface_v, lobes_v, specular_v, velocity_v) = (
        v(&albedo),
        v(&normal_tex),
        v(&orm),
        v(&emissive),
        v(&surface_tag),
        v(&lobes),
        v(&specular),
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
            published: published.as_ref().map(|(rows, parts)| (rows, parts)),
            poses: poses.as_ref(),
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

    let velocity_px = read_texture(gpu, &velocity, 8, wgpu::TextureAspect::All);
    let normal_px = read_texture(&gpu, &normal_tex, 4, wgpu::TextureAspect::All);
    let orm_px = read_texture(gpu, &orm, 4, wgpu::TextureAspect::All);
    let (mut worst_motion, mut worst_normal) = (0.0f32, 0.0f32);
    let mut roughness = [1.0f32, 0.0];
    for (i, want) in want.iter().enumerate() {
        let got = f16s(&velocity_px, i);
        let Some((moved, normal)) = want else {
            assert_eq!(got, [0.0; 4], "pixel {i}: stray motion");
            continue;
        };
        worst_motion = worst_motion.max((Vec2::new(got[0], got[1]) - *moved).length());
        // Valid (2), moving by itself (1).
        assert_eq!(got[3], 3.0, "pixel {i}: the motion's marker");
        let n = helio_frame_api::rays::stream::unpack_unit(u32::from_le_bytes(
            normal_px[i * 4..i * 4 + 4].try_into().unwrap(),
        ));
        worst_normal = worst_normal.max((Vec3::new(n[0], n[1], n[2]) - *normal).length());
        let rough = f32::from(orm_px[i * 4 + 1]) / 255.0;
        roughness = [roughness[0].min(rough), roughness[1].max(rough)];
    }
    Shaded {
        pixels: covered,
        worst_motion,
        worst_normal,
        roughness,
    }
}
