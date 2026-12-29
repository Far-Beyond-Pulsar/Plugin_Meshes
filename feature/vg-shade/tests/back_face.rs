//! The shade pass turns the normal of a back face of a two-sided material
//! toward the viewer, as the classic fragment does (`mesh_face` in
//! `meshes/feature/gbuffer/shaders/gbuffer.wgsl`: `!front_facing` and
//! `MATERIAL_FLAG_DOUBLE_SIDED` negate the normal and the bitangent sign),
//! and leaves front faces and single-sided materials alone.
//!
//! Six triangles, each its own cluster, object row and material, seen from the
//! origin: front and back, single- and two-sided, and under a mirrored
//! (negative-determinant) transform, which reverses the winding on screen
//! while the object-space winding stays the face's front. Each expectation is
//! derived independently of the shader: the object-space winding normal, taken
//! through the normal matrix, against the vector to the eye. Skips (passes)
//! when no adapter is available.

mod common;

use common::*;
use glam::{Mat3, Mat4, Vec2, Vec3};
use helio_pass_vg_shade::{
    cpu_ref, VgShade, VgShadeGlobals, VgShadeInputs, VgShadeTargets, VgVisibleCluster,
};
use helio_vg_format::{vis_pack, GpuVgInstance};
use wgpu::util::DeviceExt;

/// `helio_mats::FLAG_DOUBLE_SIDED` as the material row's flags word.
const DOUBLE_SIDED: u32 = 1;

struct Case {
    name: &'static str,
    /// Centre of the triangle in the world.
    centre: Vec3,
    /// Reverse the vertex order (the face is seen from its other side).
    reversed: bool,
    /// The object transform mirrors x.
    mirrored: bool,
    double_sided: bool,
}

const CASES: [Case; 6] = [
    Case {
        name: "front, single-sided",
        centre: Vec3::new(-1.1, -0.8, -3.0),
        reversed: false,
        mirrored: false,
        double_sided: false,
    },
    Case {
        name: "front, two-sided",
        centre: Vec3::new(0.0, -0.8, -3.0),
        reversed: false,
        mirrored: false,
        double_sided: true,
    },
    Case {
        name: "back, two-sided",
        centre: Vec3::new(1.1, -0.8, -3.0),
        reversed: true,
        mirrored: false,
        double_sided: true,
    },
    Case {
        name: "back, single-sided",
        centre: Vec3::new(-1.1, 0.8, -3.0),
        reversed: true,
        mirrored: false,
        double_sided: false,
    },
    Case {
        name: "mirrored transform, winding kept (a back face)",
        centre: Vec3::new(0.0, 0.8, -3.0),
        reversed: false,
        mirrored: true,
        double_sided: true,
    },
    Case {
        name: "mirrored transform, winding reversed (a front face)",
        centre: Vec3::new(1.1, 0.8, -3.0),
        reversed: true,
        mirrored: true,
        double_sided: true,
    },
];

impl Case {
    fn scale(&self) -> Mat4 {
        Mat4::from_scale(Vec3::new(if self.mirrored { -1.0 } else { 1.0 }, 1.0, 1.0))
    }

    /// World positions, counter-clockwise toward the camera unless reversed.
    fn world(&self) -> [Vec3; 3] {
        let mut p = [
            Vec3::new(-0.4, -0.4, 0.0),
            Vec3::new(0.4, -0.4, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
        ]
        .map(|v| v + self.centre);
        if self.reversed {
            p.swap(1, 2);
        }
        p
    }

    /// Object positions: the transform maps them to `world`.
    fn object(&self) -> [Vec3; 3] {
        self.world()
            .map(|w| self.scale().inverse().transform_point3(w))
    }

    /// The sign of the normal the G-buffer must hold (+1: the vertex normal).
    fn expected_z(&self) -> f32 {
        let o = self.object();
        let n_object = (o[1] - o[0]).cross(o[2] - o[0]);
        let normal_matrix = Mat3::from_mat4(self.scale()).inverse().transpose();
        let to_eye = Vec3::ZERO - self.world()[0];
        let front = (normal_matrix * n_object).dot(to_eye) > 0.0;
        if front || !self.double_sided {
            1.0
        } else {
            -1.0
        }
    }
}

#[test]
fn a_back_face_of_a_two_sided_material_turns_its_normal_as_the_classic_fragment_does() {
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
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let vp = proj * view;
    let cam =
        helio_core::GpuCameraUniforms::new(view, proj, Vec3::ZERO, 0.1, 100.0, 0, [0.0; 2], vp);
    let camera = init("camera", bytemuck::cast_slice(&[cam, cam]), storage);

    // One cluster per case; its material section selects the object row.
    let uvs = [[0, 0], [0x3c00, 0], [0, 0x3c00]];
    let attrs = attr_rows(uvs);
    let objects: Vec<[[f32; 3]; 3]> = CASES
        .iter()
        .map(|c| c.object().map(|v| v.to_array()))
        .collect();
    let clusters: Vec<_> = objects
        .iter()
        .enumerate()
        .map(|(i, p)| helio_vg_format::testing::TestCluster {
            positions: p,
            tris: &[[0, 1, 2]],
            material: i as u32,
            attrs: Some(&attrs),
        })
        .collect();
    let page = helio_vg_format::testing::TestPage::build(0, &clusters);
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
    let visible: Vec<VgVisibleCluster> = (0..CASES.len())
        .map(|i| VgVisibleCluster {
            instance: 0,
            cluster_slot: page.slots[i],
        })
        .collect();
    let visible = init("visible", bytemuck::cast_slice(&visible), storage);
    let rows: Vec<u32> = CASES
        .iter()
        .enumerate()
        .flat_map(|(i, c)| object_row_with(i as u32, c.scale()))
        .collect();
    let static_objects = init("static_objects", bytemuck::cast_slice(&rows), storage);
    let materials: Vec<u32> = CASES
        .iter()
        .flat_map(|c| {
            let mut m = material([0.8, 0.4, 0.2, 1.0], 0);
            m[18] = if c.double_sided { DOUBLE_SIDED } else { 0 };
            m
        })
        .collect();
    let materials = init("materials", bytemuck::cast_slice(&materials), storage);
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

    // The raster's result, simulated on the CPU: the nearest case's triangle at
    // each pixel (a visibility buffer holds back faces of two-sided surfaces
    // just as it holds front faces).
    let inv = vp.inverse();
    let mut hw_vis = vec![u32::MAX; (N * N) as usize];
    let mut hw_depth = vec![0f32; (N * N) as usize];
    let mut owner = vec![usize::MAX; (N * N) as usize];
    for y in 0..N {
        for x in 0..N {
            let i = (y * N + x) as usize;
            let ndc =
                cpu_ref::pixel_ndc(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), Vec2::new(w, h));
            let p = inv * glam::Vec4::new(ndc.x, ndc.y, 0.5, 1.0);
            let dir = (p.truncate() / p.w).normalize();
            for (k, case) in CASES.iter().enumerate() {
                let tri = case.world();
                let Some(r) = cpu_ref::bary_from_ray(tri, Vec3::ZERO, dir) else {
                    continue;
                };
                if r.iter().any(|v| *v < 1e-3) {
                    continue;
                }
                hw_vis[i] = vis_pack(k as u32, 0);
                hw_depth[i] = cpu_ref::depth_at(tri.map(|v| cpu_ref::clip(view, proj, v)), r);
                owner[i] = k;
            }
        }
    }
    let hw_vis_tex = texture(
        device,
        "hw vis",
        wgpu::TextureFormat::R32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(&gpu, &hw_vis_tex, bytemuck::cast_slice(&hw_vis), 4);
    let hw_depth_tex = depth_texture(&gpu, "hw depth", &hw_depth);
    let scene_depth_tex = depth_texture(&gpu, "scene depth", &vec![0.0; (N * N) as usize]);
    let sw_buffer = init("sw keys", &vec![0u8; (N * N * 8) as usize], storage);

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

    let normal_px = read_texture(&gpu, &normal, 4, wgpu::TextureAspect::All);
    for (k, case) in CASES.iter().enumerate() {
        let mut count = 0;
        let mut worst = 0.0f32;
        for i in (0..(N * N) as usize).filter(|&i| owner[i] == k) {
            let n = helio_frame_api::rays::stream::unpack_unit(u32::from_le_bytes(
                normal_px[i * 4..i * 4 + 4].try_into().unwrap(),
            ));
            worst = worst
                .max((n[0]).abs())
                .max((n[1]).abs())
                .max((n[2] - case.expected_z()).abs());
            count += 1;
        }
        eprintln!(
            "{}: {count} pixels, expected normal z {:+}, worst error {worst:.4}",
            case.name,
            case.expected_z()
        );
        assert!(count > 40, "{}: only {count} pixels", case.name);
        assert!(
            worst < 0.01,
            "{}: the G-buffer normal is off by {worst} (expected z {:+})",
            case.name,
            case.expected_z()
        );
    }
}
