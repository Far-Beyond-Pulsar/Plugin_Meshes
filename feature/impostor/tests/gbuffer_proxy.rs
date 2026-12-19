//! The far proxy against its old self, on a GPU: one baked crown drawn through `vs_far` by the drawer's
//! shader and by the shader as it was before the hull (the file named by `IMPOSTOR_OLD_GBUFFER`), from
//! several eyes, every G-buffer target and the depth compared byte for byte, and the fragments each
//! rectangle launches counted (a trivial fragment entry appended to both, no depth test).
//! Skipped without a GPU or without the variable.
//!
//! And the drawer's G-buffer with the march's skip grids against without (`the_skip_grids_draw_the_same_g_buffer`),
//! which needs only a GPU.

mod common;

use common::{bake, device, Paint};
use glam::{Mat4, Vec2, Vec3, Vec4};
use helio_core::GpuCameraUniforms;
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::ViewMapping;
use helio_mesh_api::GpuInstanceData;
use helio_pass_impostor::pass::{conservative_draw_source, draw_source, snippets};
use helio_pass_impostor::{ImpostorAtlas, ImpostorMarch, MARCH_WGSL};
const PROXY_WGSL: &str = include_str!("../shaders/impostor_proxy.wgsl");
use wgpu::util::DeviceExt;

const W: u32 = 512;
const H: u32 = 512;
const COUNT_ENTRY: &str = "\n@fragment\nfn fs_count(in: VertexOutput) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n";

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / 16777216.0
    }
}

/// An ellipsoidal crown of double-sided leaf cards on a thin trunk.
fn crown() -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec2>, Vec<Vec4>, Vec<u32>, Vec<u32>) {
    let mut rng = Rng(7);
    let (mut p, mut n, mut uv, mut t, mut i, mut m) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut quad = |c: Vec3, a: Vec3, b: Vec3| {
        let nn = a.cross(b).normalize();
        let base = p.len() as u32;
        for corner in [c - a - b, c + a - b, c + a + b, c - a + b] {
            p.push(corner);
            n.push(nn);
            uv.push(Vec2::ZERO);
            t.push(Vec4::ZERO);
        }
        i.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        m.extend([0, 0]);
    };
    for _ in 0..600 {
        let d = Vec3::new(rng.f() * 2.0 - 1.0, rng.f() * 2.0 - 1.0, rng.f() * 2.0 - 1.0);
        if d.length() > 1.0 {
            continue;
        }
        let c = Vec3::new(d.x * 5.0, 8.0 + d.y * 4.0, d.z * 4.0);
        let a = Vec3::new(rng.f() - 0.5, rng.f() - 0.5, rng.f() - 0.5).normalize() * 0.7;
        let b = a.cross(Vec3::new(rng.f(), rng.f(), rng.f()).normalize()).normalize() * 0.7;
        quad(c, a, b);
    }
    quad(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.2, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0));
    quad(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 0.0, 0.2), Vec3::new(0.0, 2.0, 0.0));
    (p, n, uv, t, i, m)
}

fn camera(eye: Vec3, target: Vec3) -> GpuCameraUniforms {
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    let proj = Mat4::perspective_infinite_reverse_rh(0.5, W as f32 / H as f32, 0.1);
    let vp = proj * view;
    GpuCameraUniforms {
        view: view.to_cols_array(),
        proj: proj.to_cols_array(),
        view_proj: vp.to_cols_array(),
        inv_view_proj: vp.inverse().to_cols_array(),
        position_near: [eye.x, eye.y, eye.z, 0.1],
        forward_far: {
            let f = (target - eye).normalize();
            [f.x, f.y, f.z, 10000.0]
        },
        jitter_frame: [0.0; 4],
        prev_view_proj: vp.to_cols_array(),
        clip_plane: [0.0; 4],
        view_info: [0; 4],
    }
}

fn pipeline(
    device: &wgpu::Device,
    layouts: &wgpu::PipelineLayout,
    source: &str,
    conservative: bool,
    entry: &str,
    count: bool,
) -> wgpu::RenderPipeline {
    let mut source = source.to_owned();
    if count {
        source.push_str(COUNT_ENTRY);
    }
    let module = helio_core::shader::module_with(device, "proxy test", source.as_str(), snippets());
    let mut constants = vec![(helio_frame_api::view::CLIP_CONSTANT, 0.0)];
    constants.extend(
        ImpostorMarch { shell: 0.12, max_steps: 40, refine_steps: 6, mip_bias: -0.75, trilinear: true, settle_magnified: true }
            .constants(),
    );
    constants.push(("IMPOSTOR_CONSERVATIVE_DEPTH", f64::from(u8::from(conservative))));
    let targets = helio_frame_api::gbuffer::color_targets();
    let count_target = [Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })];
    helio_core::shader::create_render_pipeline(
        device,
        wgpu::RenderPipelineDescriptor {
            label: Some("proxy test"),
            layout: Some(layouts),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                buffers: &[Some(helio_mesh_api::DRAW_SLOT_LAYOUT)],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: (!count).then(|| wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if count { "fs_count" } else { "fs_main" }),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                targets: if count { &count_target } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        },
    )
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture, aspect: wgpu::TextureAspect, bytes: u32) -> Vec<u8> {
    let padded = (W * bytes).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(padded * H),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(H) },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let mut out = vec![];
    for row in 0..H as usize {
        out.extend_from_slice(&data[row * padded as usize..row * padded as usize + (W * bytes) as usize]);
    }
    out
}

#[test]
fn the_hull_rectangle_draws_the_same_g_buffer_with_fewer_fragments() {
    let Ok(old_path) = std::env::var("IMPOSTOR_OLD_GBUFFER") else {
        eprintln!("IMPOSTOR_OLD_GBUFFER not set: skipped");
        return;
    };
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let (p, n, uv, t, i, m) = crown();
    let mesh = Mesh { positions: &p, normals: &n, uvs: &uv, tangents: &t, indices: &i, materials: &m };
    let options = BakeOptions { mapping: ViewMapping::Hemisphere, grid: 12, resolution: 128, supersample: 2, occlusion_rays: 0, ..Default::default() };
    let impostor = bake(&device, &queue, &mesh, &[Paint { colour: [0.2, 0.5, 0.15], hole: false }], &options);
    let atlas_layout = ImpostorAtlas::layout(&device, wgpu::ShaderStages::VERTEX_FRAGMENT);
    let atlas = ImpostorAtlas::new(&device, &queue, &atlas_layout, &impostor, "proxy test");

    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vf, ty, count: None };
    let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, buf(read_only)),
            entry(1, buf(wgpu::BufferBindingType::Uniform)),
            entry(2, buf(read_only)),
            entry(3, buf(read_only)),
            entry(4, buf(read_only)),
            entry(5, buf(read_only)),
        ],
    });
    let layouts = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout), Some(&atlas_layout)],
        immediate_size: 0,
    });

    let conservative = device.features().contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
    let new_source = if conservative { conservative_draw_source() } else { draw_source() };
    let mut old_source = format!("{}\n{MARCH_WGSL}\n{PROXY_WGSL}", std::fs::read_to_string(&old_path).expect("the old shader"));
    if conservative {
        old_source = old_source.replacen("@fragment\nfn fs_main(", "@fragment @early_depth_test(less_equal)\nfn fs_main(", 1);
    }
    let sources = [("old", old_source.replace("\r\n", "\n")), ("new", new_source)];

    let init = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
    };
    let st = wgpu::BufferUsages::STORAGE;
    let model = Mat4::from_translation(Vec3::new(3.0, 0.0, -2.0));
    let instance = GpuInstanceData {
        model: model.to_cols_array(),
        normal_mat: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        bounds: [3.0, 8.0, -2.0, 12.0],
        prev_model: model.to_cols_array(),
        mesh_id: 0,
        material_id: 0,
        flags: 0,
        object_row: 0,
    };
    let instances = init("instances", bytemuck::bytes_of(&instance), st);
    let visible = init("visible", bytemuck::bytes_of(&0u32), st);
    let spaces = init("spaces", bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()), st);
    let slots = init("slots", bytemuck::bytes_of(&0u32), wgpu::BufferUsages::VERTEX);
    let mut globals = [0u8; 32];
    globals[0..4].copy_from_slice(&(W as f32).to_le_bytes());
    globals[4..8].copy_from_slice(&(H as f32).to_le_bytes());
    globals[12..16].copy_from_slice(&1u32.to_le_bytes());
    let globals = init("globals", &globals, wgpu::BufferUsages::UNIFORM);

    // Eyes: far, high, low and oblique, at distances where the far band draws.
    let target = Vec3::new(3.0, 8.0, -2.0);
    let eyes = [
        Vec3::new(260.0, 60.0, 90.0),
        Vec3::new(-420.0, 160.0, 150.0),
        Vec3::new(40.0, 520.0, 60.0),
        Vec3::new(-90.0, 30.0, -700.0),
        Vec3::new(120.0, 25.0, 140.0),
        Vec3::new(900.0, 300.0, -300.0),
    ];
    let mut all_equal = true;
    let (mut frag_old, mut frag_new) = (0u64, 0u64);
    for (e, eye) in eyes.iter().enumerate() {
        let cam = camera(*eye, target);
        let cams = init("cameras", bytemuck::cast_slice(&[cam, cam]), st);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[&cams, &globals, &instances, &visible, &spaces, &spaces]
                .iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry { binding: binding as u32, resource: b.as_entire_binding() })
                .collect::<Vec<_>>(),
        });
        let mut images: Vec<Vec<Vec<u8>>> = vec![];
        let mut counts = vec![];
        for (name, source) in &sources {
            let pipe = pipeline(&device, &layouts, source, conservative, "vs_far", false);
            let count_pipe = pipeline(&device, &layouts, source, conservative, "vs_far", true);
            let make = |format| device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let colours: Vec<wgpu::Texture> = helio_frame_api::gbuffer::TARGET_FORMATS.iter().map(|f| make(*f)).collect();
            let depth = make(wgpu::TextureFormat::Depth32Float);
            let counted = make(wgpu::TextureFormat::Rgba8Unorm);
            let views: Vec<wgpu::TextureView> = colours.iter().map(|t| t.create_view(&Default::default())).collect();
            let depth_view = depth.create_view(&Default::default());
            let counted_view = counted.create_view(&Default::default());
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = views
                    .iter()
                    .map(|v| Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } }))
                    .collect();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &attachments,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &group, &[]);
                pass.set_bind_group(1, atlas.bind_group(), &[]);
                pass.set_vertex_buffer(0, slots.slice(..));
                pass.draw(0..6, 0..1);
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &counted_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                    ..Default::default()
                });
                pass.set_pipeline(&count_pipe);
                pass.set_bind_group(0, &group, &[]);
                pass.set_bind_group(1, atlas.bind_group(), &[]);
                pass.set_vertex_buffer(0, slots.slice(..));
                pass.draw(0..6, 0..1);
            }
            queue.submit([encoder.finish()]);
            let start = std::time::Instant::now();
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            assert!(start.elapsed().as_secs_f32() < 2.0, "{name}: a stall");
            let mut set: Vec<Vec<u8>> = colours
                .iter()
                .map(|t| read(&device, &queue, t, wgpu::TextureAspect::All, t.format().block_copy_size(None).unwrap()))
                .collect();
            set.push(read(&device, &queue, &depth, wgpu::TextureAspect::DepthOnly, 4));
            images.push(set);
            let c = read(&device, &queue, &counted, wgpu::TextureAspect::All, 4);
            counts.push(c.chunks_exact(4).filter(|p| p[3] != 0).count() as u64);
        }
        let diff: usize = images[0].iter().zip(&images[1]).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).sum();
        let hits = images[1].last().unwrap().chunks_exact(4).filter(|p| p != &[0, 0, 0, 0]).count();
        eprintln!("eye {e}: differing bytes {diff}; hit pixels {hits}; fragments old {} new {}", counts[0], counts[1]);
        all_equal &= diff == 0;
        frag_old += counts[0];
        frag_new += counts[1];
    }
    eprintln!("fragments old {frag_old} new {frag_new}: {:.2}x", frag_old as f64 / frag_new.max(1) as f64);
    assert!(all_equal, "the hull rectangle changed a pixel");
    assert!(frag_new <= frag_old);
}

/// The drawer's G-buffer with the march's skip grids and without: one baked crown drawn as the near
/// box (`vs_main`) and as the far rectangle (`vs_far`) from near and far eyes, on two frame indices,
/// every G-buffer target and the depth compared byte for byte between an atlas bound with its grids
/// (`AtlasTexels::with_coarse`) and the same atlas bound without. Skipped without a GPU.
#[test]
fn the_skip_grids_draw_the_same_g_buffer() {
    use helio_pass_impostor::{AtlasGpu, AtlasTexels};
    use std::sync::Arc;
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let (p, n, uv, t, i, m) = crown();
    let mesh = Mesh { positions: &p, normals: &n, uvs: &uv, tangents: &t, indices: &i, materials: &m };
    let options = BakeOptions { mapping: ViewMapping::Hemisphere, grid: 12, resolution: 128, supersample: 2, occlusion_rays: 0, ..Default::default() };
    let impostor = bake(&device, &queue, &mesh, &[Paint { colour: [0.2, 0.5, 0.15], hole: false }], &options);
    let atlas_layout = ImpostorAtlas::layout(&device, wgpu::ShaderStages::VERTEX_FRAGMENT);
    let bind = |texels: AtlasTexels| {
        let gpu = AtlasGpu::new(&device, &queue, Arc::new(texels), "skip test", None);
        gpu.advance(&queue, 0);
        ImpostorAtlas::bind(&device, &atlas_layout, gpu)
    };
    let atlases = [bind(AtlasTexels::raw(&impostor)), bind(AtlasTexels::raw(&impostor).with_coarse())];
    assert!(atlases[0].gpu().coarse_bytes() == 0 && atlases[1].gpu().coarse_bytes() > 0);

    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vf, ty, count: None };
    let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, buf(read_only)),
            entry(1, buf(wgpu::BufferBindingType::Uniform)),
            entry(2, buf(read_only)),
            entry(3, buf(read_only)),
            entry(4, buf(read_only)),
            entry(5, buf(read_only)),
        ],
    });
    let layouts = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout), Some(&atlas_layout)],
        immediate_size: 0,
    });
    let conservative = device.features().contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
    let source = if conservative { conservative_draw_source() } else { draw_source() };
    let pipes = [
        (pipeline(&device, &layouts, &source, conservative, "vs_main", false), 36u32),
        (pipeline(&device, &layouts, &source, conservative, "vs_far", false), 6u32),
    ];

    let init = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
    };
    let st = wgpu::BufferUsages::STORAGE;
    let model = Mat4::from_translation(Vec3::new(3.0, 0.0, -2.0));
    let instance = GpuInstanceData {
        model: model.to_cols_array(),
        normal_mat: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        bounds: [3.0, 8.0, -2.0, 12.0],
        prev_model: model.to_cols_array(),
        mesh_id: 0,
        material_id: 0,
        flags: 0,
        object_row: 0,
    };
    let instances = init("instances", bytemuck::bytes_of(&instance), st);
    let visible = init("visible", bytemuck::bytes_of(&0u32), st);
    let spaces = init("spaces", bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()), st);
    let slots = init("slots", bytemuck::bytes_of(&0u32), wgpu::BufferUsages::VERTEX);

    let target = Vec3::new(3.0, 8.0, -2.0);
    // Near (the atlas magnified), middling and far; level, low and from above.
    let eyes = [
        Vec3::new(18.0, 9.0, 10.0),
        Vec3::new(-25.0, 30.0, 5.0),
        Vec3::new(40.0, 3.0, -45.0),
        Vec3::new(10.0, 90.0, 20.0),
        Vec3::new(260.0, 60.0, 90.0),
        Vec3::new(-90.0, 30.0, -700.0),
    ];
    let (mut differing, mut hit_pixels) = (0usize, 0usize);
    for frame in [1u32, 2] {
        let mut globals = [0u8; 32];
        globals[0..4].copy_from_slice(&(W as f32).to_le_bytes());
        globals[4..8].copy_from_slice(&(H as f32).to_le_bytes());
        globals[8..12].copy_from_slice(&frame.to_le_bytes());
        globals[12..16].copy_from_slice(&1u32.to_le_bytes());
        let globals = init("globals", &globals, wgpu::BufferUsages::UNIFORM);
        for eye in &eyes {
            let cam = camera(*eye, target);
            let cams = init("cameras", bytemuck::cast_slice(&[cam, cam]), st);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[&cams, &globals, &instances, &visible, &spaces, &spaces]
                    .iter()
                    .enumerate()
                    .map(|(binding, b)| wgpu::BindGroupEntry { binding: binding as u32, resource: b.as_entire_binding() })
                    .collect::<Vec<_>>(),
            });
            for (pipe, vertices) in &pipes {
                let mut images: Vec<Vec<Vec<u8>>> = vec![];
                for atlas in &atlases {
                    let make = |format| device.create_texture(&wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let colours: Vec<wgpu::Texture> = helio_frame_api::gbuffer::TARGET_FORMATS.iter().map(|f| make(*f)).collect();
                    let depth = make(wgpu::TextureFormat::Depth32Float);
                    let views: Vec<wgpu::TextureView> = colours.iter().map(|t| t.create_view(&Default::default())).collect();
                    let depth_view = depth.create_view(&Default::default());
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = views
                            .iter()
                            .map(|v| Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } }))
                            .collect();
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: None,
                            color_attachments: &attachments,
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: &depth_view,
                                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                                stencil_ops: None,
                            }),
                            ..Default::default()
                        });
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &group, &[]);
                        pass.set_bind_group(1, atlas.bind_group(), &[]);
                        pass.set_vertex_buffer(0, slots.slice(..));
                        pass.draw(0..*vertices, 0..1);
                    }
                    queue.submit([encoder.finish()]);
                    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
                    let mut set: Vec<Vec<u8>> = colours
                        .iter()
                        .map(|t| read(&device, &queue, t, wgpu::TextureAspect::All, t.format().block_copy_size(None).unwrap()))
                        .collect();
                    set.push(read(&device, &queue, &depth, wgpu::TextureAspect::DepthOnly, 4));
                    images.push(set);
                }
                let diff: usize = images[0].iter().zip(&images[1]).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).sum();
                let hits = images[0].last().unwrap().chunks_exact(4).filter(|p| p != &[0, 0, 0, 0]).count();
                eprintln!("frame {frame} eye {eye} {vertices} vertices: differing bytes {diff}; hit pixels {hits}");
                differing += diff;
                hit_pixels += hits;
            }
        }
    }
    assert!(hit_pixels > 10_000, "the crown was drawn: {hit_pixels} pixels");
    assert_eq!(differing, 0, "the skip grids changed the G-buffer");
}
