//! The far proxies against the box they stand for, on a GPU: one baked crown drawn by the drawer's own
//! program through its box (`vs_main`), its rectangle and its silhouette hexagon (`vs_far`), from
//! several eyes.
//!
//! What must hold follows from the proxies' construction. A fragment's ray is made from its pixel and
//! the camera (`impostor_ray`), so what it finds does not depend on the proxy that launched it: the
//! G-buffer through every proxy is the box's to the last bit. The hexagon is the box's silhouette, so it
//! covers the pixels the box does; the rectangle contains it. Both launch one fragment a pixel, where
//! the box launches its front faces' and its back faces'.
//!
//! The ray itself is checked against one worked out here in double precision from the camera's
//! matrices, for perspective, jittered, off-centre (an eye of a headset) and orthographic cameras.
//!
//! The near hull's outline (`vs_hull`) stands for the box too: its G-buffer is the box's byte for byte,
//! near and far, through placed and mirrored instances, both view mappings, several atlas resolutions and
//! an orthographic camera, with fewer fragments up close.
//!
//! The debug program draws the same surface through the same proxies, and each view it paints only
//! replaces the albedo. Skipped without a GPU.

#![expect(clippy::disallowed_methods)]

mod common;

use common::{bake, device, Paint};
use glam::{DMat4, DVec3, DVec4, Mat3, Mat4, Vec2, Vec3, Vec4};
use helio_core::CommandRecorder;
use helio_core::GpuCameraUniforms;
use helio_impostor_bake::reference::{sample, Reconstruction};
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::{frame_bounds, pick_frames, Impostor, ViewMapping};
use helio_mesh_api::GpuInstanceData;
use helio_pass_impostor::pass::{conservative_draw_source, draw_source, snippets};
use helio_pass_impostor::{hull_layout, views, HullBuilder, ImpostorAtlas, ImpostorMarch};
use wgpu::util::DeviceExt;

const W: u32 = 512;
const H: u32 = 512;
const COUNTED: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const COUNT_ENTRY: &str = "\n@fragment\nfn fs_count(in: VertexOutput) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n";

/// The motion's place among the targets (`gbuffer::TARGETS`): the last colour target.
const MOTION: usize = helio_frame_api::gbuffer::TARGET_FORMATS.len() - 1;

/// The crown's middle, and eyes at distances where the far band draws: far, high, low and oblique.
const TARGET: Vec3 = Vec3::new(3.0, 8.0, -2.0);
const EYES: [Vec3; 6] = [
    Vec3::new(260.0, 60.0, 90.0),
    Vec3::new(-420.0, 160.0, 150.0),
    Vec3::new(40.0, 520.0, 60.0),
    Vec3::new(-90.0, 30.0, -700.0),
    Vec3::new(120.0, 25.0, 140.0),
    Vec3::new(900.0, 300.0, -300.0),
];

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / 16777216.0
    }
}

/// An ellipsoidal crown of double-sided leaf cards on a thin trunk.
fn crown() -> (
    Vec<Vec3>,
    Vec<Vec3>,
    Vec<Vec2>,
    Vec<Vec4>,
    Vec<u32>,
    Vec<u32>,
) {
    let mut rng = Rng(7);
    let (mut p, mut n, mut uv, mut t, mut i, mut m) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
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
        let d = Vec3::new(
            rng.f() * 2.0 - 1.0,
            rng.f() * 2.0 - 1.0,
            rng.f() * 2.0 - 1.0,
        );
        if d.length() > 1.0 {
            continue;
        }
        let c = Vec3::new(d.x * 5.0, 8.0 + d.y * 4.0, d.z * 4.0);
        let a = Vec3::new(rng.f() - 0.5, rng.f() - 0.5, rng.f() - 0.5).normalize() * 0.7;
        let b = a
            .cross(Vec3::new(rng.f(), rng.f(), rng.f()).normalize())
            .normalize()
            * 0.7;
        quad(c, a, b);
    }
    quad(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.2, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    );
    quad(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, 0.2),
        Vec3::new(0.0, 2.0, 0.0),
    );
    (p, n, uv, t, i, m)
}

fn camera(eye: Vec3, target: Vec3) -> GpuCameraUniforms {
    let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
        0.5,
        W as f32 / H as f32,
        0.1,
    );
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

/// A way the crown is drawn: the drawer's program or its debug one, through one of the proxies.
#[derive(Clone, Copy)]
struct Draw {
    entry: &'static str,
    hexagon: bool,
    vertices: u32,
    /// Binds the atlas's near hulls as group 2.
    hull: bool,
}

const BOX: Draw = Draw {
    entry: "vs_main",
    hexagon: false,
    vertices: 36,
    hull: false,
};
const RECTANGLE: Draw = Draw {
    entry: "vs_far",
    hexagon: false,
    vertices: 6,
    hull: false,
};
const HEXAGON: Draw = Draw {
    entry: "vs_far",
    hexagon: true,
    vertices: 12,
    hull: false,
};
const DEBUG_BOX: Draw = Draw {
    entry: "vs_debug",
    hexagon: false,
    vertices: 36,
    hull: false,
};
const DEBUG_RECTANGLE: Draw = Draw {
    entry: "vs_debug_far",
    hexagon: false,
    vertices: 6,
    hull: false,
};
const DEBUG_HEXAGON: Draw = Draw {
    entry: "vs_debug_far",
    hexagon: true,
    vertices: 12,
    hull: false,
};

const HULL: Draw = Draw {
    entry: "vs_hull",
    hexagon: false,
    vertices: 36,
    hull: true,
};

/// `draw`'s pipeline, made as `ImpostorGBufferPass` and its debug kit make theirs; `count` replaces the
/// fragment stage by one that marks the pixels the proxy covers.
fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    draw: Draw,
    count: bool,
) -> wgpu::RenderPipeline {
    let conservative = device
        .features()
        .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
    let debug = draw.entry.starts_with("vs_debug");
    let mut source = match (debug, conservative) {
        (false, false) => draw_source(),
        (false, true) => conservative_draw_source(),
        (true, false) => views::debug_draw_source(),
        (true, true) => views::conservative_debug_source(),
    };
    if count {
        source.push_str(COUNT_ENTRY);
    }
    let of_views = views::view_snippets();
    let module = helio_core::shader::module_with(
        device,
        "proxy test",
        source.as_str(),
        if debug { &of_views } else { snippets() },
    );
    let mut constants = vec![(helio_frame_api::view::CLIP_CONSTANT, 0.0)];
    constants.extend(
        ImpostorMarch {
            shell: 0.12,
            views: 3,
            mip_bias: -0.75,
            trilinear: true,
            settle_magnified: true,
            skip_empty: true,
            ..ImpostorMarch::default()
        }
        .constants(),
    );
    constants.push((
        "IMPOSTOR_CONSERVATIVE_DEPTH",
        f64::from(u8::from(conservative)),
    ));
    let hexagon = [("IMPOSTOR_FAR_HEXAGON", 1.0)];
    let targets = helio_frame_api::gbuffer::color_targets();
    let count_target = [Some(wgpu::ColorTargetState {
        format: COUNTED,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    // The hull's vertex stage picks with the march's constants.
    let vertex: &[(&str, f64)] = if draw.hexagon {
        &hexagon
    } else if draw.hull {
        &constants
    } else {
        &[]
    };
    helio_core::shader::create_render_pipeline(
        device,
        wgpu::RenderPipelineDescriptor {
            label: Some("proxy test"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(draw.entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: vertex,
                    ..Default::default()
                },
                buffers: &[Some(helio_mesh_api::DRAW_SLOT_LAYOUT)],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: (draw.vertices == BOX.vertices).then_some(wgpu::Face::Back),
                ..Default::default()
            },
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
                entry_point: Some(match (count, debug) {
                    (true, _) => "fs_count",
                    (false, false) => "fs_main",
                    (false, true) => "fs_debug",
                }),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: if count { &count_target } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        },
    )
}

fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    aspect: wgpu::TextureAspect,
    bytes: u32,
) -> Vec<u8> {
    let padded = (W * bytes).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(padded * H),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let mut out = vec![];
    for row in 0..H as usize {
        out.extend_from_slice(
            &data[row * padded as usize..row * padded as usize + (W * bytes) as usize],
        );
    }
    out
}

/// The baked crown, placed, and what every program that draws it binds.
struct Stage {
    device: wgpu::Device,
    queue: wgpu::Queue,
    atlas: ImpostorAtlas,
    /// The baked maps the atlas was made from, for the reference march.
    impostor: Impostor,
    atlas_layout: wgpu::BindGroupLayout,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    hull_pipeline_layout: wgpu::PipelineLayout,
    hull_layout: wgpu::BindGroupLayout,
    /// The bindings that no view changes: 1 to 5, and the counters at 7.
    globals: wgpu::Buffer,
    instances: wgpu::Buffer,
    visible: wgpu::Buffer,
    spaces: wgpu::Buffer,
    stats: wgpu::Buffer,
    slots: wgpu::Buffer,
}

impl Stage {
    fn new() -> Option<Self> {
        Self::baked(ViewMapping::Hemisphere, 128)
    }

    /// The crown baked with `mapping` at `resolution` texels a frame.
    fn baked(mapping: ViewMapping, resolution: u32) -> Option<Self> {
        let (device, queue) = device()?;
        let (p, n, uv, t, i, m) = crown();
        let mesh = Mesh {
            positions: &p,
            normals: &n,
            uvs: &uv,
            tangents: &t,
            indices: &i,
            materials: &m,
        };
        let options = BakeOptions {
            mapping,
            grid: 12,
            resolution,
            supersample: 2,
            occlusion_rays: 0,
            ..Default::default()
        };
        let impostor = bake(
            &device,
            &queue,
            &mesh,
            &[Paint {
                colour: [0.2, 0.5, 0.15],
                hole: false,
            }],
            &options,
        );
        Some(Self::of(device, queue, impostor))
    }

    /// The stage of an already baked atlas.
    fn of(device: wgpu::Device, queue: wgpu::Queue, impostor: Impostor) -> Self {
        let atlas_layout = ImpostorAtlas::layout(
            &device,
            wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
        );
        let atlas = ImpostorAtlas::new(&device, &queue, &atlas_layout, &impostor, "proxy test");

        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let uniform = wgpu::BufferBindingType::Uniform;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("proxy test"),
            entries: &[
                entry(0, both, read_only),
                entry(1, both, uniform),
                entry(2, both, read_only),
                entry(3, both, read_only),
                entry(4, both, read_only),
                entry(5, both, read_only),
                entry(6, fragment, uniform),
                entry(
                    7,
                    fragment,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("proxy test"),
            bind_group_layouts: &[Some(&layout), Some(&atlas_layout)],
            immediate_size: 0,
        });

        let hull_layout = hull_layout(&device);
        let hull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("proxy test hull"),
            bind_group_layouts: &[Some(&layout), Some(&atlas_layout), Some(&hull_layout)],
            immediate_size: 0,
        });
        let builder = HullBuilder::new(&device);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut cmds = CommandRecorder::from_encoder(&mut encoder);
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            assert!(builder.record(&device, &mut pass, atlas.gpu()));
            assert!(
                !builder.record(&device, &mut pass, atlas.gpu()),
                "built once"
            );
        }
        queue.submit([encoder.finish()]);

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
        let mut globals = [0u8; 32];
        globals[0..4].copy_from_slice(&(W as f32).to_le_bytes());
        globals[4..8].copy_from_slice(&(H as f32).to_le_bytes());
        globals[12..16].copy_from_slice(&1u32.to_le_bytes());
        globals[24..28].copy_from_slice(&1f32.to_le_bytes());
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            globals: init("globals", &globals, wgpu::BufferUsages::UNIFORM),
            instances: init(
                "instances",
                bytemuck::bytes_of(&instance),
                storage | wgpu::BufferUsages::COPY_DST,
            ),
            visible: init("visible", bytemuck::bytes_of(&0u32), storage),
            spaces: init(
                "spaces",
                bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()),
                storage,
            ),
            stats: init("stats", &[0; 16], storage),
            slots: init(
                "slots",
                bytemuck::bytes_of(&0u32),
                wgpu::BufferUsages::VERTEX,
            ),
            atlas,
            impostor,
            atlas_layout,
            layout,
            pipeline_layout,
            hull_pipeline_layout,
            hull_layout,
            device,
            queue,
        }
    }

    fn pipeline(&self, draw: Draw, count: bool) -> wgpu::RenderPipeline {
        let layout = if draw.hull {
            &self.hull_pipeline_layout
        } else {
            &self.pipeline_layout
        };
        pipeline(&self.device, layout, draw, count)
    }

    /// What `eye` sees with the debug program painting `view`.
    fn group(&self, eye: Vec3, view: u32) -> wgpu::BindGroup {
        self.group_of(camera(eye, TARGET), view)
    }

    fn group_of(&self, camera: GpuCameraUniforms, view: u32) -> wgpu::BindGroup {
        let init = |contents: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("proxy test view"),
                    contents,
                    usage,
                })
        };
        let cameras = init(
            bytemuck::cast_slice(&[camera, camera]),
            wgpu::BufferUsages::STORAGE,
        );
        // `DrawDebug`: the view, the switch in pixels, the instances drawn.
        let debug = init(
            bytemuck::cast_slice(&[view, 64f32.to_bits(), 1, 0]),
            wgpu::BufferUsages::UNIFORM,
        );
        let buffers = [
            &cameras,
            &self.globals,
            &self.instances,
            &self.visible,
            &self.spaces,
            &self.spaces,
            &debug,
            &self.stats,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("proxy test"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    /// Draws the crown and reads the targets back, tightly packed; the depth last where there is one.
    fn draw(
        &self,
        pipeline: &wgpu::RenderPipeline,
        group: &wgpu::BindGroup,
        draw: Draw,
        formats: &[wgpu::TextureFormat],
        depth: bool,
    ) -> Vec<Vec<u8>> {
        let make = |format| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("proxy test target"),
                size: wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let colours: Vec<wgpu::Texture> = formats.iter().map(|&format| make(format)).collect();
        let depth = depth.then(|| make(wgpu::TextureFormat::Depth32Float));
        let colour_views: Vec<wgpu::TextureView> = colours
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect();
        let depth_view = depth.as_ref().map(|t| t.create_view(&Default::default()));
        let attachments: Vec<_> = colour_views
            .iter()
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("proxy test"),
                color_attachments: &attachments,
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.set_bind_group(1, self.atlas.bind_group(), &[]);
            if draw.hull {
                let hulls = self.atlas.hull_group(&self.device, &self.hull_layout);
                pass.set_bind_group(2, hulls.expect("the hulls were built"), &[]);
            }
            pass.set_vertex_buffer(0, self.slots.slice(..));
            pass.draw(0..draw.vertices, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        let all = wgpu::TextureAspect::All;
        let mut images: Vec<Vec<u8>> = colours
            .iter()
            .map(|t| {
                read(
                    &self.device,
                    &self.queue,
                    t,
                    all,
                    t.format().block_copy_size(None).expect("a colour format"),
                )
            })
            .collect();
        images.extend(depth.iter().map(|t| {
            read(
                &self.device,
                &self.queue,
                t,
                wgpu::TextureAspect::DepthOnly,
                4,
            )
        }));
        images
    }

    fn gbuffer(
        &self,
        pipeline: &wgpu::RenderPipeline,
        group: &wgpu::BindGroup,
        draw: Draw,
    ) -> Vec<Vec<u8>> {
        self.draw(
            pipeline,
            group,
            draw,
            &helio_frame_api::gbuffer::TARGET_FORMATS,
            true,
        )
    }

    /// The pixels `draw`'s proxy covers.
    fn covered(
        &self,
        pipeline: &wgpu::RenderPipeline,
        group: &wgpu::BindGroup,
        draw: Draw,
    ) -> Vec<bool> {
        self.draw(pipeline, group, draw, &[COUNTED], false)[0]
            .chunks_exact(4)
            .map(|p| p[3] != 0)
            .collect()
    }
}

/// The depth of each pixel, of what [`Stage::gbuffer`] read.
fn depths(images: &[Vec<u8>]) -> Vec<f32> {
    images
        .last()
        .expect("the depth")
        .chunks_exact(4)
        .map(|d| f32::from_le_bytes([d[0], d[1], d[2], d[3]]))
        .collect()
}

fn count(pixels: &[bool]) -> usize {
    pixels.iter().filter(|&&p| p).count()
}

/// How the crown one proxy drew differs from the crown the box drew.
struct Difference {
    /// Pixels hit through one of the two only.
    hit: usize,
    /// Pixels of another surface: another texel in any target but the motion.
    surface: usize,
    /// The furthest any pixel hit through both moved, relative to its depth.
    depth: f32,
    /// The furthest any channel of the motion is from the box's.
    motion: f32,
}

/// `with_albedo` off leaves the albedo out: a debug view paints it.
fn difference(reference: &[Vec<u8>], images: &[Vec<u8>], with_albedo: bool) -> Difference {
    let texel = |image: &[u8], at: usize| {
        let size = image.len() / (W * H) as usize;
        image[at * size..][..size].to_vec()
    };
    let (depth, theirs) = (depths(reference), depths(images));
    let mut found = Difference {
        hit: 0,
        surface: 0,
        depth: 0.0,
        motion: 0.0,
    };
    for at in 0..(W * H) as usize {
        match (depth[at] > 0.0, theirs[at] > 0.0) {
            (false, false) => continue,
            (true, true) => {}
            _ => {
                found.hit += 1;
                continue;
            }
        }
        found.depth = found.depth.max((depth[at] - theirs[at]).abs() / depth[at]);
        let first = usize::from(!with_albedo);
        if (first..MOTION).any(|target| texel(&reference[target], at) != texel(&images[target], at))
        {
            found.surface += 1;
        }
        let motion = |image: &[Vec<u8>]| -> Vec<f32> {
            texel(&image[MOTION], at)
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        };
        let moved = motion(reference)
            .into_iter()
            .zip(motion(images))
            .map(|(a, b)| (a - b).abs());
        found.motion = moved.fold(found.motion, f32::max);
    }
    found
}

impl Difference {
    /// The same ray in another program (the debug one is compiled with its counters and paints) may
    /// round differently. That moves a hit by parts in a million, and where the march's choice was a tie (which sample a crossing is found
    /// at) it lands on the neighbouring one: a pixel in a hundred at most.
    fn assert_rounding(&self, what: &str, hits: usize) {
        let ties = 1 + hits / 100;
        assert!(
            self.hit <= ties,
            "{what}: {} of {hits} pixels are hit through one proxy only",
            self.hit
        );
        assert!(
            self.surface <= ties,
            "{what}: {} of {hits} pixels have another surface",
            self.surface
        );
        assert!(
            self.depth <= 1e-5,
            "{what}: a hit moved by {} of its depth",
            self.depth
        );
        assert!(
            self.motion <= 1e-3,
            "{what}: motion is off by {}",
            self.motion
        );
    }
}

#[test]
fn the_far_proxies_draw_what_the_box_draws() {
    let Some(stage) = Stage::new() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let programs =
        [("box", BOX), ("rectangle", RECTANGLE), ("hexagon", HEXAGON)].map(|(name, draw)| {
            (
                name,
                draw,
                stage.pipeline(draw, false),
                stage.pipeline(draw, true),
            )
        });
    for (at, eye) in EYES.into_iter().enumerate() {
        let group = stage.group(eye, 0);
        let [(_, reference, silhouette), rectangle, hexagon] =
            programs.each_ref().map(|(name, draw, surface, cover)| {
                (
                    *name,
                    stage.gbuffer(surface, &group, *draw),
                    stage.covered(cover, &group, *draw),
                )
            });
        let hits = depths(&reference).iter().filter(|&&d| d > 0.0).count();
        assert!(hits > 0, "eye {at}: the box drew nothing");
        for (name, images, covered) in [&rectangle, &hexagon] {
            let found = difference(&reference, images, true);
            eprintln!(
                "eye {at}, {name}: {hits} pixels hit, {} fragments, the box's {}",
                count(covered),
                count(&silhouette),
            );
            assert!(
                found.hit == 0 && found.surface == 0 && found.depth == 0.0 && found.motion == 0.0,
                "eye {at}, {name}: {} pixels hit through one proxy only, {} of another surface, depth {:.1e} apart, motion {:.1e} apart",
                found.hit, found.surface, found.depth, found.motion,
            );
            assert!(
                reference == *images,
                "eye {at}, {name}: the G-buffer is not the box's byte for byte"
            );
        }
        let missed = silhouette
            .iter()
            .zip(&rectangle.2)
            .filter(|(&inside, &covered)| inside && !covered)
            .count();
        assert_eq!(
            missed, 0,
            "eye {at}: the rectangle does not contain the box"
        );
        // Their edges are the same lines, through corners that are the same points up to rounding.
        let other = silhouette
            .iter()
            .zip(&hexagon.2)
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            other <= 1 + count(&silhouette) / 100,
            "eye {at}: the hexagon is not the box's silhouette ({other} pixels)"
        );
    }
}

/// Eyes from the crown's middle: near enough that the finest hulls draw, then ever further (coarser
/// levels, and past them the box), from the side, above and below.
const NEAR: [Vec3; 7] = [
    Vec3::new(34.0, 9.0, 18.0),
    Vec3::new(-55.0, 4.0, -30.0),
    Vec3::new(9.0, 70.0, 12.0),
    Vec3::new(25.0, -20.0, 40.0),
    Vec3::new(-90.0, 45.0, 60.0),
    Vec3::new(180.0, 20.0, -110.0),
    Vec3::new(400.0, 150.0, 260.0),
];

/// The words of the atlas's hulls, read back.
fn hull_words(stage: &Stage) -> Vec<u32> {
    let buffer = stage.atlas.gpu().hull().expect("the hulls were built");
    let back = stage.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = stage.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &back, 0, buffer.size());
    stage.queue.submit([encoder.finish()]);
    back.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    stage
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let words: Vec<u32> = back
        .slice(..)
        .get_mapped_range()
        .expect("mapped")
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    assert_eq!(words[0], 1, "the build did not run");
    words
}

/// Each polytope of the atlas's hulls: how many are built, empty and unusable.
fn polytopes(stage: &Stage) -> (usize, usize, usize) {
    let words = hull_words(stage);
    let counts = words[1..].chunks_exact(145).map(|p| p[0]);
    let built = counts.clone().filter(|&c| c > 0 && c != u32::MAX).count();
    let empty = counts.clone().filter(|&c| c == 0).count();
    (built, empty, counts.filter(|&c| c == u32::MAX).count())
}

#[test]
fn the_near_hull_draws_what_the_box_draws() {
    let atlases = [
        (ViewMapping::Hemisphere, 128),
        (ViewMapping::Hemisphere, 64),
        (ViewMapping::Sphere, 128),
    ];
    for (mapping, resolution) in atlases {
        let Some(stage) = Stage::baked(mapping, resolution) else {
            eprintln!("no GPU: skipped");
            return;
        };
        let (built, _, unusable) = polytopes(&stage);
        assert!(
            built > 0 && unusable == 0,
            "{mapping:?} {resolution}: {built} built, {unusable} unusable"
        );
        let [boxes, hulls] =
            [BOX, HULL].map(|draw| (stage.pipeline(draw, false), stage.pipeline(draw, true)));
        let mut cameras: Vec<(String, GpuCameraUniforms)> = NEAR
            .into_iter()
            .map(|offset| (format!("eye {offset}"), camera(TARGET + offset, TARGET)))
            .chain(
                EYES.into_iter()
                    .map(|eye| (format!("eye {eye}"), camera(eye, TARGET))),
            )
            .collect();
        // Off the crown's middle, so that it is seen at a slant and partly off screen.
        cameras.push((
            "slanted".into(),
            camera(TARGET + NEAR[0], TARGET + Vec3::new(9.0, 3.0, -4.0)),
        ));
        let mut ortho = camera(TARGET + NEAR[0], TARGET);
        let proj =
            glam::camera::rh::proj::directx::orthographic(-14.0, 14.0, -14.0, 14.0, 2000.0, 0.1);
        let view = Mat4::from_cols_array(&ortho.view);
        ortho.proj = proj.to_cols_array();
        ortho.view_proj = (proj * view).to_cols_array();
        ortho.inv_view_proj = (proj * view).inverse().to_cols_array();
        ortho.prev_view_proj = ortho.view_proj;
        cameras.push(("orthographic".into(), ortho));

        let mut fragments = [0usize; 2];
        for (side, instance) in [
            (0.0f32, None),
            (1.0, Some(placed(1.0).1)),
            (-1.0, Some(placed(-1.0).1)),
        ] {
            if let Some(instance) = instance {
                stage
                    .queue
                    .write_buffer(&stage.instances, 0, bytemuck::bytes_of(&instance));
            }
            for (name, camera) in &cameras {
                let what = format!("{mapping:?} {resolution}, instance {side}, {name}");
                let group = stage.group_of(*camera, 0);
                let reference = stage.gbuffer(&boxes.0, &group, BOX);
                let images = stage.gbuffer(&hulls.0, &group, HULL);
                let found = difference(&reference, &images, true);
                assert!(
                    reference == images,
                    "{what}: {} pixels hit through one proxy only, {} of another surface, depth {:.1e} apart",
                    found.hit, found.surface, found.depth,
                );
                let covered = [
                    count(&stage.covered(&boxes.1, &group, BOX)),
                    count(&stage.covered(&hulls.1, &group, HULL)),
                ];
                eprintln!("{what}: {} fragments, the box's {}", covered[1], covered[0]);
                fragments[0] += covered[0];
                fragments[1] += covered[1];
            }
        }
        assert!(
            fragments[1] < fragments[0],
            "{mapping:?} {resolution}: the hull saved nothing ({} of {})",
            fragments[1],
            fragments[0]
        );
    }
}

/// The 26 unit normals of the hulls' facets (`impostor_hull_build.wgsl`).
fn hull_normals() -> Vec<Vec3> {
    let axes = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, 1],
        [-1, 1, 1],
    ];
    axes.iter()
        .flat_map(|a: &[i32; 3]| {
            let n = Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32).normalize();
            [n, -n]
        })
        .collect()
}

/// The hull holds every surface the reference march can return: random rays through the box, at every
/// level that has hulls, against the polytope of a block of views that holds the three the ray's
/// direction picks. A vertex set of these normals is its own polytope's, so its supports are the facets.
///
/// `IMPOSTOR_ATLASES`: baked raw atlases (`.pimp`, a project's `.pulsar/cache/impostor`), a path
/// list in the platform's form, checked beside the synthetic crown.
#[test]
fn the_hull_holds_every_hit_of_the_reference_march() {
    for (mapping, resolution) in [
        (ViewMapping::Hemisphere, 128),
        (ViewMapping::Hemisphere, 64),
        (ViewMapping::Sphere, 128),
    ] {
        let Some(stage) = Stage::baked(mapping, resolution) else {
            eprintln!("no GPU: skipped");
            return;
        };
        hull_holds_hits(&stage, &format!("crown {mapping:?} {resolution}"));
    }
    let Some(list) = std::env::var_os("IMPOSTOR_ATLASES") else {
        eprintln!("IMPOSTOR_ATLASES is not set: only the synthetic crown was checked");
        return;
    };
    for path in std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()) {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (impostor, _) = helio_impostor_format::decode(&bytes)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (device, queue) = device().expect("a GPU for IMPOSTOR_ATLASES");
        hull_holds_hits(
            &Stage::of(device, queue, impostor),
            &path.display().to_string(),
        );
    }
}

/// 10^6 rays against `stage`'s hulls (the issue's figure, per atlas). A ray whose three frames need
/// a block of views wider than the hulls hold is drawn through the box (`impostor_hull_block`
/// returns none), so it has no hull to check: those are counted, not among the 10^6.
fn hull_holds_hits(stage: &Stage, atlas: &str) {
    const RAYS: u32 = 1_000_000;
    let words = hull_words(stage);
    let impostor = &stage.impostor;
    let d = &impostor.desc;
    let grid = d.grid;
    let bounds = frame_bounds(impostor);
    let normals = hull_normals();
    // Per polytope, found when a ray first needs it: the support along each normal, in radii.
    let mut supports: std::collections::HashMap<usize, Vec<f32>> = Default::default();
    let mut rng = Rng(11);
    let (mut tested, mut skipped, mut hits) = (0u32, 0u32, 0u32);
    while tested < RAYS {
        assert!(
            skipped < RAYS,
            "{atlas}: {skipped} rays have no hull and only {tested} have one"
        );
        let level = tested % d.mips.min(3);
        let away = loop {
            let v = Vec3::new(rng.f(), rng.f(), rng.f()) * 2.0 - 1.0;
            if (0.01..=1.0).contains(&v.length_squared()) {
                break v.normalize();
            }
        };
        let origin = d.center + away * d.radius * (1.5 + 30.0 * rng.f());
        let target =
            d.bounds_min + (d.bounds_max - d.bounds_min) * Vec3::new(rng.f(), rng.f(), rng.f());
        let direction = (target - origin).normalize();
        // The block the drawer takes: the cells the direction picks, and at times a larger one.
        let cells = pick_frames(d.mapping, -direction, grid).map(|p| p.0);
        let first = [0, 1].map(|k| cells.iter().map(|c| c[k]).min().unwrap());
        let last = [0, 1].map(|k| cells.iter().map(|c| c[k]).max().unwrap());
        let needed = (last[0] - first[0]).max(last[1] - first[1]) + 1;
        if needed > 4 {
            skipped += 1;
            continue;
        }
        tested += 1;
        let block = needed.max(2);
        let block = block + ((rng.f() * (5 - block) as f32) as u32).min(4 - block);
        let random = [rng.f(), rng.f(), rng.f(), rng.f()];
        let Some(hit) = sample(
            impostor,
            &bounds,
            level,
            Reconstruction::Stochastic,
            origin,
            direction,
            random,
        ) else {
            continue;
        };
        hits += 1;
        let corner = first.map(|c| c.min(grid - block));
        let slot = ((level * 3 + block - 2) * grid * grid + corner[1] * grid + corner[0]) as usize;
        let at = 1 + slot * 145;
        let count = words[at] as usize;
        assert!(
            count > 0 && count <= 48,
            "{atlas}: level {level}, block {block} at {corner:?} holds {count} vertices and was hit"
        );
        let support = supports.entry(slot).or_insert_with(|| {
            let vertices: Vec<Vec3> = words[at + 1..at + 1 + 3 * count]
                .chunks_exact(3)
                .map(|v| {
                    (Vec3::from_array([v[0], v[1], v[2]].map(f32::from_bits)) - d.center) / d.radius
                })
                .collect();
            normals
                .iter()
                .map(|n| vertices.iter().map(|v| n.dot(*v)).fold(f32::MIN, f32::max))
                .collect()
        });
        let point = (origin + direction * hit.t - d.center) / d.radius;
        for (normal, &support) in normals.iter().zip(support.iter()) {
            assert!(
                normal.dot(point) <= support,
                "{atlas}: level {level}, block {block} at {corner:?}: the hit {point} is {} radii outside the \
                 hull along {normal}",
                normal.dot(point) - support,
            );
        }
    }
    eprintln!(
        "{atlas}: {hits} of {tested} rays hit, all inside their hulls; {skipped} skipped (no hull)"
    );
    assert!(
        hits > RAYS / 50,
        "{atlas}: only {hits} of {tested} rays hit"
    );
}

#[test]
fn every_view_the_drawer_paints_draws_the_same_crown() {
    let Some(stage) = Stage::new() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let eye = EYES[4];
    let surface = stage.gbuffer(&stage.pipeline(BOX, false), &stage.group(eye, 0), BOX);
    let hits: Vec<bool> = depths(&surface).iter().map(|&d| d > 0.0).collect();
    let programs = [
        ("box", DEBUG_BOX),
        ("rectangle", DEBUG_RECTANGLE),
        ("hexagon", DEBUG_HEXAGON),
    ]
    .map(|(name, draw)| (name, draw, stage.pipeline(draw, false)));
    for view in [
        views::REPRESENTATION_DEBUG_VIEW,
        views::SWITCH_BAND_DEBUG_VIEW,
    ]
    .into_iter()
    .chain(views::DRAW_ORDER_VIEW..=views::TRANSMISSION_VIEW)
    {
        let group = stage.group(eye, view);
        for (name, draw, pipeline) in &programs {
            let what = format!("view {view}, {name}");
            let images = stage.gbuffer(pipeline, &group, *draw);
            difference(&surface, &images, false).assert_rounding(&what, count(&hits));
            let painted: Vec<&[u8]> = images[0]
                .chunks_exact(4)
                .zip(depths(&images))
                .filter(|(_, d)| *d > 0.0)
                .map(|(colour, _)| colour)
                .collect();
            assert!(
                painted.iter().all(|colour| colour[3] == 255),
                "{what}: a hit pixel is not painted"
            );
            // The albedo view shows the surface's own; every other view replaces it.
            let replaced = surface[0]
                .chunks_exact(4)
                .zip(images[0].chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            let expected = if view == views::ALBEDO_VIEW {
                0
            } else {
                count(&hits) / 2
            };
            eprintln!(
                "{what}: {} pixels painted, {replaced} not the surface's albedo",
                painted.len()
            );
            assert!(
                replaced >= expected,
                "{what}: the surface's albedo shows through"
            );
        }
    }
}

/// Sample pixels a side, and the pixels between two of them.
const SAMPLES: u32 = 64;
const STRIDE: u32 = 8;

const RAYS_ENTRY: &str = "
struct RayOut { origin: vec4<f32>, direction: vec4<f32> }
@group(2) @binding(0) var<storage, read_write> rays_out: array<RayOut>;
@compute @workgroup_size(8, 8)
fn cs_rays(@builtin(global_invocation_id) id: vec3<u32>) {
    let ray = impostor_ray(instances[0], id.xy * 8u + 3u, 0u);
    rays_out[id.y * 64u + id.x] = RayOut(vec4<f32>(ray.origin, 0.0), vec4<f32>(ray.direction, 0.0));
}
";

/// The cameras the ray is checked for: an eye, its projection, and a name.
fn ray_cameras() -> Vec<(&'static str, Vec3, Mat4)> {
    let aspect = W as f32 / H as f32;
    let perspective =
        glam::camera::rh::proj::directx::perspective_infinite_reverse(0.9, aspect, 0.1);
    // Off centre, as an eye of a headset is.
    let mut off_centre = perspective;
    off_centre.z_axis.x = 0.21;
    off_centre.z_axis.y = -0.13;
    let jitter = Mat4::from_translation(Vec3::new(0.7 / W as f32, -0.9 / H as f32, 0.0));
    // Reversed depth: the far plane first.
    let ortho =
        glam::camera::rh::proj::directx::orthographic(-14.0, 14.0, -12.0, 12.0, 2000.0, 0.1);
    let near = Vec3::new(21.0, 19.0, 17.0);
    let far = Vec3::new(-310.0, 140.0, 260.0);
    vec![
        ("perspective", near, perspective),
        ("perspective, far", far, perspective),
        ("jittered", near, jitter * perspective),
        ("off centre", near, off_centre),
        ("off centre and jittered", far, jitter * off_centre),
        ("orthographic", near, ortho),
        ("orthographic and jittered", far, jitter * ortho),
    ]
}

/// A placed instance: turned, unevenly scaled and, with `side` -1, mirrored.
fn placed(side: f32) -> (Mat4, GpuInstanceData) {
    let model = Mat4::from_translation(Vec3::new(3.0, 0.0, -2.0))
        * Mat4::from_rotation_y(0.8)
        * Mat4::from_rotation_x(0.2)
        * Mat4::from_scale(Vec3::new(side * 1.3, 0.7, 1.1));
    let normal = Mat3::from_mat4(model).inverse().transpose();
    let mut normal_mat = [0.0; 12];
    for (column, axis) in [normal.x_axis, normal.y_axis, normal.z_axis]
        .into_iter()
        .enumerate()
    {
        normal_mat[4 * column..4 * column + 3].copy_from_slice(&axis.to_array());
    }
    let instance = GpuInstanceData {
        model: model.to_cols_array(),
        normal_mat,
        bounds: [3.0, 8.0, -2.0, 12.0],
        prev_model: model.to_cols_array(),
        mesh_id: 0,
        material_id: 0,
        flags: 0,
        object_row: 0,
    };
    (model, instance)
}

/// `impostor_ray` as the raster and compute marches both take it, against the same pixel's line worked
/// out from the whole inverse view projection in double precision, in mesh space.
#[test]
fn the_pixel_s_ray_is_the_camera_s_line_through_it() {
    let Some(stage) = Stage::new() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let device = &stage.device;
    let mut source = draw_source();
    source.push_str(RAYS_ENTRY);
    let module = helio_core::shader::module_with(device, "ray test", source.as_str(), snippets());
    let layout_of = |entries: &[(u32, wgpu::BufferBindingType)]| {
        let entries: Vec<_> = entries
            .iter()
            .map(|&(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ray test"),
            entries: &entries,
        })
    };
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    let frame_layout = layout_of(&[
        (0, read_only),
        (1, wgpu::BufferBindingType::Uniform),
        (2, read_only),
        (4, read_only),
    ]);
    let out_layout = layout_of(&[(0, wgpu::BufferBindingType::Storage { read_only: false })]);
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ray test"),
        bind_group_layouts: &[
            Some(&frame_layout),
            Some(&stage.atlas_layout),
            Some(&out_layout),
        ],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ray test"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("cs_rays"),
        compilation_options: Default::default(),
        cache: None,
    });
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ray test"),
            contents,
            usage,
        })
    };
    let size = u64::from(SAMPLES * SAMPLES) * 32;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ray test"),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let back = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let spaces = init(
        bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()),
        wgpu::BufferUsages::STORAGE,
    );
    let out_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ray test out"),
        layout: &out_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });

    for side in [1.0f32, -1.0] {
        let (model, instance) = placed(side);
        let instances = init(bytemuck::bytes_of(&instance), wgpu::BufferUsages::STORAGE);
        let to_mesh = model.as_dmat4().inverse();
        for (name, eye, proj) in ray_cameras() {
            let mut camera = camera(eye, TARGET);
            let view = Mat4::from_cols_array(&camera.view);
            camera.proj = proj.to_cols_array();
            camera.view_proj = (proj * view).to_cols_array();
            camera.inv_view_proj = (proj * view).inverse().to_cols_array();
            let cameras = init(
                bytemuck::cast_slice(&[camera, camera]),
                wgpu::BufferUsages::STORAGE,
            );
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ray test frame"),
                layout: &frame_layout,
                entries: &[
                    (0, &cameras),
                    (1, &stage.globals),
                    (2, &instances),
                    (4, &spaces),
                ]
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }),
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.set_bind_group(1, stage.atlas.bind_group(), &[]);
                pass.set_bind_group(2, &out_group, &[]);
                pass.dispatch_workgroups(SAMPLES / 8, SAMPLES / 8, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &back, 0, size);
            stage.queue.submit([encoder.finish()]);
            back.slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let rays: Vec<[f32; 8]> = back
                .slice(..)
                .get_mapped_range()
                .expect("mapped")
                .chunks_exact(32)
                .map(bytemuck::pod_read_unaligned)
                .collect();
            back.unmap();

            let inverse: DMat4 = (proj.as_dmat4() * view.as_dmat4()).inverse();
            let forward = (TARGET - eye).normalize().as_dvec3();
            let eye_mesh = to_mesh.transform_point3(eye.as_dvec3());
            let orthographic = proj.w_axis.w != 0.0;
            let (mut angle, mut offset) = (0.0f64, 0.0f64);
            for (at, ray) in rays.iter().enumerate() {
                let pixel = [at as u32 % SAMPLES, at as u32 / SAMPLES].map(|p| p * STRIDE + 3);
                let ndc = [
                    (f64::from(pixel[0]) + 0.5) / f64::from(W) * 2.0 - 1.0,
                    1.0 - (f64::from(pixel[1]) + 0.5) / f64::from(H) * 2.0,
                ];
                // Two points of the pixel's line, whichever way the depth runs.
                let [a, b] = [0.75, 0.25].map(|depth| {
                    let h = inverse * DVec4::new(ndc[0], ndc[1], depth, 1.0);
                    h.truncate() / h.w
                });
                let along: DVec3 = if (b - a).dot(forward) > 0.0 {
                    b - a
                } else {
                    a - b
                };
                let expected = to_mesh.transform_vector3(along).normalize();
                let origin = Vec3::from_slice(&ray[0..3]).as_dvec3();
                let direction = Vec3::from_slice(&ray[4..7]).as_dvec3();
                angle = angle.max(direction.normalize().cross(expected).length());
                // The line's distance from the ray's origin, against how far off the origin is.
                let on_line = to_mesh.transform_point3(a);
                let miss = (origin - on_line).cross(expected).length();
                offset = offset.max(miss / eye_mesh.length().max(1.0));
                assert!(
                    direction.dot(expected) > 0.0,
                    "{name}, side {side}: a ray turned back"
                );
                if !orthographic {
                    assert!(
                        origin.distance(eye_mesh) <= 1e-5 * eye_mesh.length().max(1.0),
                        "{name}, side {side}: the ray does not leave the eye"
                    );
                }
            }
            eprintln!(
                "{name}, side {side}: direction within {angle:.1e} rad, line within {offset:.1e}"
            );
            assert!(
                angle <= 3e-6,
                "{name}, side {side}: a ray is {angle:.1e} rad off its pixel"
            );
            assert!(
                offset <= 3e-6,
                "{name}, side {side}: a ray passes {offset:.1e} from its pixel's line"
            );
        }
    }
}
