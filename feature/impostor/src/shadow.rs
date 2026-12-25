//! The impostors as shadow casters (`helio_mesh_api::ShadowProxyDrawer`):
//! the mesh shadow drawer lists, per face, the instances that cast through
//! their atlas, and this marches them into the open depth pass.

use std::sync::{Arc, Mutex};

use helio_core::shader::deferred::DeferredRender;
use helio_mesh_api::{
    ImpostorSwitch, ShadowProxyBuffers, ShadowProxyDrawer, ShadowProxyFace, ShadowProxyState,
};

use crate::pass::{atlas_layout, buffer_entry, lock, SharedDraws, ARGS_BYTES, PROXY_VERTICES};
use crate::traced::SharedTraced;
use crate::{ImpostorRuntime, MARCH_WGSL, PROXY_WGSL};

const SNIPPETS: [helio_core::shader::ShaderSnippet; 2] = [
    helio_light_api::SHADOW_ATLAS_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
];

/// The caster's shader as given to the shader loader.
pub fn shadow_source() -> String {
    format!(
        "{}\n{MARCH_WGSL}\n{PROXY_WGSL}",
        include_str!("../shaders/impostor_shadow.wgsl")
    )
}

/// The snippets the caster's shader opts into.
pub fn shadow_snippets() -> &'static [helio_core::shader::ShaderSnippet] {
    &SNIPPETS
}

/// Sets of buffers the faces are drawn over: the shadow pass's faces in place,
/// and a redraw it spreads over frames (its own matrices and lists).
const BOUND_SETS: usize = 2;

#[derive(Default)]
struct Held {
    /// The groups of the buffer sets last drawn over, the latest first.
    groups: Vec<(wgpu::BindGroup, [wgpu::Buffer; 5])>,
    draw_slots: helio_mesh_api::DrawSlots,
}

pub struct ImpostorShadowCaster {
    runtime: ImpostorRuntime,
    shared: SharedDraws,
    switch: ImpostorSwitch,
    traced: SharedTraced,
    layout: wgpu::BindGroupLayout,
    pipeline: DeferredRender,
    held: Mutex<Held>,
}

impl ImpostorShadowCaster {
    pub(crate) fn new(
        device: &wgpu::Device,
        runtime: ImpostorRuntime,
        shared: SharedDraws,
        switch: ImpostorSwitch,
        march: crate::ImpostorMarch,
        traced: SharedTraced,
        early_depth: bool,
    ) -> Arc<Self> {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let mut face = buffer_entry(3, vf, wgpu::BufferBindingType::Uniform);
        if let wgpu::BindingType::Buffer {
            has_dynamic_offset, ..
        } = &mut face.ty
        {
            *has_dynamic_offset = true;
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Shadow"),
            entries: &[
                buffer_entry(0, vf, read),
                buffer_entry(1, vf, read),
                buffer_entry(2, vf, read),
                face,
                buffer_entry(4, wgpu::ShaderStages::VERTEX, read),
            ],
        });
        let atlas = atlas_layout(device);
        // Front faces with a conservative depth reject before the march; the
        // back faces cannot.
        let early_depth = early_depth
            && device
                .features()
                .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
        let mut source = shadow_source();
        let mut constants = march.constants().to_vec();
        if early_depth {
            // A checkout may have CRLF line endings, which the pattern would miss.
            source = source.replace("\r\n", "\n").replacen(
                "@fragment\nfn fs_main(",
                "@fragment @early_depth_test(greater_equal)\nfn fs_main(",
                1,
            );
        }
        constants.push((
            "IMPOSTOR_SHADOW_CONSERVATIVE",
            f64::from(u8::from(early_depth)),
        ));
        let module = helio_core::shader::module_with(
            device,
            "Impostor Shadow",
            source.as_str(),
            shadow_snippets(),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Shadow"),
            bind_group_layouts: &[Some(&layout), Some(&atlas)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Impostor Shadow"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(helio_mesh_api::DRAW_SLOT_LAYOUT)],
                },
                // One face of the box a ray: the march starts behind either.
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(if early_depth {
                        wgpu::Face::Back
                    } else {
                        wgpu::Face::Front
                    }),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            },
        );
        Arc::new(Self {
            runtime,
            shared,
            switch,
            traced,
            layout,
            pipeline,
            held: Mutex::new(Held::default()),
        })
    }
}

impl ShadowProxyDrawer for ImpostorShadowCaster {
    fn slots(&self, texels: &mut Vec<u32>) -> ShadowProxyState {
        let draws = lock(&self.shared);
        texels.extend(draws.atlas_texels());
        ShadowProxyState {
            switch_size: if self.runtime.cast_shadows() {
                self.switch.size
            } else {
                Default::default()
            },
            revision: draws.revision().unwrap_or(0),
            vertices: PROXY_VERTICES,
            traced: self.traced.casters_traced(&self.runtime),
        }
    }

    fn traced_sun(&self) -> Option<wgpu::Buffer> {
        self.traced.sun()
    }

    fn draw(
        &self,
        device: &wgpu::Device,
        pass: &mut helio_core::RenderCmds<'_>,
        buffers: &ShadowProxyBuffers<'_>,
        faces: &[(ShadowProxyFace, [u32; 3])],
        slots: u32,
    ) {
        let draws = lock(&self.shared);
        let mut held = self
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = [
            buffers.shadow_matrices,
            buffers.instances,
            buffers.coordinate_spaces,
            buffers.face,
            buffers.visible,
        ]
        .map(wgpu::Buffer::clone);
        if let Some(at) = held.groups.iter().position(|(_, held)| *held == key) {
            held.groups[..=at].rotate_right(1);
        } else {
            let entries: Vec<_> = key
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        // The face's uniform is one dynamic 16-byte slot.
                        size: std::num::NonZeroU64::new(16).filter(|_| binding == 3),
                    }),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Impostor Shadow"),
                layout: &self.layout,
                entries: &entries,
            });
            held.groups.insert(0, (group, key.clone()));
            held.groups.truncate(BOUND_SETS);
        }
        let Held { groups, draw_slots } = &mut *held;
        let Some((group, _)) = groups.first() else {
            return;
        };
        let listed = draw_slots.buffer(device, (buffers.visible.size() / 4) as u32);
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, listed.slice(..));
        for &(face, [x, y, size]) in faces {
            pass.set_viewport(x as f32, y as f32, size as f32, size as f32, 0.0, 1.0);
            pass.set_bind_group(0, group, &[face.face_offset]);
            for slot in 0..slots {
                if let Some(atlas) = draws.atlas(slot) {
                    pass.set_bind_group(1, atlas.bind_group(), &[]);
                    pass.draw_indirect(
                        buffers.args,
                        face.args_offset + u64::from(slot) * ARGS_BYTES,
                    );
                }
            }
        }
    }
}
