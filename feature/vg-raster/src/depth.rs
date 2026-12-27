//! Clusters into a depth map that is not the view's: a face of the lights' shadow atlas.
//!
//! The hardware tier's vertex programs ([`crate::shaders`]) over a cull's bins, drawn into a depth
//! pass the caller opened, with the depth test shadow maps use (nearer is less) and no colour. Both
//! faces of a triangle are drawn: what casts is the surface, not the side of it a light sees.

use crate::abi::{self, VgRasterParams};
use crate::pass::{
    bgl, bind, module, pipeline_layout_with_clip, storage_entry, uniform_entry, BIN_FIRST_LAYOUT,
};
use crate::shaders;
use helio_core::shader::DeferredRender;

/// The depth format of the lights' shadow atlas.
pub const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// What [`VgDepthRaster::draw`] reads: the cull's results and the scene's rows, as
/// [`crate::VgRasterInputs`] has them.
pub struct VgDepthInputs<'a> {
    pub camera: &'a wgpu::Buffer,
    pub pages: &'a wgpu::Buffer,
    pub asset_quant: &'a wgpu::Buffer,
    pub visible: &'a wgpu::Buffer,
    pub vg_instances: &'a wgpu::Buffer,
    pub objects: &'a wgpu::Buffer,
    /// `vg_published_objects` and `vg_composed_parts` of the instances an owner published
    /// (`INST_PUBLISHED`, `INST_COMPOSED`: a plant's parts), as [`crate::VgRasterInputs`] has them.
    pub published: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    pub contexts: &'a wgpu::Buffer,
    pub poses: Option<&'a wgpu::Buffer>,
    pub materials: &'a wgpu::Buffer,
    pub textures: helio_mats::MaterialTextureBindings<'a>,
}

/// The bind groups of a frame's draws ([`VgDepthRaster::groups`]).
pub struct VgDepthGroups {
    scene: wgpu::BindGroup,
    alpha: wgpu::BindGroup,
}

/// The depth-only hardware raster.
pub struct VgDepthRaster {
    solid: DeferredRender,
    masked: DeferredRender,
    scene_layout: wgpu::BindGroupLayout,
    alpha_layout: wgpu::BindGroupLayout,
    binding: helio_mats::MaterialBindingConfig,
    alpha: helio_core::gpu_cache::BindGroupSlot,
    scene: helio_core::gpu_cache::BindGroupSlot,
    params: wgpu::Buffer,
    /// Bound as the composed rows and parts while none are published.
    no_objects: wgpu::Buffer,
    no_parts: wgpu::Buffer,
    no_poses: wgpu::Buffer,
}

impl VgDepthRaster {
    pub fn new(device: &wgpu::Device) -> Self {
        let vertex = wgpu::ShaderStages::VERTEX;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let entries: Vec<_> = (0..11)
            .map(|b| {
                if b == 6 {
                    uniform_entry(b, vertex)
                } else {
                    storage_entry(b, vertex, true)
                }
            })
            .collect();
        let scene_layout = bgl(device, "VG Depth G0", &entries);
        let binding = helio_mats::MaterialBindingConfig::for_device(device);
        let alpha_layout = bgl(
            device,
            "VG Depth G1 (alpha)",
            &helio_mats::vg_alpha::layout_entries(binding, 0, fragment),
        );
        let solid = module(device, "VG Depth", shaders::hw_raster_source(false));
        let masked = module(
            device,
            "VG Depth Masked",
            shaders::depth_masked_source(binding),
        );
        let pipeline = |label,
                        module: &wgpu::ShaderModule,
                        layouts: &[&wgpu::BindGroupLayout],
                        vs,
                        fs: Option<&str>| {
            let layout = pipeline_layout_with_clip(device, label, layouts, None);
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &[Some(BIN_FIRST_LAYOUT)],
                    },
                    fragment: fs.map(|entry| wgpu::FragmentState {
                        module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: SHADOW_DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            solid: pipeline("VG Depth", &solid, &[&scene_layout], "vs_main", None),
            masked: pipeline(
                "VG Depth Masked",
                &masked,
                &[&scene_layout, &alpha_layout],
                "vs_masked",
                Some("fs_depth_masked"),
            ),
            scene_layout,
            alpha_layout,
            binding,
            alpha: Default::default(),
            scene: Default::default(),
            // Zero: view 0, no switch, nothing dissolved. The vertex programs read no more of it.
            params: buffer(
                "VG Depth Params",
                std::mem::size_of::<VgRasterParams>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            no_objects: buffer("VG Depth No Objects", abi::OBJECT_STRIDE, storage),
            no_parts: buffer(
                "VG Depth No Parts",
                helio_vg_format::composed::stand_in().len() as u64,
                storage,
            ),
            no_poses: buffer(
                "VG Depth No Poses",
                helio_vg_format::instance_context_stand_in().len() as u64,
                storage,
            ),
        }
    }

    /// Whether a draw would not wait for a compile.
    pub fn is_ready(&self) -> bool {
        self.solid.is_ready() && self.masked.is_ready()
    }

    /// The bind groups of `i`, kept while its buffers and textures stay the same.
    pub fn groups(&self, device: &wgpu::Device, i: &VgDepthInputs<'_>) -> VgDepthGroups {
        let (published_objects, parts) = i.published.unwrap_or((&self.no_objects, &self.no_parts));
        let scene = self.scene.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("VG Depth G0"),
                layout: &self.scene_layout,
                entries: &[
                    bind(0, i.camera),
                    bind(1, i.pages),
                    bind(2, i.asset_quant),
                    bind(3, i.visible),
                    bind(4, i.vg_instances),
                    bind(5, i.objects),
                    bind(6, &self.params),
                    bind(7, published_objects),
                    bind(8, parts),
                    bind(9, i.contexts),
                    bind(10, i.poses.unwrap_or(&self.no_poses)),
                ],
            },
        );
        let alpha = self.alpha.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("VG Depth G1 (alpha)"),
                layout: &self.alpha_layout,
                entries: &helio_mats::vg_alpha::bind_entries(
                    self.binding,
                    0,
                    i.materials,
                    i.textures,
                ),
            },
        );
        VgDepthGroups { scene, alpha }
    }

    /// Draws the hardware bins of phase 0 of `state` (the cull's) into the open depth pass, in the
    /// viewport the caller set.
    pub fn draw(
        &self,
        pass: &mut helio_core::RenderCmds<'_>,
        groups: &VgDepthGroups,
        state: &wgpu::Buffer,
    ) {
        let classes = abi::HW_BIN_CAPS.len() as u32;
        // One-sided, two-sided, cut-out: only the last reads its material.
        for (family, pipeline) in [&self.solid, &self.solid, &self.masked]
            .into_iter()
            .enumerate()
        {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &groups.scene, &[]);
            if family == 2 {
                pass.set_bind_group(1, &groups.alpha, &[]);
            }
            for bin in family as u32 * classes..(family as u32 + 1) * classes {
                pass.set_vertex_buffer(0, state.slice(helio_pass_vg_cull::range_offset(0, bin)..));
                pass.draw_indirect(state, helio_pass_vg_cull::hw_draw_args_offset(0, bin));
            }
        }
    }
}
