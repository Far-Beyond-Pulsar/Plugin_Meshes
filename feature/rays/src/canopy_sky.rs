//! The canopy's sky occlusion: what a forest's crowns hide of the sky from what lies under them (the
//! ground, trunks, low plants), and the light those crowns send down instead, from the canopy cover
//! grid (`helio_mesh_api::RAY_CANOPY_COVER`, the coarse volumes' crowns splatted top-down), into the
//! frame's far occlusion (`helio_frame_api::lighting::indirect_occlusion::FAR`): the lighting multiplies
//! the sky's light by its visibility and adds its returned light times the surface's diffuse reflectance.
//!
//! **Why.** The screen-space term reaches half a metre; the canopy is 5 to 30 m overhead. Without an
//! indirect diffuse that traces the forest (GI), nothing else darkens the floor under the crowns, which
//! then takes the open sky's light. The ray-traced reference shoots 30 m occlusion rays from each ground
//! pixel; the web reference evaluates a gap-fraction model over a stand map. This pass is the latter
//! on the cover grid the far sun already reads (`shaders/canopy_sky.wgsl`).
//!
//! **What the crowns return.** Treating the hidden part of the sky as black left deep shade near black.
//! What a point under a forest sees there is the crowns' undersides, which glow with the sunlight and
//! skylight their leaves scatter. The project's `ray_tracing.canopy_return_model` picks how:
//!
//! - **Canopy two-stream** (the default). Crowns are porous: crossing one, a ray is intercepted with
//!   probability `1 - exp(-L)` ([`RayTracingSettings::canopy_intercept`]; L is
//!   `canopy_crown_leaf_area`, default 4), so leaves of no area hide nothing and the floor takes the open
//!   sky. The light sent down is what the whole canopy over the point (leaf area index crowns times L)
//!   scatters out of its bottom, for the sky's diffuse light and each sun's beam on its top: the canopy
//!   two-stream's closed form (Goudriaan 1977; Spitters 1986; de Pury and Farquhar 1997: extinction
//!   `k sqrt(1 - sigma)`, k 0.5 / cos sun for spherically spread leaves and 0.78 for diffuse light, less
//!   the canopy's reflectance and the uncollided share), with sigma the leaves' scattering coefficient
//!   (`canopy_leaf_reflectance` plus `canopy_leaf_transmittance`, linear RGB, defaults a green broadleaf's
//!   measured spectrum). The point sees it where it sees crowns, `1 - V`.
//! - **Per crown** (the first model). Crowns hide the sky whole; each passes on
//!   [`RayTracingSettings::crown_transmittance`] of the light on its top (the two-stream transmittance of
//!   one crown's leaves), lit by the sun and sky through the gaps above its depth (`canopy_light`).
//!
//! The two-stream model takes the crowns along the directions a point sees, not its column (`canopy_view`):
//! twelve paths (four cosine-weighted bands, three azimuths each) marched over the cover grid through the
//! crown layer, at most three cells each, so open ground beside a forest is shaded only toward it and a
//! clearing only by the trees low around it; under an even canopy it equals the column.
//!
//! Either way the sun and the sky at the canopy's top are the frame's sky
//! (`helio_frame_api::lighting::sky`: the sky table and the suns through the air), without a sky the
//! crowns return nothing, and the returned light comes from above: a surface takes `(1 + n.y) / 2` of it
//! by its shading normal. Not modelled: light the ground reflects back up to the crowns' undersides, a
//! crown's sides lit through the gaps, more than four suns, and an environment ambient without an
//! atmosphere.
//!
//! With the defaults (sun 50 degrees up, its horizontal irradiance five times the sky's on the canopy's
//! top), against the sky's light on the floor: under 1 crown (leaf area index 4) 0.226 of the sky through
//! the gaps and 0.035, 0.090, 0.023 returned; under 1.2, 0.173 and 0.027, 0.072, 0.018; under 2, 0.063 and
//! 0.007, 0.020, 0.004. The defaults' leaves pass 3.4 to 4.2% of diffuse light through leaf area index
//! 4.5, inside the published range for a closed canopy (`tests/canopy_sky_gpu.rs` checks the shader
//! against the closed form and de Pury and Farquhar's constants, and prints these).
//!
//! **When.** Built for the primary view of a deferred graph when nothing in the graph publishes an
//! indirect diffuse (`indirect_occlusion::distance` is `None`): GI's rays meet the canopy volumes
//! themselves, and counting both would darken the floor twice. It runs at [`Slot::LightingInputs`] and
//! writes whole texels: the screen-space term (`indirect_occlusion::TEXTURE`) is its own texture, so the
//! near occlusion darkens the crowns' returned light too. The project's
//! `ray_tracing.canopy_sky_occlusion` scales the crowns (0: the grid holds none); a frame without a grid
//! (no ray-traced scene, no forest) clears the texture to unoccluded.
//!
//! **Cost.** One full-screen draw at the internal resolution: two texture loads and the depth a pixel;
//! under a canopy four cell reads, five `exp`, the sky table and the air along each sun. Nothing scales
//! with the scene.
//!
//! [`Slot::LightingInputs`]: helio_frame_api::Slot::LightingInputs

use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_feature_api::{BuildEnv, NodeBuild};
use helio_frame_api::lighting::sky::{
    SKY_FRAME, SKY_FRAME_BYTES, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_BYTES, SKY_TABLE_SNIPPET,
};
use helio_frame_api::lighting::{indirect_occlusion, lighting_model, model};

use crate::RayTracingSettings;

/// `CanopySkyParams` (canopy_sky.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [u32; 2],
    /// x: the return model (`CANOPY_RETURN_*`).
    model: [u32; 2],
    /// What one crown passes on (rgb); the share of a ray one crown intercepts (w).
    crown_transmittance: [f32; 4],
    /// The leaves' scattering coefficient (rgb); a crown's leaf area (w).
    leaf_scattering: [f32; 4],
}

/// The crowns' optics the pass draws with, from [`RayTracingSettings`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyOptics {
    pub model: crate::CanopyReturn,
    /// What one crown passes on of the light on its top (the per-crown model).
    pub crown_transmittance: [f32; 3],
    /// The share of a ray one crown intercepts (the two-stream model).
    pub intercept: f32,
    /// The leaves' scattering coefficient r + t.
    pub leaf_scattering: [f32; 3],
    /// A crown's leaf area.
    pub leaf_area: f32,
}

impl CanopyOptics {
    pub fn of(settings: &RayTracingSettings) -> Self {
        Self {
            model: settings.canopy_return,
            crown_transmittance: settings.crown_transmittance(),
            intercept: settings.canopy_intercept(),
            leaf_scattering: settings.canopy_leaf_scattering(),
            leaf_area: settings.canopy_crown_leaf_area,
        }
    }

    fn params(&self, size: [u32; 2]) -> Params {
        let [r, g, b] = self.crown_transmittance;
        let [sr, sg, sb] = self.leaf_scattering;
        Params {
            size,
            model: [
                match self.model {
                    crate::CanopyReturn::Crown => 0,
                    crate::CanopyReturn::Canopy => 1,
                },
                0,
            ],
            crown_transmittance: [r, g, b, self.intercept],
            leaf_scattering: [sr, sg, sb, self.leaf_area],
        }
    }
}

/// The snippets `canopy_sky.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    SKY_SNIPPET,
    SKY_TABLE_SNIPPET,
    indirect_occlusion::SNIPPET,
];

/// The shader's source, before its snippets.
pub const SOURCE: &str = include_str!("../shaders/canopy_sky.wgsl");

/// The canopy's sky occlusion ([`crate::canopy_sky`]).
pub struct CanopySkyPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    /// The crowns' optics.
    optics: CanopyOptics,
    /// Zeros: no atmosphere, no suns.
    no_sky_frame: wgpu::Buffer,
    no_sky_table: wgpu::Buffer,
    /// 1x1 zeros where the G-buffer has no surface or extra channel.
    no_surface: wgpu::TextureView,
    cache: helio_core::gpu_cache::GpuCache,
}

fn texture_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: false }
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn buffer_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    size: Option<u64>,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: size.and_then(wgpu::BufferSize::new),
        },
        count: None,
    }
}

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

impl CanopySkyPass {
    /// The pass, drawing with the crowns' `optics`.
    pub fn new(device: &wgpu::Device, optics: CanopyOptics) -> Self {
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let uniform = wgpu::BufferBindingType::Uniform;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Canopy sky occlusion"),
            entries: &[
                buffer_entry(0, uniform, None),
                buffer_entry(1, storage, None),
                texture_entry(2, true),
                texture_entry(3, false),
                texture_entry(4, false),
                texture_entry(5, false),
                buffer_entry(6, storage, None),
                buffer_entry(7, uniform, Some(SKY_FRAME_BYTES)),
                buffer_entry(8, uniform, Some(SKY_TABLE_BYTES)),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Canopy sky occlusion",
            helio_core::include_wgsl!("../shaders/canopy_sky.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Canopy sky occlusion"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Canopy sky occlusion"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: indirect_occlusion::FAR_FORMAT.to_wgpu(),
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let no_surface = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Canopy sky: no surface channel"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        Self {
            pipeline,
            layout,
            params: buffer(
                "Canopy sky params",
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            optics,
            no_sky_frame: buffer(
                "Canopy sky: no sky frame",
                SKY_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM,
            ),
            no_sky_table: buffer(
                "Canopy sky: no sky table",
                SKY_TABLE_BYTES,
                wgpu::BufferUsages::UNIFORM,
            ),
            no_surface,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for CanopySkyPass {
    fn name(&self) -> &'static str {
        "CanopySkyPass"
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
        ]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read_optional(helio_frame_api::gbuffer::SURFACE);
        builder.read_optional(helio_frame_api::gbuffer::EXTRA);
        builder.read_optional(helio_mesh_api::RAY_CANOPY_COVER);
        builder.read_optional(SKY_FRAME);
        builder.read_optional(SKY_TABLE);
        builder.write_color_raw(
            indirect_occlusion::FAR,
            indirect_occlusion::FAR_FORMAT.to_wgpu(),
            ResourceSize::ScaledInternal { divisor: 1 },
        );
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let params = self.optics.params([ctx.width.max(1), ctx.height.max(1)]);
        ctx.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(output) = ctx.resource_pool.get_view(indirect_occlusion::FAR) else {
            return Ok(());
        };
        let gbuffer = ctx.registry.read::<helio_core::ViewGroup<'_, 4>>(
            ResourceKey::new(helio_frame_api::gbuffer::GROUP),
            self.name(),
        );
        let cover = ctx
            .registry
            .get::<&wgpu::Buffer>(ResourceKey::new(helio_mesh_api::RAY_CANOPY_COVER))
            .map(|buffer| (*buffer).clone());
        // Without a grid (or a G-buffer) the texture is cleared to unoccluded and nothing is drawn.
        let group = match (&gbuffer, cover) {
            (Some(gbuffer), Some(cover)) => {
                let surface = ctx
                    .registry
                    .get(ResourceKey::new(helio_frame_api::gbuffer::SURFACE))
                    .unwrap_or(&self.no_surface);
                let extra = ctx
                    .registry
                    .get(ResourceKey::new(helio_frame_api::gbuffer::EXTRA))
                    .unwrap_or(&self.no_surface);
                let sky_frame = ctx
                    .registry
                    .get::<&wgpu::Buffer>(ResourceKey::new(SKY_FRAME))
                    .unwrap_or(&self.no_sky_frame);
                let sky_table = ctx
                    .registry
                    .get::<&wgpu::Buffer>(ResourceKey::new(SKY_TABLE))
                    .unwrap_or(&self.no_sky_table);
                self.cache.end_frame();
                Some(self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("Canopy sky occlusion"),
                        layout: &self.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.params.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ctx.camera.as_entire_binding(),
                            },
                            view_entry(2, ctx.depth),
                            view_entry(3, gbuffer.views[1]),
                            view_entry(4, extra),
                            view_entry(5, surface),
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: cover.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: sky_frame.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: sky_table.as_entire_binding(),
                            },
                        ],
                    },
                ))
            }
            _ => None,
        };
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Canopy sky occlusion"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // Unoccluded, nothing returned (`indirect_occlusion_far_none`).
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(group) = group {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }

    fn publish<'a>(&self, _frame: &mut helio_core::ResourceRegistry<'a>) {}
}

/// Whether the graph being built gets the pass: the primary view of a deferred graph with no indirect
/// diffuse (which, tracing the canopy volumes, holds this occlusion already).
pub fn wanted(env: &mut BuildEnv<'_>) -> bool {
    lighting_model(env) == Some(model::DEFERRED)
        && helio_frame_api::view::view_of(env).is_primary()
        && indirect_occlusion::distance(env).is_none()
}

/// The node's build: the crowns' optics from the project's `ray_tracing` settings (the host supplies
/// [`RayTracingSettings`]; the defaults otherwise).
pub fn build(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    if !wanted(build.env) {
        return Ok(());
    }
    let settings = build
        .env
        .setting::<RayTracingSettings>()
        .copied()
        .unwrap_or_default();
    build.graph.add_pass(Box::new(CanopySkyPass::new(
        build.env.device,
        CanopyOptics::of(&settings),
    )));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_params_are_the_shaders_size() {
        assert_eq!(std::mem::size_of::<Params>(), 48);
    }

    /// The shader and its snippets validate, and read no table through a value.
    #[test]
    fn the_shader_validates() {
        let text = helio_core::shader::resolve_with(SOURCE, &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let copies = helio_core::shader::value_array_copies(&text).unwrap();
        assert!(copies.is_empty(), "{copies:#?}");
    }
}
