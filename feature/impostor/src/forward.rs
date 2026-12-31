//! Mesh impostors lit as they are drawn ([`ImpostorForwardPass`]): the G-buffer
//! drawer's lists, proxies, march and surfaces, in a forward frame.
//!
//! It draws by the raster path through the proxy box: the compute march
//! (`impostors.march_path`) and the near hulls (`impostors.near_hull`) are the
//! G-buffer drawer's, and change what a frame costs, not what it shows.

use helio_core::graph::ports::{Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::shader::ShaderSnippet;
use helio_core::{
    Demands, DescriptorContext, PassContext, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::forward::{color_targets, ForwardTargets, OUTPUT_SNIPPET};
use helio_frame_api::gbuffer;
use helio_light_api::{ForwardLightPorts, ForwardLighting, FragmentRoom};
use helio_mats::{MaterialBindingConfig, MaterialTable, SceneTextureGroup};

use crate::draw::{ImpostorDraw, InstancePorts, Program};
use crate::pass::{drawer_source, snippets};
use crate::ImpostorRuntime;

/// The group of the scene's textures, which what other kinds paint on the
/// impostors reads; the light's is the next.
const TEXTURE_GROUP: u32 = 2;
const _: () = assert!(helio_light_api::FORWARD_LIGHT_GROUP == TEXTURE_GROUP + 1);

/// The ports of [`ImpostorForwardPass`].
#[derive(Clone, Copy)]
pub struct ImpostorForwardPorts {
    instances: InstancePorts,
    targets: ForwardTargets,
    depth: Port<Texture>,
    light: ForwardLightPorts,
    textures: Opt<Value<MaterialTable>>,
}

impl Ports for ImpostorForwardPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            instances: InstancePorts::declare(io),
            targets: ForwardTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
            light: ForwardLighting::declare(io),
            textures: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
        }
    }
}

/// The forward drawer's program before its snippets ([`forward_snippets`]):
/// with the scene's texture table as `textures` describes it, for the surfaces
/// that other kinds change.
pub fn forward_source(textures: Option<MaterialBindingConfig>) -> String {
    let source = drawer_source(include_str!("../shaders/impostor_forward.wgsl"));
    let source = [ForwardLighting::MARKERS, &source].concat();
    match textures {
        Some(binding) => SceneTextureGroup::program_with(binding, &source, TEXTURE_GROUP),
        None => source,
    }
}

/// The snippets of [`forward_source`], lit by `light`
/// ([`ForwardLighting::program_snippets`]).
pub fn forward_snippets(light: Vec<ShaderSnippet>) -> Vec<ShaderSnippet> {
    let mut all = snippets().to_vec();
    all.push(OUTPUT_SNIPPET);
    all.extend(light);
    all
}

/// Draws the frame's impostors lit, into the scene colour, the motion and the
/// depth.
///
/// A pixel's march is its cost: where the device runs the depth test before it
/// (`SHADER_EARLY_DEPTH_TEST`), an impostor behind what is drawn already is
/// neither marched nor lit.
pub struct ImpostorForwardPass {
    runtime: ImpostorRuntime,
    draw: ImpostorDraw,
    light: ForwardLighting,
    /// Without a change of surfaces the program reads no scene texture.
    textures: Option<SceneTextureGroup>,
    /// Bound in the textures' place without them.
    no_textures: wgpu::BindGroup,
    decls: Vec<PortDecl>,
    ports: ImpostorForwardPorts,
}

impl ImpostorForwardPass {
    /// What the fragment stage binds beside its light: the instances', the
    /// atlas's and, where the surfaces are `changed` by other kinds, the
    /// scene's textures.
    pub fn fragment_room(device: &wgpu::Device, changed: bool) -> FragmentRoom {
        let mut room = FragmentRoom {
            storage_buffers: ImpostorDraw::FRAGMENT_STORAGE_BUFFERS,
            sampled_textures: ImpostorDraw::FRAGMENT_TEXTURES,
        };
        if changed {
            room.storage_buffers += SceneTextureGroup::STORAGE_BUFFERS;
            room.sampled_textures +=
                SceneTextureGroup::sampled_textures(MaterialBindingConfig::for_device(device));
        }
        room
    }

    /// Lit by `light` (made for [`Self::fragment_room`] with the same `changed`),
    /// in a graph whose scene colour is `scene_color`.
    // What a graph sets this drawer up with, each from its own setting.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        runtime: ImpostorRuntime,
        view: helio_core::view::ViewDescription,
        switch: helio_mesh_api::ImpostorSwitch,
        march: crate::ImpostorMarch,
        light: ForwardLighting,
        changed: bool,
        scene_color: wgpu::TextureFormat,
    ) -> Self {
        let textures =
            changed.then(|| SceneTextureGroup::new(device, wgpu::ShaderStages::FRAGMENT));
        let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Forward No Textures"),
            entries: &[],
        });
        let binding = changed.then(|| MaterialBindingConfig::for_device(device));
        let program = Program {
            label: "Impostor Forward",
            source: &forward_source(binding),
            snippets: &forward_snippets(light.program_snippets()),
            targets: &color_targets(scene_color),
            groups: &[
                textures.as_ref().map_or(&empty, SceneTextureGroup::layout),
                light.layout(),
            ],
            near_hull: false,
        };
        let draw = ImpostorDraw::new(device, program, view, switch, march);
        let (decls, ports) = ImpostorForwardPorts::declared(Vec::new());
        Self {
            runtime,
            draw,
            light,
            textures,
            no_textures: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Impostor Forward No Textures"),
                layout: &empty,
                entries: &[],
            }),
            decls,
            ports,
        }
    }

    /// Draws the instances offered through `sources` after the object batch's.
    pub fn with_sources(mut self, sources: helio_mesh_api::ImpostorSources) -> Self {
        self.draw.sources = sources;
        self
    }
}

impl RenderPass for ImpostorForwardPass {
    fn name(&self) -> &'static str {
        "ImpostorForward"
    }

    /// Without an impostor there is no pass for them.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        !self.draw.draws_nothing(&self.runtime)
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new(self.ports.targets.ports().map(|target| {
                Some(wgpu::RenderPassColorAttachment {
                    view: ctx.ports.view(target),
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: ctx.load_op(target, wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })));
        Some(wgpu::RenderPassDescriptor {
            label: Some("ImpostorForward"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.ports.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.ports.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        self.light.demand(&self.ports.light, demands);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.light.prepare(ctx, &self.ports.light);
        self.draw.prepare(ctx, &self.runtime);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(instances) = self.ports.instances.read(ctx) else {
            return Ok(());
        };
        let table = ctx.try_value(self.ports.textures);
        let textures = match &mut self.textures {
            Some(group) => group.bind(ctx.device, ctx.queue, table.as_deref()).clone(),
            None => self.no_textures.clone(),
        };
        let light = self.light.bind_group(ctx, &self.ports.light).clone();
        let offered = self.draw.offered();
        self.draw
            .record(ctx, &instances, &offered, &[textures, light], None);
        Ok(())
    }
}
