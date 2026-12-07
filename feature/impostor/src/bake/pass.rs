//! The graph node that traces a renderer's bake batches ([`Baker`]).

use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_mats::{MaterialTextureBindings, SharedTemplateRegistry};

use super::Baker;
use crate::ImpostorRuntime;

/// Traces and evaluates the batches of its renderer's [`ImpostorRuntime`].
/// Nothing while no bake is in progress.
pub struct ImpostorBakePass {
    runtime: ImpostorRuntime,
    baker: Baker,
}

impl ImpostorBakePass {
    pub fn new(runtime: ImpostorRuntime, templates: Option<SharedTemplateRegistry>) -> Self {
        Self {
            runtime,
            baker: Baker::new(templates),
        }
    }
}

impl RenderPass for ImpostorBakePass {
    fn name(&self) -> &'static str {
        "ImpostorBake"
    }

    fn reads(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[helio_mats::MATERIAL_TEXTURES];
        LIST
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[helio_mats::MATERIALS.name()];
        LIST
    }

    fn needs_frame(&self) -> bool {
        self.runtime.baking()
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.baker.prepare(
            ctx.device,
            ctx.queue,
            |buffer, offset, bytes| ctx.write_buffer(buffer, offset, bytes),
            &self.runtime,
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.baker.staged() {
            return Ok(());
        }
        let materials = ctx
            .scene_buffers
            .get(helio_mats::MATERIALS.key())
            .map(|held| &held.buffer)
            .zip(
                ctx.registry
                    .get::<MaterialTextureBindings<'_>>(helio_mats::material_textures()),
            );
        match materials {
            Some(materials) => {
                let mut cmds = ctx.graphics_cmds();
                self.baker.record(ctx.device, &mut cmds, materials);
            }
            // No material table yet: staged again next frame.
            None => self.baker.unstage(&self.runtime),
        }
        Ok(())
    }
}
