//! Baked visibility as a feature: while a set is installed
//! ([`BakedVisibility`]), its node publishes it at [`Slot::Prepare`] for the
//! meshes' culling. Without one the node builds nothing.

use std::sync::Arc;

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Value};
use helio_core::{PassContext, PassIo, RenderPass, Result as HelioResult};
use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Slot};
use helio_mesh_api::BakedPvsData;

/// The set a renderer renders with: a feature setting
/// (`Renderer::set_feature`), so installing one rebuilds the graph with the
/// node that publishes it. Default: none.
#[derive(Clone, Default)]
pub struct BakedVisibility(Option<Arc<BakedPvsData>>);

impl BakedVisibility {
    pub fn new(pvs: Arc<BakedPvsData>) -> Self {
        Self(Some(pvs))
    }
}

/// Baked visibility ([`crate`]).
pub struct BakedVisibilityFeature;

impl Feature for BakedVisibilityFeature {
    fn id(&self) -> &'static str {
        "helio.mesh.baked_visibility"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            pass_node(
                "baked_visibility",
                "Bake: Visibility",
                "Passes: Scene Prep",
                "Publishes the installed potentially visible set for the meshes' culling. Builds nothing without one.",
                |build| {
                    let installed = build
                        .env
                        .setting::<BakedVisibility>()
                        .and_then(|visibility| visibility.0.clone());
                    if let Some(pvs) = installed {
                        build
                            .graph
                            .add_pass(Box::new(BakedVisibilityPass::new(pvs)));
                    }
                    Ok(())
                },
            )
            .with_ports::<VisibilityPorts>()
            .once_per_frame()
            .in_slot(Slot::Prepare, -10),
        );
    }
}

/// The pass's ports.
#[derive(Clone, Copy)]
pub struct VisibilityPorts {
    pvs: Port<Value<Arc<BakedPvsData>>>,
}

impl Ports for VisibilityPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            pvs: io.publish("baked_pvs", helio_mesh_api::BAKED_PVS),
        }
    }
}

/// Publishes the set. No GPU work.
pub struct BakedVisibilityPass {
    decls: Vec<PortDecl>,
    io: VisibilityPorts,
    pvs: Arc<BakedPvsData>,
}

impl BakedVisibilityPass {
    pub fn new(pvs: Arc<BakedPvsData>) -> Self {
        let (decls, io) = VisibilityPorts::declared(Vec::new());
        Self { decls, io, pvs }
    }
}

impl RenderPass for BakedVisibilityPass {
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn name(&self) -> &'static str {
        "BakedVisibility"
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(()) // no GPU commands
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.pvs, self.pvs.clone());
    }
}
