//! Graph glue for virtual geometry (plan `.agents/plans/virtual-geometry.md`
//! section 9, T10): the pass set, its order, and the two small passes that tie
//! the streaming store to the graph.
//!
//! The chain is added by [`add_virtual_geometry_passes`] (the
//! `virtual_geometry` node, [`VgFeature`]) at the end of the geometry stage
//! (after the classic G-buffer, portals and foliage), only when the
//! [`helio_vg_stream::VgSettings`] setting names a live [`VgRuntime`] and the
//! device supports it ([`virtual_geometry_supported`]); otherwise the graph is
//! exactly the classic one.
//!
//! ```text
//! GBuffer (classic; VG-active rows are skipped by the main-view cull)
//!  VgStream        service the store, start last frame's readback, stream pages
//!  VgBvh           instance BVH over `vg_instances`
//!  VgInputs        publishes `VgCullInputs` as `vg_cull_inputs`
//!  VgCullEarly     phase 0 against last frame's Hi-Z; each instance tested whole, its context written
//!  VgRasterEarly   hardware and software raster of phase 0
//!  VgHizLate       Hi-Z of the frame's depth with phase 0 over it -> `vg_hiz_late`
//!  VgCullLate      phase 1 against that Hi-Z
//!  VgRasterLate    delta of phase 1
//!  VgStreamEnd     records the page-request readback
//!  VgShade         vis resolve, material bin, shade -> G-buffer, final depth
//! portal mask, classic occurrences (`helio_portal_api`)
//!  VgPortalInstances  per live chain, the instances it may show, placed
//!  VgInputsSecondary ... VgShadeSecondary  the second run over them (no tree:
//!                  its cull seeds each instance)
//! foliage / decals / deferred light: unchanged
//! ```
//!
//! The second run ([`VgRun::SECONDARY`], [`add_portal_virtual_geometry_passes`])
//! draws virtual geometry through portal chains: its instances are the ones
//! [`VgPortalInstancesPass`] places per chain, its early cull tests one exact
//! phase against a Hi-Z of the frame's depth after the mask and the classic
//! occurrences (its own, never the direct run's), every pixel is clipped to
//! its chain, and its surfaces carry the chain's remap. It shares the one
//! cluster store: its page requests join the frame's feedback, read back with
//! the next frame's. Its passes are members only while the frame has live
//! chains and the scene VG instances.
//!
//! The third run ([`VgRun::FOLIAGE`], [`add_foliage_virtual_geometry_passes`])
//! draws instances an owner without a level object per instance publishes
//! (stored foliage: `helio_mesh_api::owned_geometry`), where they stand, over
//! the depth the direct run, the portals and the classic foliage left. It has
//! no chain clip and no remaps ([`VgRun::chained`] is what the second run adds
//! to a published run), and it is added only for a gate an owner offered
//! (`helio_mesh_api::VgRunOffers`) and open only while the owner publishes
//! instances, so a frame without them schedules none of its passes. Its cull is
//! two-pass (`VgCullConfig::two_pass_over_current_hiz`, while the
//! `two_phase_occlusion` setting is on): the early phase draws what was visible
//! last frame and last frame's pyramid does not hide, `VgHizLateFoliage` builds
//! a pyramid of that depth, and the late phase retests the rest against it and
//! against the depth the drawers before the run left, so plants hide plants and
//! nothing this frame's depth leaves visible is missing. Its seeding reads the
//! producer's instance count ([`VgRun::instance_count`]), not the buffer's rows.
//!
//! Every pass of the chain records nothing in a frame where `VgInputs` did not
//! publish its cull inputs (virtual geometry off, no asset ready, or the
//! scene buffers not published yet), so an idle chain is nearly free.

use std::sync::Arc;

use helio_core::graph::ports::{
    Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Value,
};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderGraph, RenderPass, Result as HelioResult,
};
use helio_feature_api::{NodeBuild, NodeDescriptor};
use helio_pass_vg_bvh::{tree_contracts, VgBvhPass, VgBvhPorts};
use helio_pass_vg_cull::{
    run_columns, VgCullConfig, VgCullDemand, VgCullDynamic, VgCullEarlyPass, VgCullEarlyPorts,
    VgCullFrameData, VgCullInputsData, VgCullLatePorts,
};
use helio_pass_vg_raster::{
    raster_columns, VgHizPass, VgHizPorts, VgHizSource, VgRasterConfig, VgRasterEarlyPorts,
    VgRasterFrameData, VgRasterLatePorts, VgRasterPasses, VgRasterShared,
};
use helio_pass_vg_shade::{VgShadePass, VgShadePorts, VgShadeSources};
use helio_vg_format::{VgMode, VgRun, VgRunGate};
use helio_vg_stream::VgRuntime;

/// Ordering marker written by [`VgStreamBeginPass`]: the frame's run services
/// the stream before its inputs are gathered.
pub const VG_STREAM: Contract<Value<()>> =
    Contract::<Value<()>>::value("vg_stream", "helio.vg.stream");

/// Whether `device` can run the virtual-geometry passes: the cull's bind
/// group needs [`helio_pass_vg_cull::STORAGE_BUFFERS`] storage buffers (the
/// composed object and part rows and the instance contexts included)
/// and two sampled textures (plan section 6: the
/// pass set is simply absent on devices below that, and classic rendering is
/// unchanged), the shade pass 8 storage textures, and the vertex-pulling
/// raster `INDIRECT_FIRST_INSTANCE`.
pub fn virtual_geometry_supported(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_storage_buffers_per_shader_stage >= helio_pass_vg_cull::STORAGE_BUFFERS
        && limits.max_storage_textures_per_shader_stage >= 8
        && limits.max_bind_groups >= 4
        && device
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
}

/// Services the store and starts the streaming step before any VG pass
/// records.
pub struct VgStreamBeginPass {
    decls: Vec<PortDecl>,
    out: Port<Value<()>>,
    runtime: VgRuntime,
}

fn declare_stream_begin(io: &mut Io) -> Port<Value<()>> {
    io.publish("stream_out", VG_STREAM)
}

impl VgStreamBeginPass {
    fn new(runtime: VgRuntime) -> Self {
        let mut io = Io::default();
        let out = declare_stream_begin(&mut io);
        Self {
            decls: io.into_ports(),
            out,
            runtime,
        }
    }
}

impl RenderPass for VgStreamBeginPass {
    fn name(&self) -> &'static str {
        "VgStream"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        {
            helio_core::cpu_scope!("VgStream: register assets");
            self.runtime.service(ctx.device, ctx.queue);
        }
        helio_core::cpu_scope!("VgStream: stream pages");
        self.runtime.update(ctx.owns_device);
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }

    fn publish(&self, io: &mut PassIo) {
        io.publish(self.out, ());
    }
}

/// Where a run's instance and object rows come from.
#[derive(Clone, Copy)]
enum RowPorts {
    /// The scene's rows.
    Scene {
        instances: Port<Buffer>,
        objects: Port<Buffer>,
    },
    /// Columns a pass publishes ([`helio_mesh_api::vg_run_instances`]).
    Run {
        instances: Opt<Buffer>,
        objects: Opt<Buffer>,
        remaps: Option<Opt<Buffer>>,
        composed: Option<Opt<Buffer>>,
        count: Option<Opt<Buffer>>,
    },
}

/// The ports of [`VgInputsPass`].
#[derive(Clone, Copy)]
struct VgInputsPorts {
    rows: RowPorts,
    /// `[nodes, header, items]` of a run with a tree.
    tree: Option<[Opt<Buffer>; 3]>,
    materials: Port<Buffer>,
    out: Port<Value<VgCullInputsData>>,
}

impl VgInputsPorts {
    fn declare(io: &mut Io, run: &VgRun) -> Self {
        // The frame's run services the stream first; a later run reads what it
        // streamed.
        if !run.registry() {
            io.maybe("stream", VG_STREAM);
        }
        let tree = run.tree.map(|tree| {
            let columns = tree_contracts(tree);
            [
                io.maybe("tree_nodes", columns.nodes),
                io.maybe("tree_header", columns.header),
                io.maybe("tree_items", columns.items),
            ]
        });
        let rows = match helio_mesh_api::vg_run_instances(run) {
            None => RowPorts::Scene {
                instances: io.scene(helio_mesh_api::VG_INSTANCE_ROWS),
                objects: io.scene(helio_mesh_api::STATIC_OBJECTS),
            },
            Some(columns) => RowPorts::Run {
                instances: io.maybe("run_instances", columns.instances),
                objects: io.maybe("run_objects", columns.objects),
                remaps: columns.remaps.map(|c| io.maybe("run_remaps", c)),
                composed: columns.composed.map(|c| io.maybe("run_composed_parts", c)),
                count: columns.count.map(|c| io.maybe("run_instance_count", c)),
            },
        };
        Self {
            rows,
            tree,
            materials: io.scene(helio_mats::MATERIALS),
            out: io.publish("cull_inputs_out", run_columns(run).inputs),
        }
    }
}

/// Publishes a run's cull inputs ([`VgCullInputsData`]) when virtual geometry
/// has something to draw this frame.
pub struct VgInputsPass {
    decls: Vec<PortDecl>,
    ports: VgInputsPorts,
    runtime: VgRuntime,
    raster: VgRasterShared,
    snapshot: Option<VgCullInputsData>,
    run: &'static VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
}

impl VgInputsPass {
    fn new(
        runtime: VgRuntime,
        raster: VgRasterShared,
        run: &'static VgRun,
        gate: Option<VgRunGate>,
    ) -> Self {
        let mut io = Io::default();
        let ports = VgInputsPorts::declare(&mut io, run);
        Self {
            decls: io.into_ports(),
            ports,
            runtime,
            raster,
            snapshot: None,
            run,
            gate,
        }
    }
}

impl RenderPass for VgInputsPass {
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    fn name(&self) -> &'static str {
        self.run.names.inputs
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.snapshot = None;
        let settings = self.runtime.settings();
        let debug = std::env::var_os("VG_DEBUG").is_some();
        if settings.mode == VgMode::Off || !self.runtime.any_ready() {
            if debug {
                eprintln!(
                    "VgInputs: idle (mode {:?}, ready {})",
                    settings.mode,
                    self.runtime.any_ready()
                );
            }
            return Ok(());
        }
        let buffer = |port: Opt<Buffer>| ctx.ports.try_buffer(port).cloned();
        // A run whose instances may be composed (`VgRun::composed_parts`): its own object rows
        // are the composed rows, with its part table beside them.
        let mut composed_objects = None;
        let mut composed_parts = None;
        let mut instance_count_words = None;
        let (instances, objects, remaps) = match self.ports.rows {
            RowPorts::Scene { instances, objects } => {
                let (Some(instances), Some(objects)) =
                    (ctx.ports.rows(instances), ctx.ports.rows(objects))
                else {
                    if debug {
                        eprintln!("VgInputs: vg_instances / static_objects not published");
                    }
                    return Ok(());
                };
                (instances.buffer.clone(), objects.buffer.clone(), None)
            }
            RowPorts::Run {
                instances,
                objects,
                remaps,
                composed,
                count,
            } => {
                let (Some(instances), Some(objects)) = (buffer(instances), buffer(objects)) else {
                    return Ok(());
                };
                // A run drawn where its instances are has no remaps.
                let remaps = match remaps {
                    Some(port) => match buffer(port) {
                        Some(remaps) => Some(remaps),
                        None => return Ok(()),
                    },
                    None => None,
                };
                if let Some(parts) = composed.and_then(buffer) {
                    composed_objects = Some(objects.clone());
                    composed_parts = Some(parts);
                }
                // A producer that does not count its rows yet publishes none: the cull then
                // seeds every row.
                instance_count_words = count.and_then(buffer);
                (instances, objects, remaps)
            }
        };
        let tree = match self.ports.tree {
            Some([nodes, header, items]) => {
                let (Some(nodes), Some(header), Some(items)) =
                    (buffer(nodes), buffer(header), buffer(items))
                else {
                    return Ok(());
                };
                Some([nodes, header, items])
            }
            None => None,
        };
        let Some((stream, largest)) = self.runtime.with_store(|store| {
            let b = store.stream_buffers();
            (
                b.as_array().map(|buffer| buffer.clone()),
                store.largest_asset(),
            )
        }) else {
            return Ok(());
        };
        self.raster
            .ensure_targets(ctx.device, ctx.width, ctx.height);
        if debug {
            eprintln!(
                "{}: ACTIVE, instance rows {}",
                self.run.names.inputs,
                instances.size() / 16
            );
        }
        let instance_count = (instances.size()
            / std::mem::size_of::<helio_vg_format::GpuVgInstance>() as u64)
            as u32;
        self.snapshot = Some(VgCullInputsData {
            instance_count,
            // Every row: how many are live is known only to the GPU.
            demand: VgCullDemand::for_instances(instance_count, largest),
            instances,
            objects,
            remaps,
            composed_objects,
            composed_parts,
            instance_count_words,
            stream,
            tree,
            materials: ctx
                .ports
                .rows(self.ports.materials)
                .map(|m| m.buffer.clone()),
        });
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }

    fn publish(&self, io: &mut PassIo) {
        if let Some(inputs) = &self.snapshot {
            io.publish(self.ports.out, inputs.clone());
        }
    }
}

/// The ports of [`VgStreamEndPass`], declared for their order alone: it
/// records after the direct run's cull and raster.
fn declare_stream_end(io: &mut Io) {
    io.maybe("cull_late_data", run_columns(&VgRun::DIRECT).cull);
    io.maybe("raster_data", raster_columns(&VgRun::DIRECT).raster);
}

/// Records the page-request readback after the last pass that appends
/// requests, so the next frame's `VgStream` can decode it.
pub struct VgStreamEndPass {
    decls: Vec<PortDecl>,
    runtime: VgRuntime,
}

impl VgStreamEndPass {
    fn new(runtime: VgRuntime) -> Self {
        let mut io = Io::default();
        declare_stream_end(&mut io);
        Self {
            decls: io.into_ports(),
            runtime,
        }
    }
}

impl RenderPass for VgStreamEndPass {
    fn name(&self) -> &'static str {
        "VgStreamEnd"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // What `VgInputs` asks of any run, not whether the direct run published its inputs: a run
        // after this pass (the foliage run while only Clade draws) requests pages too, read back
        // with the next frame's.
        if self.runtime.settings().mode == VgMode::Off || !self.runtime.any_ready() {
            return Ok(());
        }
        let Some(plan) = self
            .runtime
            .with_store(|store| store.begin_feedback_readback())
            .flatten()
        else {
            return Ok(());
        };
        let mut rec = ctx.graphics_cmds();
        rec.copy_buffer_to_buffer(&plan.src, 0, &plan.staging, 0, plan.bytes);
        rec.clear_buffer(&plan.src, 0, Some(plan.bytes));
        Ok(())
    }
}

/// A node that builds a run's chain.
pub(crate) trait RunNode {
    /// The node's ports are those of every pass of `run`'s chain, declared a
    /// pass at a time: the passes share what they read, and a port's name is
    /// one pass's own.
    fn with_run_ports(self, run: &'static VgRun) -> Self;
}

impl RunNode for NodeDescriptor {
    fn with_run_ports(mut self, run: &'static VgRun) -> Self {
        if !run.registry() {
            self = self
                .with_declare(|io| {
                    declare_stream_begin(io);
                })
                .with_ports::<VgBvhPorts>()
                .with_declare(declare_stream_end);
        }
        if run.builds_hiz_early {
            self = self.with_declare(|io| {
                VgHizPorts::declare(io, run, VgHizSource::FrameDepth);
            });
        }
        self.with_declare(|io| {
            VgInputsPorts::declare(io, run);
        })
        .with_declare(|io| {
            VgCullEarlyPorts::declare(io, run);
        })
        .with_declare(|io| {
            VgCullLatePorts::declare(io, run);
        })
        .with_declare(|io| {
            VgRasterEarlyPorts::declare(io, run);
        })
        .with_declare(|io| {
            VgRasterLatePorts::declare(io, run);
        })
        .with_declare(|io| {
            VgHizPorts::declare(io, run, VgHizSource::PhaseZero);
        })
        .with_declare(|io| {
            VgShadePorts::declare(io, run);
        })
    }
}

/// Where a run's passes go: a graph, or a node's build, which keeps another
/// feature's pass off the node's pins.
trait PassSink {
    fn add(&mut self, pass: Box<dyn RenderPass>);
    /// A pass the node does not own the ports of.
    fn add_foreign(&mut self, pass: Box<dyn RenderPass>) {
        self.add(pass);
    }
}

impl PassSink for RenderGraph {
    fn add(&mut self, pass: Box<dyn RenderPass>) {
        self.add_pass(pass);
    }
}

impl PassSink for NodeBuild<'_, '_> {
    fn add(&mut self, pass: Box<dyn RenderPass>) {
        self.graph.add_pass(pass);
    }

    fn add_foreign(&mut self, pass: Box<dyn RenderPass>) {
        self.hidden(|build| build.graph.add_pass(pass));
    }
}

/// The settings the cull re-reads every frame, for frames rendered at `scale`
/// of the display's resolution.
fn cull_settings(runtime: &VgRuntime, run: &VgRun, scale: f32) -> VgCullDynamic {
    let foliage = *run == VgRun::FOLIAGE;
    let s = runtime.settings();
    VgCullDynamic {
        tau_px: runtime.drawn_tau_px() * scale,
        prefetch_factor: s.prefetch_factor,
        tile_density_limit: s.tile_density_limit,
        mode: s.mode,
        two_phase_occlusion: s.two_phase_occlusion,
        fit_surface_bins: s.fit_surface_bins,
        leaf_error: s.leaf_error,
        ask_in_view: s.ask_in_view,
        sw_edge_px: s.sw_edge_px,
        sw_edge_masked_px: s.sw_edge_masked_px,
        max_visible_clusters: s.max_visible_clusters,
        // Only the foliage run (Clade) has a report.
        report: foliage && runtime.report_requested(),
        // The project's `clade.cull` is the foliage run's; the others test everything.
        scope: if foliage { s.foliage_cull } else { Default::default() },
    }
}

/// The clusters one bin of a run holds before any is dropped, at the least, under `settings`; 0 while
/// virtual geometry is off. The cull grows a bin to a quarter of `max_visible_clusters` rounded up to a
/// power of two, and never past [`helio_pass_vg_cull::MAX_BIN_CAPACITY`]: this leaves the rounding out,
/// so it is never more than the cull allows.
fn run_cluster_capacity(settings: &helio_vg_stream::VgRuntimeSettings) -> u32 {
    if settings.mode == VgMode::Off {
        return 0;
    }
    (settings.max_visible_clusters / 4).min(helio_pass_vg_cull::MAX_BIN_CAPACITY)
}

/// Adds the virtual-geometry chain to `graph` if `settings` name a runtime
/// and the device supports it, for `view` (`helio_core::view`). Returns
/// whether it was added.
///
/// Streaming is the frame's: a secondary view (a reflection, a portal's)
/// culls, rasterizes and shades the clusters the frame's own view streamed,
/// and adds no stream begin or end of its own (two would service the store
/// and read back feedback twice a frame).
pub fn add_virtual_geometry_passes(
    graph: &mut RenderGraph,
    device: &Arc<wgpu::Device>,
    settings: &helio_vg_stream::VgSettings,
    view: helio_core::ViewDescription,
    impostors: helio_mesh_api::ImpostorSwitch,
    shade: &VgShadeSources,
) -> bool {
    let Some(id) = settings.runtime else {
        return false;
    };
    let Some(runtime) = VgRuntime::from_handle_id(id) else {
        log::warn!("virtual geometry: runtime {id} is gone; building the classic graph");
        return false;
    };
    // The host keeps instances' full classic geometry where the renderer
    // cannot draw their clusters, and releases it where it can.
    let supported = virtual_geometry_supported(device);
    runtime.set_renderer_support(supported);
    if !supported {
        log::info!(
            "virtual geometry: device lacks {} storage buffers per stage or INDIRECT_FIRST_INSTANCE; \
             classic rendering only",
            helio_pass_vg_cull::STORAGE_BUFFERS
        );
        return false;
    }

    add_run(graph, device, runtime, settings.render_scale, view, &VgRun::DIRECT, None, impostors, shade, None);
    true
}

/// Adds the second virtual-geometry run ([`VgRun::SECONDARY`]): virtual
/// geometry through the frame's portal chains, after the mask and the classic
/// occurrences. Returns whether it was added (as [`add_virtual_geometry_passes`]).
pub fn add_portal_virtual_geometry_passes(
    graph: &mut RenderGraph,
    device: &Arc<wgpu::Device>,
    settings: &helio_vg_stream::VgSettings,
    view: helio_core::ViewDescription,
    shade: &VgShadeSources,
) -> bool {
    // A view other than the frame's draws no portal chains.
    if !view.is_primary() {
        return false;
    }
    let Some(runtime) = settings.runtime.and_then(VgRuntime::from_handle_id) else {
        return false;
    };
    if !virtual_geometry_supported(device) {
        return false;
    }
    let gate = VgRunGate::default();
    graph.add_pass(Box::new(VgPortalInstancesPass::new(device, gate.clone())));
    add_run(
        graph,
        device,
        runtime,
        settings.render_scale,
        view,
        &VgRun::SECONDARY,
        Some(gate),
        // Impostors draw no portal occurrences: those stay clusters.
        Default::default(),
        shade,
        None,
    );
    true
}

/// Adds the foliage virtual-geometry run ([`VgRun::FOLIAGE`]): virtual geometry
/// over the instances an owner without a level object per instance publishes
/// (stored foliage), drawn after the direct run and the portals against the
/// depth they left, where the instances stand. Its passes are members only
/// while `gate` is open (the owner opens it while it publishes some), so a
/// frame without such an owner schedules none of them. Returns whether it was
/// added (as [`add_virtual_geometry_passes`]).
pub fn add_foliage_virtual_geometry_passes(
    graph: &mut RenderGraph,
    device: &Arc<wgpu::Device>,
    settings: &helio_vg_stream::VgSettings,
    view: helio_core::ViewDescription,
    impostors: helio_mesh_api::ImpostorSwitch,
    gate: VgRunGate,
    shade: &VgShadeSources,
) -> bool {
    // A view other than the frame's draws no owner's instances.
    if !view.is_primary() {
        return false;
    }
    let Some(runtime) = settings.runtime.and_then(VgRuntime::from_handle_id) else {
        return false;
    };
    if !virtual_geometry_supported(device) {
        return false;
    }
    add_run(graph, device, runtime, settings.render_scale, view, &VgRun::FOLIAGE, Some(gate), impostors, shade, None);
    true
}

/// Adds the run of the mesh instance sets ([`VgRun::SETS`]) for the producer that offered `sets`: its
/// `late` pass, which lists what the last frame's depth hid, goes between the run's halves. `fades`: some
/// set dissolves over a distance. Returns whether it was added (as [`add_virtual_geometry_passes`]).
#[allow(clippy::too_many_arguments)] // As `add_run`.
pub fn add_mesh_set_virtual_geometry_passes(
    build: &mut NodeBuild<'_, '_>,
    device: &Arc<wgpu::Device>,
    settings: &helio_vg_stream::VgSettings,
    view: helio_core::ViewDescription,
    sets: &helio_mesh_api::MeshSetRun,
    late: Box<dyn RenderPass>,
    fades: bool,
    shade: &VgShadeSources,
) -> bool {
    let Some(runtime) = settings.runtime.and_then(VgRuntime::from_handle_id) else {
        return false;
    };
    if !view.is_primary() || !virtual_geometry_supported(device) {
        return false;
    }
    let between = Between { sets, late, fades };
    let (gate, scale) = (sets.gate.clone(), settings.render_scale);
    add_run(build, device, runtime, scale, view, &VgRun::SETS, Some(gate), Default::default(), shade, Some(between));
    true
}

/// What the producer of [`VgRun::SETS`] has the run built with.
struct Between<'a> {
    sets: &'a helio_mesh_api::MeshSetRun,
    late: Box<dyn RenderPass>,
    fades: bool,
}

/// The passes of `run`: the frame's own run streams (on the frame's view);
/// a run over published instances ([`VgRun::registry`]) culls one exact phase
/// against the depth it is drawn over and is scheduled only while `gate` is
/// open; one drawn through portal chains ([`VgRun::chained`])
/// also clips every pixel to its chain.
#[allow(clippy::too_many_arguments)] // One caller a run; each argument is the run's.
fn add_run(
    graph: &mut dyn PassSink,
    device: &Arc<wgpu::Device>,
    runtime: VgRuntime,
    render_scale: f32,
    view: helio_core::ViewDescription,
    run: &'static VgRun,
    gate: Option<VgRunGate>,
    impostors: helio_mesh_api::ImpostorSwitch,
    shade_sources: &VgShadeSources,
    between: Option<Between<'_>>,
) {
    let registry = run.registry();
    let chained = run.chained();
    let raster = VgRasterPasses::new(
        device,
        VgRasterConfig {
            clip: view.clipped,
            chain_clip: chained,
            impostor_switch: impostors,
            row_dissolve: between.as_ref().is_some_and(|between| between.fades),
            ..VgRasterConfig::default()
        },
        run,
    );
    let raster_shared = raster.shared.clone();
    raster_shared.share_masked(&shade_sources.masked);
    // From the build on, ahead of the scene's material programs: queued behind them at the first
    // frame, it held that frame, and the instances of a gated run, for seconds. A chained run's are
    // its own, and few levels have portals: they wait for its gate.
    if !chained {
        raster_shared.start_pipelines();
        shade_sources.kernels.start();
    }

    let source_runtime = runtime.clone();
    // An owner's run culls against itself as well as against the depth it is drawn over
    // (two-pass); the portal run keeps its one exact phase.
    let two_pass = registry && !chained;
    let cull_config = VgCullConfig {
        sw_masked: !raster.shared.uses_tile_fallback(),
        current_hiz: run.builds_hiz_early,
        two_pass_over_current_hiz: two_pass,
        seeds_instances: run.tree.is_none(),
        impostor_switch: impostors,
        ..VgCullConfig::default()
    };
    let (cull_early, cull_late) = VgCullEarlyPass::pair_sharing(device, cull_config, run, &shade_sources.cull);
    let cull_early =
        cull_early.with_settings_source(Arc::new(move || cull_settings(&source_runtime, run, render_scale)));
    let cull_early = if *run == VgRun::FOLIAGE {
        let sink_runtime = runtime.clone();
        cull_early.with_fallback_sink(Arc::new(move |fell_back| sink_runtime.set_foliage_cull_fell_back(fell_back)))
    } else {
        cull_early
    };
    // The pyramid passes drop out while the scope tests no depth.
    let tests_depth = cull_early.tests_depth();
    if let Some(between) = &between {
        between.sets.set_built(tests_depth.clone());
    }
    let cull_early = if *run == VgRun::FOLIAGE {
        let sink_runtime = runtime.clone();
        cull_early.with_report_sink(Arc::new(move |report| sink_runtime.publish_report(report)))
    } else {
        cull_early
    };

    let streams = !registry && view.is_primary();
    if streams {
        graph.add(Box::new(VgStreamBeginPass::new(runtime.clone())));
    }
    let inputs = VgInputsPass::new(runtime.clone(), raster_shared, run, gate.clone());
    let tau_runtime = runtime.clone();
    let mut shade = VgShadePass::for_run(device, run, shade_sources)
        .with_tau_source(Arc::new(move || tau_runtime.drawn_tau_px() * render_scale))
        .with_impostor_switch(impostors);
    // An owner of instances draws them classic until the run's long pipelines
    // land (it reads the gate); any other run's first draw waits for what is left of the compile.
    if let Some(gate) = gate.as_ref().filter(|_| two_pass) {
        shade = shade.with_classic_while_compiling();
        raster.shared.set_classic_while_compiling(true);
        gate.watch(shade.pipelines_probe());
        gate.watch(raster.shared.masked_probe());
    }
    match gate {
        None => {
            graph.add(Box::new(VgBvhPass::new(device)));
            graph.add(Box::new(inputs));
            graph.add(Box::new(cull_early));
            graph.add(Box::new(raster.early));
            graph.add(Box::new(raster.hiz_late));
            graph.add(Box::new(cull_late));
            graph.add(Box::new(raster.late));
            if streams {
                graph.add(Box::new(VgStreamEndPass::new(runtime)));
            }
            graph.add(Box::new(shade));
        }
        Some(gate) => {
            // Its instances are what the producer's spatial query found: no
            // tree (the cull seeds each), an exact phase against this frame's
            // depth, and for a two-pass run a Hi-Z of its own phase-0 depth
            // that the late phase retests the deferred work against.
            graph.add(Box::new(inputs));
            if run.builds_hiz_early {
                graph.add(Box::new(
                    VgHizPass::new(device, run, VgHizSource::FrameDepth)
                        .with_gate(gate.clone())
                        .while_wanted(tests_depth.clone()),
                ));
            }
            graph.add(Box::new(cull_early.with_gate(gate.clone())));
            graph.add(Box::new(raster.early.with_gate(gate.clone())));
            if two_pass {
                graph.add(Box::new(raster.hiz_late.with_gate(gate.clone()).while_wanted(tests_depth)));
            }
            if let Some(between) = between {
                graph.add_foreign(between.late);
            }
            graph.add(Box::new(cull_late.with_gate(gate.clone())));
            graph.add(Box::new(raster.late.with_gate(gate.clone())));
            graph.add(Box::new(shade.with_gate(gate)));
        }
    }
}

mod feature;
mod portal_instances;
pub use feature::VgFeature;
pub use portal_instances::VgPortalInstancesPass;

/// `config` building the virtual-geometry passes for `runtime` (when the
/// device supports them). `VG_DEBUG_VIEW` selects a virtual-geometry debug
/// view at creation (tests, headless captures); an explicit `debug_mode` is
/// left alone.
pub fn with_virtual_geometry(
    mut config: helio::RendererConfig,
    runtime: &helio_vg_stream::VgRuntime,
) -> helio::RendererConfig {
    let settings = helio_vg_stream::VgSettings::for_runtime(runtime);
    config
        .features
        .insert_scaled(move |scale| settings.at_scale(scale));
    if config.debug_mode == 0 {
        if let Some(view) = helio_vg_format::debug_view::from_env() {
            config.debug_mode = view.id();
        }
    }
    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_vg_stream::VgRuntimeSettings;

    /// What an owner is told a bin holds is never more than the cull's own ceiling (a quarter of the
    /// visible-cluster setting, rounded up, clamped to `MAX_BIN_CAPACITY`), whatever the setting, and
    /// nothing while virtual geometry is off.
    #[test]
    fn an_owner_is_never_told_more_than_a_bin_holds() {
        let defaults = VgRuntimeSettings::default();
        assert_eq!(run_cluster_capacity(&defaults), helio_pass_vg_cull::MAX_BIN_CAPACITY);
        for max_visible_clusters in [0, 64, 1000, 100_000, 3_000_001, 4_194_304, u32::MAX] {
            let told = run_cluster_capacity(&VgRuntimeSettings { max_visible_clusters, ..defaults });
            let ceiling = (u64::from(max_visible_clusters / 4).max(16).next_power_of_two())
                .min(u64::from(helio_pass_vg_cull::MAX_BIN_CAPACITY));
            assert!(u64::from(told) <= ceiling, "{max_visible_clusters}: told {told}, a bin holds {ceiling}");
        }
        assert_eq!(run_cluster_capacity(&VgRuntimeSettings { mode: VgMode::Off, ..defaults }), 0);
    }
}
