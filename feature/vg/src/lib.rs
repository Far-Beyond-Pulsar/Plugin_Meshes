//! Graph glue for virtual geometry (plan `docs/public/docs/engine-dev/geometry/virtual-geometry.md`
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
//! GBuffer (classic; VG-active rows are skipped by the main-view cull), terrain
//!  VgStream        service the store, start last frame's readback, stream pages
//!  VgBvh           instance BVH over `vg_instances`
//!  VgInputs        publishes `VgCullInputs` as `vg_cull_inputs`: the scene's
//!                  rows, then an owner's published ones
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
//! decals / deferred light: unchanged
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
//! An owner without a level object per instance (stored foliage:
//! `helio_mesh_api::owned_geometry`) publishes its instances into the frame's
//! own run ([`helio_vg_format::VgPublished`]): [`VgInputsPass`] appends its rows
//! to the scene's, the cull seeds each of them beside the tree's root, and one
//! traversal, one Hi-Z, one visibility buffer, one resolve and one shade draw
//! both, so plants and meshes hide each other in the same two phases and the
//! full-screen work is done once. A frame without such an owner's rows binds the
//! scene's buffer itself.
//!
//! The plants' run ([`helio_mesh_api::VG_PLANTS`], [`add_plant_virtual_geometry_passes`]) draws the
//! mesh objects shown as composed plants.
//!
//! The third run ([`VgRun::SETS`], [`add_mesh_set_virtual_geometry_passes`])
//! draws the mesh instance sets right after the frame's own. Its producer culls
//! them itself and adds what the last frame's depth hid between the run's two
//! halves, so it has a queue, a pyramid and a gate of its own: its cull is
//! two-pass over the depth the frame's run left
//! (`VgCullConfig::two_pass_over_current_hiz`, while the `two_phase_occlusion`
//! setting is on).
//!
//! Every pass of the chain records nothing in a frame where `VgInputs` did not
//! publish `vg_cull_inputs` (virtual geometry off, no asset ready, or the
//! scene buffers not published yet), so an idle chain is nearly free.

use std::sync::Arc;

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Value};
use helio_core::{
    DisplayPixels, PassContext, PassIo, PrepareContext, RenderGraph, RenderPass,
    Result as HelioResult,
};
use helio_feature_api::{NodeBuild, NodeDescriptor};
use helio_pass_vg_bvh::{tree_contracts, VgBvhPass, VgBvhPorts};
use helio_pass_vg_cull::{
    run_columns, VgCullConfig, VgCullDemand, VgCullDynamic, VgCullEarlyPass, VgCullEarlyPorts,
    VgCullInputsData, VgCullLatePorts,
};
use helio_pass_vg_raster::{
    raster_columns, VgHizPass, VgHizPorts, VgHizSource, VgRasterConfig, VgRasterEarlyPorts,
    VgRasterLatePorts, VgRasterPasses, VgRasterShared,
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

    /// Pages stream, and the host takes in its loads, only while frames are
    /// drawn.
    fn needs_frame(&self) -> bool {
        self.runtime.busy()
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
    /// The scene's rows, and an owner's after them.
    Scene {
        instances: Port<Buffer>,
        objects: Port<Buffer>,
        published: Option<PublishedPorts>,
    },
    /// Columns a pass publishes ([`helio_mesh_api::vg_run_instances`]).
    Run {
        instances: Opt<Buffer>,
        objects: Opt<Buffer>,
        remaps: Option<Opt<Buffer>>,
        count: Option<Opt<Buffer>>,
        /// The part table of a run whose pass publishes composed instances: its
        /// instances are read as an owner's (`INST_PUBLISHED`).
        composed_parts: Option<Opt<Buffer>>,
    },
}

/// The ports of an owner's rows ([`helio_mesh_api::VgPublishedInstances`]):
/// absent in a frame whose owner publishes nothing.
#[derive(Clone, Copy)]
struct PublishedPorts {
    instances: Opt<Buffer>,
    objects: Opt<Buffer>,
    composed_parts: Opt<Buffer>,
    count: Opt<Buffer>,
}

/// An owner's rows this frame.
struct PublishedRows {
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
    composed_parts: wgpu::Buffer,
    count: wgpu::Buffer,
}

impl PublishedPorts {
    fn rows(self, ctx: &PrepareContext) -> Option<PublishedRows> {
        let buffer = |port: Opt<Buffer>| ctx.ports.try_buffer(port).cloned();
        Some(PublishedRows {
            instances: buffer(self.instances)?,
            objects: buffer(self.objects)?,
            composed_parts: buffer(self.composed_parts)?,
            count: buffer(self.count)?,
        })
    }
}

fn instance_rows(buffer: &wgpu::Buffer) -> u32 {
    (buffer.size() / INSTANCE_BYTES) as u32
}

/// The ports of [`VgInputsPass`].
#[derive(Clone, Copy)]
struct VgInputsPorts {
    rows: RowPorts,
    /// `[nodes, header, items]` of a run with a tree.
    tree: Option<[Opt<Buffer>; 3]>,
    materials: Port<Buffer>,
    /// The poses of skinned instances.
    poses: Port<Buffer>,
    /// What places the rows of rigid frames.
    spaces: Opt<Buffer>,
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
                published: helio_mesh_api::vg_published_instances(run).map(|columns| {
                    PublishedPorts {
                        instances: io.maybe("published_instances", columns.instances),
                        objects: io.maybe("published_objects", columns.objects),
                        composed_parts: io
                            .maybe("published_composed_parts", columns.composed_parts),
                        count: io.maybe("published_instance_count", columns.count),
                    }
                }),
            },
            Some(columns) => RowPorts::Run {
                instances: io.maybe("run_instances", columns.instances),
                objects: io.maybe("run_objects", columns.objects),
                remaps: columns.remaps.map(|c| io.maybe("run_remaps", c)),
                count: columns.count.map(|c| io.maybe("run_instance_count", c)),
                composed_parts: helio_mesh_api::vg_run_composed_parts(run)
                    .map(|c| io.maybe("run_composed_parts", c)),
            },
        };
        Self {
            rows,
            tree,
            materials: io.scene(helio_mats::MATERIALS),
            poses: io.scene(helio_mesh_api::SKIN_POSES),
            spaces: io.host_maybe(COORDINATE_SPACES.name, COORDINATE_SPACES),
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
    /// Whether an owner's rows are drawn beside the scene's: in the frame's own
    /// view only (an owner culls for no other).
    owners: bool,
    /// The scene's rows and the published ones after them, one buffer because a
    /// visible cluster names its instance by one index. Remade when they grow.
    merged: Option<wgpu::Buffer>,
    /// What [`Self::merged`] is copied from this frame, in order.
    merges: Option<[wgpu::Buffer; 2]>,
    /// `static_objects` of a frame whose scene has none (published rows only):
    /// one zero row, never read.
    no_objects: wgpu::Buffer,
    gate: Option<helio_vg_format::VgRunGate>,
}

const INSTANCE_BYTES: u64 = std::mem::size_of::<helio_vg_format::GpuVgInstance>() as u64;

impl VgInputsPass {
    fn new(
        device: &wgpu::Device,
        runtime: VgRuntime,
        raster: VgRasterShared,
        run: &'static VgRun,
        owners: bool,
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
            owners,
            merged: None,
            merges: None,
            no_objects: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG No Scene Objects"),
                size: std::mem::size_of::<helio_mesh_api::StaticObjectRow>() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            gate,
        }
    }

    /// The buffer of [`Self::merged`] with room for `rows`.
    fn merged_for(&mut self, device: &wgpu::Device, rows: u32) -> wgpu::Buffer {
        let bytes = u64::from(rows) * INSTANCE_BYTES;
        // Exactly the rows bound this frame: the passes read the buffer's length as the row count.
        if self
            .merged
            .as_ref()
            .is_none_or(|merged| merged.size() != bytes)
        {
            self.merged = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG Instances (scene and published)"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        self.merged.clone().expect("made above")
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
        self.merges = None;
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
        let tree = self.ports.tree.and_then(|[nodes, header, items]| {
            Some([buffer(nodes)?, buffer(header)?, buffer(items)?])
        });
        let (instances, objects, remaps, published, count) = match self.ports.rows {
            RowPorts::Scene {
                instances,
                objects,
                published,
            } => {
                let published = published
                    .filter(|_| self.owners)
                    .and_then(|ports| ports.rows(ctx));
                // The scene's rows are drawn through the tree over them: all of it or none.
                let scene = tree.as_ref().and_then(|_| {
                    Some((
                        ctx.ports.rows(instances)?.buffer.clone(),
                        ctx.ports.rows(objects)?.buffer.clone(),
                    ))
                });
                let (instances, objects) = match scene {
                    Some((instances, objects)) => (Some(instances), objects),
                    None if published.is_some() => (None, self.no_objects.clone()),
                    None => {
                        if debug {
                            eprintln!("VgInputs: vg_instances / static_objects not published");
                        }
                        return Ok(());
                    }
                };
                let count = published.as_ref().map(|p| p.count.clone());
                (instances, objects, None, published, count)
            }
            RowPorts::Run {
                instances,
                objects,
                remaps,
                count,
                composed_parts,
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
                // A producer that does not count its rows yet publishes none: every row is seeded.
                let count = count.and_then(buffer);
                match composed_parts {
                    // Composed instances read their object rows and parts as an owner's do.
                    Some(port) => {
                        let (Some(composed_parts), Some(words)) = (buffer(port), count.clone())
                        else {
                            return Ok(());
                        };
                        let rows = PublishedRows {
                            instances,
                            objects: objects.clone(),
                            composed_parts,
                            count: words,
                        };
                        (None, objects, remaps, Some(rows), count)
                    }
                    None => (Some(instances), objects, remaps, None, count),
                }
            }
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
        let materials = ctx
            .ports
            .rows(self.ports.materials)
            .map(|m| m.buffer.clone());
        let poses = ctx
            .ports
            .rows(self.ports.poses)
            .map(|poses| poses.buffer.clone());
        self.raster
            .ensure_targets(ctx.device, ctx.width, ctx.height);
        let scene_rows = instances.as_ref().map_or(0, instance_rows);
        let instance_count = scene_rows
            + published
                .as_ref()
                .map_or(0, |p| instance_rows(&p.instances));
        if debug {
            eprintln!(
                "{}: ACTIVE, instance rows {instance_count} ({scene_rows} the run's own)",
                self.run.names.inputs
            );
        }
        let rows = match (instances, &published) {
            (Some(instances), None) => instances,
            (None, Some(published)) => published.instances.clone(),
            (Some(instances), Some(published)) => {
                self.merges = Some([instances, published.instances.clone()]);
                self.merged_for(ctx.device, instance_count)
            }
            (None, None) => return Ok(()),
        };
        self.snapshot = Some(VgCullInputsData {
            // Every row: how many are live is known only to the GPU.
            instance_count,
            demand: VgCullDemand::for_instances(instance_count, largest),
            // Seeded: the published rows after the scene's, and every row of a run with no tree.
            first_seeded: if self.run.tree.is_some() {
                scene_rows
            } else {
                0
            },
            instances: rows,
            objects,
            remaps,
            // An instance set's producer draws it classic meanwhile. The scene's own rows are drawn
            // classic too where the project turned the meshes' run off and an owner's keeps it going.
            classic_while_compiling: if self.run.registry() {
                !self.run.chained()
            } else {
                published.is_some() && (scene_rows == 0 || !settings.meshes)
            },
            published_objects: published.as_ref().map(|p| p.objects.clone()),
            composed_parts: published.map(|p| p.composed_parts),
            poses,
            spaces: buffer(self.ports.spaces),
            instance_count_words: count,
            stream,
            tree: tree.filter(|_| scene_rows != 0),
            materials,
        });
        Ok(())
    }

    /// The scene's rows and the published ones, one after the other, where the
    /// frame has both.
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if let (Some(inputs), Some(merges)) = (&self.snapshot, &self.merges) {
            let mut rec = ctx.graphics_cmds();
            let mut at = 0;
            for rows in merges {
                let bytes = u64::from(instance_rows(rows)) * INSTANCE_BYTES;
                rec.copy_buffer_to_buffer(rows, 0, &inputs.instances, at, bytes);
                at += bytes;
            }
        }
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
        // What `VgInputs` asks of any run, not whether this one published its inputs: the portals'
        // and the sets' runs, after this pass, request pages too, read back with the next frame's.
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

/// The settings the cull re-reads every frame.
fn cull_settings(runtime: &VgRuntime) -> VgCullDynamic {
    let s = runtime.settings();
    VgCullDynamic {
        tau: DisplayPixels(runtime.drawn_tau_px()),
        prefetch_factor: s.prefetch_factor,
        mode: s.mode,
        two_phase_occlusion: s.two_phase_occlusion,
        fit_surface_bins: s.fit_surface_bins,
        crowded_error: s.crowded_error,
        ask_in_view: s.ask_in_view,
        sw_edge_px: s.sw_edge_px,
        sw_edge_masked_px: s.sw_edge_masked_px,
        level_hysteresis: s.level_hysteresis,
        level_fade_band: s.level_fade_band,
        max_visible_clusters: s.max_visible_clusters,
        report: false,
        scope: Default::default(),
    }
}

/// The clusters one bin of a run holds before any is dropped, at the least, under `settings`; 0 while
/// virtual geometry is off. The cull grows a bin to a quarter of `max_visible_clusters` rounded up to a
/// power of two, and never past [`helio_pass_vg_cull::MAX_BIN_CAPACITY`]: this leaves the rounding out,
/// so it is never more than the cull allows.
pub fn run_cluster_capacity(settings: &helio_vg_stream::VgRuntimeSettings) -> u32 {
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
///
/// `offers` are the owners' that publish instances into the run
/// ([`helio_mesh_api::VgRunOffers`]), on the frame's own view: their gates are
/// told when the run's long pipelines landed, and the offers what a bin holds.
pub fn add_virtual_geometry_passes(
    graph: &mut RenderGraph,
    device: &Arc<wgpu::Device>,
    settings: &helio_vg_stream::VgSettings,
    view: helio_core::ViewDescription,
    impostors: helio_mesh_api::ImpostorSwitch,
    offers: Option<&helio_mesh_api::VgRunOffers>,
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

    let offers = offers.filter(|_| view.is_primary());
    if let Some(offers) = offers {
        // An owner keeps its instances under what one bin of the run holds.
        let runtime = runtime.clone();
        offers.set_cluster_capacity(move || run_cluster_capacity(&runtime.settings()));
    }
    let gates = offers.map(|offers| offers.gates()).unwrap_or_default();
    add_run(
        graph,
        device,
        runtime,
        view,
        &VgRun::DIRECT,
        None,
        &gates,
        impostors,
        shade,
        None,
    );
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
        view,
        &VgRun::SECONDARY,
        Some(gate),
        &[],
        // Impostors draw no portal occurrences: those stay clusters.
        Default::default(),
        shade,
        None,
    );
    true
}

/// Adds the run of the mesh instance sets ([`VgRun::SETS`]) for the producer that offered `sets`: its
/// `late` pass, which lists what the last frame's depth hid, goes between the run's halves. `fades`: some
/// set dissolves over a distance. Returns whether it was added (as [`add_virtual_geometry_passes`]).
#[expect(clippy::too_many_arguments)] // As `add_run`.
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
    let gate = sets.gate.clone();
    // The producer draws its sets classic until the run's pipelines land: it reads the gate.
    let owners = [gate.clone()];
    add_run(
        build,
        device,
        runtime,
        view,
        &VgRun::SETS,
        Some(gate),
        &owners,
        Default::default(),
        shade,
        Some(between),
    );
    true
}

/// Adds the run of the mesh objects drawn as composed plants
/// ([`helio_mesh_api::VG_PLANTS`]), with the pass that expands them. Returns whether it was added (as
/// [`add_virtual_geometry_passes`]).
pub fn add_plant_virtual_geometry_passes(
    graph: &mut RenderGraph,
    device: &Arc<wgpu::Device>,
    settings: &helio_vg_stream::VgSettings,
    view: helio_core::ViewDescription,
    plants: &helio_mesh_api::MeshPlantRun,
    shade: &VgShadeSources,
) -> bool {
    let Some(runtime) = settings.runtime.and_then(VgRuntime::from_handle_id) else {
        return false;
    };
    if !virtual_geometry_supported(device) {
        return false;
    }
    let gate = plants.gate();
    graph.add_pass(Box::new(VgPlantInstancesPass::new(device, plants.clone())));
    // The objects draw classic until the run's pipelines land: the host reads the gate.
    let owners = [gate.clone()];
    add_run(
        graph,
        device,
        runtime,
        view,
        &helio_mesh_api::VG_PLANTS,
        Some(gate),
        &owners,
        Default::default(),
        shade,
        None,
    );
    plants.set_built();
    true
}

/// What the producer of [`VgRun::SETS`] has the run built with.
struct Between<'a> {
    sets: &'a helio_mesh_api::MeshSetRun,
    late: Box<dyn RenderPass>,
    fades: bool,
}

/// The passes of `run`: the frame's own run streams (on the frame's view). A
/// run over instances a pass publishes ([`VgRun::registry`]) is drawn after it,
/// against the depth it is drawn over, and is scheduled only while `gate` is
/// open; one drawn through portal chains ([`VgRun::chained`]) culls one exact
/// phase and clips every pixel to its chain, any other culls against itself
/// too. `owners` are told when the run's pipelines landed.
#[expect(clippy::too_many_arguments)] // One caller a run; each argument is the run's.
fn add_run(
    graph: &mut dyn PassSink,
    device: &Arc<wgpu::Device>,
    runtime: VgRuntime,
    view: helio_core::ViewDescription,
    run: &'static VgRun,
    gate: Option<VgRunGate>,
    owners: &[VgRunGate],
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
    // The sets cull against themselves as well as against the depth they are drawn over; the
    // portal run keeps its one exact phase.
    let two_pass = registry && !chained;
    let cull_config = VgCullConfig {
        sw_masked: !raster.shared.uses_tile_fallback(),
        current_hiz: run.builds_hiz_early,
        two_pass_over_current_hiz: two_pass,
        impostor_switch: impostors,
        ..VgCullConfig::default()
    };
    let (cull_early, cull_late) =
        VgCullEarlyPass::pair_sharing(device, cull_config, run, &shade_sources.cull);
    let plants = run.published().is_some() && view.is_primary();
    // `clade.cull` is every composed instance's.
    let composed = plants || helio_mesh_api::vg_run_composed_parts(run).is_some();
    // The report counts composed plants and `clade.cull` is theirs: the run that draws the
    // owners' instances has both.
    let mut cull_early = cull_early.with_settings_source(Arc::new(move || {
        let common = cull_settings(&source_runtime);
        if !composed {
            return common;
        }
        VgCullDynamic {
            report: plants && source_runtime.report_requested(),
            scope: source_runtime.settings().foliage_cull,
            ..common
        }
    }));
    if plants {
        let sink_runtime = runtime.clone();
        cull_early = cull_early.with_fallback_sink(Arc::new(move |fell_back| {
            sink_runtime.set_foliage_cull_fell_back(fell_back)
        }));
        let sink_runtime = runtime.clone();
        cull_early = cull_early
            .with_report_sink(Arc::new(move |report| sink_runtime.publish_report(report)));
    }

    // The pyramid passes of a gated run drop out while the cull tests no depth.
    let tests_depth = cull_early.tests_depth();
    if let Some(between) = &between {
        between.sets.set_built(tests_depth.clone());
    }

    let streams = !registry && view.is_primary();
    if streams {
        graph.add(Box::new(VgStreamBeginPass::new(runtime.clone())));
    }
    let inputs = VgInputsPass::new(
        device,
        runtime.clone(),
        raster_shared,
        run,
        plants,
        gate.clone(),
    );
    let tau_runtime = runtime.clone();
    let shade = VgShadePass::for_run(device, run, shade_sources)
        .with_tau_source(Arc::new(move || DisplayPixels(tau_runtime.drawn_tau_px())))
        .with_impostor_switch(impostors);
    // The run's long pipelines compile on workers. An owner draws its instances
    // classic until they land; the scene's first draw waits for what is left.
    for owner in owners {
        owner.watch(shade.pipelines_probe());
        owner.watch(raster.shared.masked_probe());
    }
    match gate {
        None => {
            // From the request on: an asset is resident some frames later, and drawn the frame it is.
            let idle_runtime = runtime.clone();
            let idle: helio_vg_format::VgIdle = Arc::new(move || {
                idle_runtime.settings().mode == VgMode::Off || !idle_runtime.any_asset()
            });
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
            graph.add(Box::new(shade.with_idle(idle)));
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
                graph.add(Box::new(
                    raster
                        .hiz_late
                        .with_gate(gate.clone())
                        .while_wanted(tests_depth),
                ));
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
mod plant_instances;
mod portal_instances;
mod shadow_casters;
pub use feature::VgFeature;
pub use plant_instances::VgPlantInstancesPass;
pub use portal_instances::VgPortalInstancesPass;
pub use shadow_casters::VgShadowCasters;

/// `config` building the virtual-geometry passes for `runtime` (when the
/// device supports them). `VG_DEBUG_VIEW` selects a virtual-geometry debug
/// view at creation (tests, headless captures); an explicit `debug_mode` is
/// left alone.
pub fn with_virtual_geometry(
    mut config: helio::RendererConfig,
    runtime: &helio_vg_stream::VgRuntime,
) -> helio::RendererConfig {
    let settings = helio_vg_stream::VgSettings::for_runtime(runtime);
    config.features.insert(settings);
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
        assert_eq!(
            run_cluster_capacity(&defaults),
            helio_pass_vg_cull::MAX_BIN_CAPACITY
        );
        for max_visible_clusters in [0, 64, 1000, 100_000, 3_000_001, 4_194_304, u32::MAX] {
            let told = run_cluster_capacity(&VgRuntimeSettings {
                max_visible_clusters,
                ..defaults
            });
            let ceiling = (u64::from(max_visible_clusters / 4)
                .max(16)
                .next_power_of_two())
            .min(u64::from(helio_pass_vg_cull::MAX_BIN_CAPACITY));
            assert!(
                u64::from(told) <= ceiling,
                "{max_visible_clusters}: told {told}, a bin holds {ceiling}"
            );
        }
        assert_eq!(
            run_cluster_capacity(&VgRuntimeSettings {
                mode: VgMode::Off,
                ..defaults
            }),
            0
        );
    }
}
