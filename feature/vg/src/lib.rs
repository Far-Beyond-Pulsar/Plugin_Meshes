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

use helio_core::graph::ResourceBuilder;
use helio_core::{
    BufferKey, PassContext, PrepareContext, RenderGraph, RenderPass, ResourceKey,
    Result as HelioResult,
};
use helio_pass_vg_bvh::{keys as bvh_keys, VgBvhPass};
use helio_pass_vg_cull::{
    VgCullConfig, VgCullDemand, VgCullDynamic, VgCullEarlyPass, VgCullInputs, KEY_CULL,
};
use helio_pass_vg_raster::{
    VgHizPass, VgHizSource, VgRasterConfig, VgRasterPasses, VgRasterShared, KEY_RASTER,
};
use helio_pass_vg_shade::{VgShadePass, VgShadeSources};
use helio_vg_format::{VgInstanceSource, VgMode, VgPublished, VgRun, VgRunGate};
use helio_vg_stream::{VgRuntime, VgStreamBuffers};

/// Ordering marker written by [`VgStreamBeginPass`].
pub const KEY_STREAM: &str = "vg_stream";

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

fn lock_free_stream<'a>(buffers: &'a StreamSnapshot) -> VgStreamBuffers<'a> {
    VgStreamBuffers {
        page_pool: &buffers.stream[0],
        residency: &buffers.stream[1],
        nodes: &buffers.stream[2],
        group_refs: &buffers.stream[3],
        asset_headers: &buffers.stream[4],
        asset_bases: &buffers.stream[5],
        asset_quant: &buffers.stream[6],
        feedback: &buffers.stream[7],
    }
}

struct StreamSnapshot {
    stream: [wgpu::Buffer; 8],
}

/// Services the store and starts the streaming step before any VG pass
/// records.
pub struct VgStreamBeginPass {
    runtime: VgRuntime,
}

impl RenderPass for VgStreamBeginPass {
    fn name(&self) -> &'static str {
        "VgStream"
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.write_buffer(KEY_STREAM);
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
}

/// An owner's rows this frame ([`VgPublished`]).
struct PublishedRows {
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
    composed_parts: wgpu::Buffer,
    count: wgpu::Buffer,
}

impl PublishedRows {
    fn of(registry: &helio_core::ResourceRegistry<'_>, keys: VgPublished) -> Option<Self> {
        let buffer = |key: &'static str| registry.buffer(ResourceKey::new(key)).cloned();
        Some(Self {
            instances: buffer(keys.instances)?,
            objects: buffer(keys.objects)?,
            composed_parts: buffer(keys.composed_parts)?,
            count: buffer(keys.count)?,
        })
    }
}

fn instance_rows(buffer: &wgpu::Buffer) -> u32 {
    (buffer.size() / INSTANCE_BYTES) as u32
}

struct InputsSnapshot {
    /// What the run reads: the scene's rows (or a registry run's), or the two
    /// sets one after the other ([`VgInputsPass::merged`]).
    instances: wgpu::Buffer,
    /// The scene's rows to copy before the published ones, when there are both.
    scene_instances: Option<wgpu::Buffer>,
    objects: wgpu::Buffer,
    published: Option<PublishedRows>,
    /// The count of the seeded rows, when their producer publishes one.
    count: Option<wgpu::Buffer>,
    /// The first row that is not in the tree.
    first_seeded: u32,
    /// [`VgCullInputs::classic_while_compiling`].
    classic_while_compiling: bool,
    remaps: Option<wgpu::Buffer>,
    stream: StreamSnapshot,
    /// The run's instance BVH (nodes, header, items), if it has one.
    tree: Option<[wgpu::Buffer; 3]>,
    materials: Option<wgpu::Buffer>,
    instance_count: u32,
    demand: VgCullDemand,
}

/// Publishes [`VgCullInputs`] (`vg_cull_inputs`) when virtual geometry has
/// something to draw this frame.
pub struct VgInputsPass {
    runtime: VgRuntime,
    raster: VgRasterShared,
    snapshot: Option<InputsSnapshot>,
    run: &'static VgRun,
    /// The owner's rows the run draws beside the scene's: the frame's own view
    /// only (an owner culls for no other).
    published: Option<VgPublished>,
    /// The scene's rows and the published ones after them, one buffer because a
    /// visible cluster names its instance by one index. Remade when they grow.
    merged: Option<wgpu::Buffer>,
    /// `static_objects` of a frame whose scene has none (published rows only):
    /// one zero row, never read.
    no_objects: wgpu::Buffer,
    gate: Option<helio_vg_format::VgRunGate>,
}

const INSTANCE_BYTES: u64 = std::mem::size_of::<helio_vg_format::GpuVgInstance>() as u64;

impl VgInputsPass {
    /// The buffer of [`Self::merged`] with room for `rows`.
    fn merged_for(&mut self, device: &wgpu::Device, rows: u32) -> wgpu::Buffer {
        let bytes = u64::from(rows) * INSTANCE_BYTES;
        // Exactly the rows bound this frame: the passes read the buffer's length as the row count.
        if self.merged.as_ref().is_none_or(|merged| merged.size() != bytes) {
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

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        // The frame's run services the stream first; a later run reads what
        // it streamed.
        if !self.run.registry() {
            builder.read(KEY_STREAM);
        }
        if let Some(tree) = self.run.tree {
            builder.read(tree.nodes);
            builder.read(tree.header);
            builder.read(tree.items);
        }
        // Absent in a frame whose owner publishes nothing.
        if let Some(p) = self.published {
            for key in [p.instances, p.objects, p.composed_parts, p.count] {
                builder.read_optional(key);
            }
        }
        // A producer that does not count its rows yet publishes none: every row is seeded.
        if let Some((_, _, Some(count))) = self.run.registry_keys() {
            builder.read_optional(count);
        }
        builder.write_buffer(self.run.inputs);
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
        let reg = ctx.registry;
        let published = self.published.and_then(|keys| PublishedRows::of(reg, keys));
        let tree = self.run.tree.and_then(|keys| {
            Some([
                reg.buffer(ResourceKey::new(keys.nodes))?.clone(),
                reg.buffer(ResourceKey::new(keys.header))?.clone(),
                reg.buffer(ResourceKey::new(keys.items))?.clone(),
            ])
        });
        let (instances, objects, remaps) = match self.run.instances {
            VgInstanceSource::Scene { .. } => {
                // The scene's rows are drawn through the tree over them: all of it or none.
                let scene = tree.as_ref().and_then(|_| {
                    Some((
                        ctx.scene_buffers.get(BufferKey::of(bvh_keys::INSTANCES))?.buffer.clone(),
                        ctx.scene_buffers.get(BufferKey::of(bvh_keys::STATIC_OBJECTS))?.buffer.clone(),
                    ))
                });
                match scene {
                    Some((instances, objects)) => (Some(instances), objects, None),
                    None if published.is_some() => (None, self.no_objects.clone(), None),
                    None => {
                        if debug {
                            eprintln!("VgInputs: vg_instances / static_objects not published");
                        }
                        return Ok(());
                    }
                }
            }
            VgInstanceSource::Registry { instances, objects, remaps, .. } => {
                let (Some(instances), Some(objects)) = (
                    reg.buffer(ResourceKey::new(instances)),
                    reg.buffer(ResourceKey::new(objects)),
                ) else {
                    return Ok(());
                };
                // A run drawn where its instances are has no remaps.
                let remaps = match remaps {
                    Some(key) => match reg.buffer(ResourceKey::new(key)) {
                        Some(remaps) => Some(remaps.clone()),
                        None => return Ok(()),
                    },
                    None => None,
                };
                (Some(instances.clone()), objects.clone(), remaps)
            }
        };
        let count = match self.run.registry_keys() {
            Some((_, _, count)) => count.and_then(|key| reg.buffer(ResourceKey::new(key))).cloned(),
            None => published.as_ref().map(|p| p.count.clone()),
        };
        let Some((stream, largest)) = self.runtime.with_store(|store| {
            let b = store.stream_buffers();
            let stream = StreamSnapshot {
                stream: b.as_array().map(|buffer| buffer.clone()),
            };
            (stream, store.largest_asset())
        }) else {
            return Ok(());
        };
        self.raster
            .ensure_targets(ctx.device, ctx.width, ctx.height);
        let scene_rows = instances.as_ref().map_or(0, instance_rows);
        let instance_count = scene_rows + published.as_ref().map_or(0, |p| instance_rows(&p.instances));
        if debug {
            eprintln!("{}: ACTIVE, instance rows {instance_count} ({scene_rows} the scene's)", self.run.names.inputs);
        }
        let rows = match (&instances, &published) {
            (Some(instances), None) => instances.clone(),
            (None, Some(published)) => published.instances.clone(),
            _ => self.merged_for(ctx.device, instance_count),
        };
        // Every row: how many are live is known only to the GPU.
        self.snapshot = Some(InputsSnapshot {
            // Seeded: the published rows after the scene's, and every row of a run with no tree.
            first_seeded: if self.run.tree.is_some() { scene_rows } else { 0 },
            // An instance set's producer draws it classic meanwhile. The scene's own rows are drawn
            // classic too where the project turned the meshes' run off and an owner's keeps it going.
            classic_while_compiling: if self.run.registry() {
                !self.run.chained()
            } else {
                published.is_some() && (scene_rows == 0 || !settings.meshes)
            },
            instance_count,
            demand: VgCullDemand::for_instances(instance_count, largest),
            instances: rows,
            scene_instances: instances.filter(|_| published.is_some()),
            objects,
            published,
            count,
            remaps,
            stream,
            tree: tree.filter(|_| scene_rows != 0),
            materials: ctx
                .scene_buffers
                .get(helio_mats::MATERIALS.key())
                .map(|m| m.buffer.clone()),
        });
        Ok(())
    }

    /// The scene's rows and the published ones, one after the other, where the
    /// frame has both.
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(s) = &self.snapshot else { return Ok(()) };
        if let (Some(scene), Some(published)) = (&s.scene_instances, &s.published) {
            let scene_bytes = u64::from(s.first_seeded) * INSTANCE_BYTES;
            let published_bytes = u64::from(s.instance_count - s.first_seeded) * INSTANCE_BYTES;
            let mut rec = ctx.graphics_cmds();
            rec.copy_buffer_to_buffer(scene, 0, &s.instances, 0, scene_bytes);
            rec.copy_buffer_to_buffer(&published.instances, 0, &s.instances, scene_bytes, published_bytes);
        }
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        let Some(s) = &self.snapshot else { return };
        // SAFETY: the buffers are clones owned by `self`, which the graph keeps
        // alive for longer than the frame registry; they are only replaced in
        // `prepare`, before this frame's publish.
        let inputs: VgCullInputs<'a> = unsafe {
            std::mem::transmute::<VgCullInputs<'_>, VgCullInputs<'a>>(VgCullInputs {
                instances: &s.instances,
                objects: &s.objects,
                stream: lock_free_stream(&s.stream),
                tree: s.tree.as_ref().map(|[nodes, header, items]| {
                    helio_pass_vg_cull::VgCullTree {
                        nodes,
                        header,
                        items,
                    }
                }),
                materials: s.materials.as_ref(),
                instance_count: s.instance_count,
                first_seeded: s.first_seeded,
                demand: s.demand,
                remaps: s.remaps.as_ref(),
                published_objects: s.published.as_ref().map(|p| &p.objects),
                composed_parts: s.published.as_ref().map(|p| &p.composed_parts),
                instance_count_words: s.count.as_ref(),
                classic_while_compiling: s.classic_while_compiling,
            })
        };
        frame.write(
            ResourceKey::new(self.run.inputs),
            inputs,
            self.run.names.inputs,
        );
    }
}

/// Records the page-request readback after the last pass that appends
/// requests, so the next frame's `VgStream` can decode it.
pub struct VgStreamEndPass {
    runtime: VgRuntime,
}

impl RenderPass for VgStreamEndPass {
    fn name(&self) -> &'static str {
        "VgStreamEnd"
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(KEY_CULL);
        builder.read(KEY_RASTER);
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

/// The settings the cull re-reads every frame, for frames rendered at `scale`
/// of the display's resolution.
fn cull_settings(runtime: &VgRuntime, scale: f32) -> VgCullDynamic {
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
        report: false,
        scope: Default::default(),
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
    add_run(graph, device, runtime, settings.render_scale, view, &VgRun::DIRECT, None, &gates, impostors, shade, None);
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
#[allow(clippy::too_many_arguments)] // As `add_run`.
pub fn add_mesh_set_virtual_geometry_passes(
    graph: &mut RenderGraph,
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
    // The producer draws its sets classic until the run's pipelines land: it reads the gate.
    let owners = [gate.clone()];
    add_run(graph, device, runtime, scale, view, &VgRun::SETS, Some(gate), &owners, Default::default(), shade, Some(between));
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
#[allow(clippy::too_many_arguments)] // One caller a run; each argument is the run's.
fn add_run(
    graph: &mut RenderGraph,
    device: &Arc<wgpu::Device>,
    runtime: VgRuntime,
    render_scale: f32,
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
    let (cull_early, cull_late) = VgCullEarlyPass::pair_sharing(device, cull_config, run, &shade_sources.cull);
    let publishes = run.published().filter(|_| view.is_primary());
    let plants = publishes.is_some();
    // The report counts composed plants and `clade.cull` is theirs: the run that draws the
    // owners' instances has both.
    let mut cull_early = cull_early.with_settings_source(Arc::new(move || {
        let common = cull_settings(&source_runtime, render_scale);
        if !plants {
            return common;
        }
        VgCullDynamic {
            report: source_runtime.report_requested(),
            scope: source_runtime.settings().foliage_cull,
            ..common
        }
    }));
    if plants {
        let sink_runtime = runtime.clone();
        cull_early =
            cull_early.with_fallback_sink(Arc::new(move |fell_back| sink_runtime.set_foliage_cull_fell_back(fell_back)));
        let sink_runtime = runtime.clone();
        cull_early = cull_early.with_report_sink(Arc::new(move |report| sink_runtime.publish_report(report)));
    }

    // The pyramid passes of a gated run drop out while the cull tests no depth.
    let tests_depth = cull_early.tests_depth();
    if let Some(between) = &between {
        between.sets.set_built(tests_depth.clone());
    }

    let streams = !registry && view.is_primary();
    if streams {
        graph.add_pass(Box::new(VgStreamBeginPass {
            runtime: runtime.clone(),
        }));
    }
    let inputs = VgInputsPass {
        runtime: runtime.clone(),
        raster: raster_shared,
        snapshot: None,
        run,
        published: publishes,
        merged: None,
        no_objects: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VG No Scene Objects"),
            size: std::mem::size_of::<helio_mesh_api::StaticObjectRow>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        gate: gate.clone(),
    };
    let tau_runtime = runtime.clone();
    let shade = VgShadePass::for_run(device, run, shade_sources)
        .with_tau_source(Arc::new(move || tau_runtime.drawn_tau_px() * render_scale))
        .with_impostor_switch(impostors);
    // The run's long pipelines compile on workers. An owner draws its instances
    // classic until they land; the scene's first draw waits for what is left.
    for owner in owners {
        owner.watch(shade.pipelines_probe());
        owner.watch(raster.shared.masked_probe());
    }
    match gate {
        None => {
            graph.add_pass(Box::new(VgBvhPass::new(device)));
            graph.add_pass(Box::new(inputs));
            graph.add_pass(Box::new(cull_early));
            graph.add_pass(Box::new(raster.early));
            graph.add_pass(Box::new(raster.hiz_late));
            graph.add_pass(Box::new(cull_late));
            graph.add_pass(Box::new(raster.late));
            if streams {
                graph.add_pass(Box::new(VgStreamEndPass { runtime }));
            }
            graph.add_pass(Box::new(shade));
        }
        Some(gate) => {
            // Its instances are what the producer's spatial query found: no
            // tree (the cull seeds each), an exact phase against this frame's
            // depth, and for a two-pass run a Hi-Z of its own phase-0 depth
            // that the late phase retests the deferred work against.
            graph.add_pass(Box::new(inputs));
            if run.builds_hiz_early {
                graph.add_pass(Box::new(
                    VgHizPass::new(device, run, VgHizSource::FrameDepth)
                        .with_gate(gate.clone())
                        .while_wanted(tests_depth.clone()),
                ));
            }
            graph.add_pass(Box::new(cull_early.with_gate(gate.clone())));
            graph.add_pass(Box::new(raster.early.with_gate(gate.clone())));
            if two_pass {
                graph.add_pass(Box::new(raster.hiz_late.with_gate(gate.clone()).while_wanted(tests_depth)));
            }
            if let Some(between) = between {
                graph.add_pass(between.late);
            }
            graph.add_pass(Box::new(cull_late.with_gate(gate.clone())));
            graph.add_pass(Box::new(raster.late.with_gate(gate.clone())));
            graph.add_pass(Box::new(shade.with_gate(gate)));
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
