//! The meshes as a ground foliage grows on (`helio_foliage_api::ground`).
//!
//! A level whose terrain is a mesh marks it `foliage_ground` (the static
//! mesh component's property, `helio_mesh_api::RAY_INSTANCE_GROUND` on its
//! traced rows). The meshes then offer foliage placement a ground
//! ([`helio_foliage_api::OfferedGrounds`]) answered here: each of
//! placement's queries (a segment down a tile's up through a candidate) is
//! one ray query against the frame's TLAS that confirms ground rows alone,
//! so a blade lands on the terrain under a tree and never on its crown or a
//! rock. The answer is the distance, the mesh's smooth normal turned up,
//! ground id 0 and no colour (a blade keeps its type's).
//!
//! - **Where it tiles**: world XZ under +Y, the built-in plane's chart
//!   ([`helio_foliage_api::PlaneGround`]); a query starts over the eye's
//!   height, so a hill or a valley near the eye is reached.
//! - **When it is the ground**: while the traced scene holds ground rows
//!   ([`helio_mesh_api::RAY_GROUND_ROWS`], read each frame). Without them,
//!   and on a device without ray queries (never offered), placement grows
//!   on its built-in ground.
//! - **When it changes**: the traced scene lists where ground meshes came,
//!   went, moved or were reshaped ([`helio_mesh_api::RAY_GROUND_CHANGES`]),
//!   and placement places the tiles under those boxes again
//!   ([`GroundLink::push_changes`]).
//! - **Cost**: one dispatch over placement's queries of the frame (tiles
//!   streaming in; none at rest), one ray each over a few metres; nothing
//!   when no batch is asked.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::DVec3;
use helio_core::gpu_cache::BindGroupSlot;
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::render_environment::ENVIRONMENT;
use helio_core::{
    PassContext, PortReads, PrepareContext, RenderEnvironment, RenderPass, Result as HelioResult,
};
use helio_foliage_api::{GroundChart, GroundGeometry, GroundLink, TileFrame};
use helio_mesh_api::RayGroundChanges;

use crate::{storage, MeshRayScene};

/// Placement's exchange as an answering dispatch binds it
/// (`helio_foliage_api::GROUND_QUERIES`, `GROUND_HITS`, `GROUND_ARGS`).
#[derive(Clone, Copy)]
pub struct GroundBindings<'a> {
    pub queries: &'a wgpu::Buffer,
    pub hits: &'a wgpu::Buffer,
    /// `GpuGroundArgs`: the dispatch's workgroups, then the query count.
    pub args: &'a wgpu::Buffer,
}

/// The meshes' ground: the plane's chart, present while the traced scene
/// holds ground rows.
#[derive(Default)]
pub struct MeshGround {
    present: AtomicBool,
}

impl MeshGround {
    /// Whether the traced scene holds ground rows (the frame's
    /// [`helio_mesh_api::RAY_GROUND_ROWS`]).
    pub fn set_present(&self, present: bool) {
        self.present.store(present, Ordering::Relaxed);
    }
}

impl GroundGeometry for MeshGround {
    fn chart(&self, eye: DVec3) -> Option<GroundChart> {
        Some(GroundChart {
            id: 0,
            eye: [eye.x, eye.z],
        })
    }
    fn tile_frame(&self, _chart: u64, coord: [i32; 2], span: u32) -> Option<TileFrame> {
        Some(TileFrame::flat(coord, span))
    }
    fn locate(&self, _chart: u64, p: DVec3) -> Option<[f64; 2]> {
        Some([p.x, p.z])
    }
    fn present(&self) -> bool {
        self.present.load(Ordering::Relaxed)
    }
}

/// Hands the traced scene's ground changes to placement. What placement has
/// not taken (it grows on another ground) stays as bounded as `changes` is.
fn forward_changes(changes: &RayGroundChanges, link: &GroundLink) {
    let new = changes.take();
    if new.is_empty() {
        return;
    }
    let bounded = RayGroundChanges::default();
    for change in link.take_changes().into_iter().chain(new) {
        bounded.push(change);
    }
    link.push_changes(bounded.take());
}

/// `mesh_ground.wgsl`.
pub fn ground_shader_source() -> &'static str {
    include_str!("../shaders/mesh_ground.wgsl")
}

/// What `mesh_ground.wgsl` resolves.
pub const GROUND_SNIPPETS: [helio_core::shader::ShaderSnippet; 6] = [
    helio_frame_api::rays::stream::SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    helio_mesh_api::RAY_SURFACE_SNIPPET,
    helio_mesh_api::RAY_GROUND_SNIPPET,
    helio_foliage_api::GROUND_SNIPPET,
];

/// The ports of [`MeshGroundPass`]: placement's exchange, the traced scene's
/// rows (published with the TLAS) and the mesh pools.
#[derive(Clone, Copy)]
pub struct MeshGroundPorts {
    queries: Port<Buffer>,
    hits: Port<Buffer>,
    args: Port<Buffer>,
    environment: Opt<Value<RenderEnvironment>>,
    ground_rows: Opt<Value<u32>>,
    ground_changes: Opt<Value<RayGroundChanges>>,
    instances: Opt<Buffer>,
    proxy_vertices: Opt<Buffer>,
    proxy_indices: Opt<Buffer>,
    skinned_vertices: Opt<Buffer>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
}

impl Ports for MeshGroundPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            queries: io.read("ground_queries", helio_foliage_api::GROUND_QUERIES),
            hits: io.modify(
                "ground_hits",
                helio_foliage_api::GROUND_HITS,
                Access::StorageReadWrite,
            ),
            args: io.read("ground_args", helio_foliage_api::GROUND_ARGS),
            environment: io.host_maybe("environment", ENVIRONMENT),
            ground_rows: io.payload(helio_mesh_api::RAY_GROUND_ROWS),
            ground_changes: io.payload(helio_mesh_api::RAY_GROUND_CHANGES),
            instances: io.host_maybe("ray_instances", helio_mesh_api::RAY_INSTANCES),
            proxy_vertices: io.host_maybe("ray_proxy_vertices", helio_mesh_api::RAY_PROXY_VERTICES),
            proxy_indices: io.host_maybe("ray_proxy_indices", helio_mesh_api::RAY_PROXY_INDICES),
            skinned_vertices: io
                .host_maybe("ray_skinned_vertices", helio_mesh_api::RAY_SKINNED_VERTICES),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
        }
    }
}

/// The meshes' answer to foliage placement's ground queries.
pub struct MeshGroundPass {
    decls: Vec<PortDecl>,
    ports: MeshGroundPorts,
    ground: Arc<MeshGround>,
    link: Arc<GroundLink>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// No proxy pool or skin cache: a binding for each.
    empty: wgpu::Buffer,
    inputs: BindGroupSlot,
    /// What the last asked batch met (`RenderPass::diagnostics`), logged
    /// when it changes.
    state: &'static str,
    /// Where the queries answered and the ground rows are counted
    /// (`helio_mesh_api::stats::GROUND_*`); none in a test.
    stats: Option<helio_core::stats::FrameStats>,
}

impl MeshGroundPass {
    /// `None` on a device without ray queries ([`crate::mesh_rays_supported`]).
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        if !crate::mesh_rays_supported(device) {
            return None;
        }
        let ground = Arc::new(MeshGround::default());
        let link = Arc::new(GroundLink::answered_elsewhere(Box::new(ground.clone())));
        let mut entries = vec![storage(0, true), storage(1, false), storage(2, true)];
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        });
        entries.extend((4..=9).map(|binding| storage(binding, true)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mesh ground"),
            entries: &entries,
        });
        let module = helio_core::shader::module_with(
            device,
            "Mesh ground",
            ground_shader_source(),
            &GROUND_SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Mesh ground"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("mesh_ground"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("mesh_ground"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let empty = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh ground empty"),
            size: 48,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (decls, ports) = MeshGroundPorts::declared(Vec::new());
        Some(Self {
            decls,
            ports,
            ground,
            link,
            layout,
            pipeline,
            empty,
            inputs: Default::default(),
            state: "not run yet",
            stats: None,
        })
    }

    /// Records the answer to the queries `ground` holds (an indirect
    /// dispatch over its args) against the meshes of `scene`.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        ground: GroundBindings<'_>,
        scene: MeshRayScene<'_>,
    ) {
        let (proxy_vertices, proxy_indices) = scene.proxies.unwrap_or((&self.empty, &self.empty));
        let buffers = [
            ground.queries,
            ground.hits,
            ground.args,
            scene.instances,
            scene.vertices,
            scene.indices,
            proxy_vertices,
            proxy_indices,
            scene.skinned.unwrap_or(&self.empty),
        ];
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = [0, 1, 2, 4, 5, 6, 7, 8, 9]
            .into_iter()
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: helio_mesh_api::bindable(device, buffer),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::AccelerationStructure(scene.tlas),
        });
        let group = self.inputs.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh ground"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh ground"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups_indirect(ground.args, 0);
    }

    fn note(&mut self, state: &'static str) {
        if state != self.state {
            log::debug!("MeshGround: {state}");
            self.state = state;
        }
    }

    /// Count what it answers into `stats`.
    pub fn with_stats(mut self, stats: &helio_core::stats::FrameStats) -> Self {
        self.stats = Some(stats.clone());
        self
    }

    /// The link offered to placement ([`helio_foliage_api::OfferedGrounds`]).
    pub fn link(&self) -> Arc<GroundLink> {
        self.link.clone()
    }
}

impl RenderPass for MeshGroundPass {
    fn name(&self) -> &'static str {
        "MeshGround"
    }

    /// A member while the scene has foliage types: only their placement asks for a ground, and
    /// without them its queries are not published.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(helio_foliage_api::FOLIAGE_TYPES.name())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn diagnostics(&self) -> Option<String> {
        Some(format!("MeshGround: {}", self.state))
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = ctx.ports.try_value(self.ports.ground_rows);
        let rows = rows.map_or(0, |rows| *rows);
        self.ground.set_present(rows > 0);
        if let Some(changes) = ctx.ports.try_value(self.ports.ground_changes) {
            forward_changes(&changes, &self.link);
        }
        if let Some(stats) = &self.stats {
            stats.add_named(helio_mesh_api::stats::GROUND_ROWS, u64::from(rows));
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(question) = self.link.take_question() else {
            self.note("no batch asked");
            return Ok(());
        };
        let ports = self.ports;
        if !(ctx.written(ports.queries) && ctx.written(ports.args)) {
            self.note("placement's exchange is not published");
            return Ok(());
        }
        let queries = ctx.buffer(ports.queries);
        let hits = ctx.buffer(ports.hits);
        let args = ctx.buffer(ports.args);
        let environment = ctx.try_value(ports.environment);
        let tlas = environment.as_ref().and_then(|e| e.tlas.as_ref());
        let instances = ctx.try_buffer(ports.instances);
        let vertices = ctx.rows(ports.vertices);
        let indices = ctx.rows(ports.indices);
        // An unanswered batch is asked again: without the traced scene there
        // is no ground to give.
        let (Some(tlas), Some(instances), Some(vertices), Some(indices)) = (
            tlas,
            instances.as_ref(),
            vertices.as_ref(),
            indices.as_ref(),
        ) else {
            self.note(match (tlas.is_some(), instances.is_some()) {
                (false, _) => "no TLAS this frame",
                (true, false) => "no traced rows this frame",
                _ => "no mesh pools this frame",
            });
            return Ok(());
        };
        let proxies = ctx
            .try_buffer(ports.proxy_vertices)
            .zip(ctx.try_buffer(ports.proxy_indices));
        let skinned = ctx.try_buffer(ports.skinned_vertices);
        let scene = MeshRayScene {
            tlas,
            instances,
            space_groups: None,
            vertices: &vertices.buffer,
            indices: &indices.buffer,
            proxies: proxies.as_ref().map(|(v, i)| (v, i)),
            skinned: skinned.as_ref(),
        };
        let mut cmds = ctx.graphics_cmds();
        self.record(
            ctx.device,
            &mut cmds,
            GroundBindings {
                queries: &queries,
                hits: &hits,
                args: &args,
            },
            scene,
        );
        self.link.answer(question.batch);
        self.note("answering");
        if let Some(stats) = &self.stats {
            let queries: u64 = question.tiles.iter().map(|t| u64::from(t.count)).sum();
            stats.add_named(helio_mesh_api::stats::GROUND_QUERIES, queries);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_validates() {
        let text = helio_core::shader::resolve_with(ground_shader_source(), &GROUND_SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        assert!(module.entry_points.iter().any(|e| e.name == "mesh_ground"));
    }

    #[test]
    fn the_ground_tiles_world_xz_and_follows_the_rows() {
        let ground = MeshGround::default();
        assert!(!ground.present(), "no ground rows: placement keeps its own");
        ground.set_present(true);
        assert!(ground.present());
        let chart = ground.chart(DVec3::new(3.0, 7.0, -5.0)).unwrap();
        assert_eq!(chart.eye, [3.0, -5.0]);
        assert_eq!(
            ground.tile_frame(chart.id, [1, 2], 1),
            Some(TileFrame::flat([1, 2], 1))
        );
        assert_eq!(
            ground.locate(0, DVec3::new(1.0, 2.0, 3.0)),
            Some([1.0, 3.0])
        );
    }

    #[test]
    fn ground_changes_reach_placement_and_stay_bounded() {
        let changes = RayGroundChanges::default();
        let link = GroundLink::answered_elsewhere(Box::new(MeshGround::default()));
        let at = |x: f64| [DVec3::splat(x), DVec3::splat(x + 1.0)];
        changes.push(at(3.0));
        forward_changes(&changes, &link);
        assert_eq!(link.take_changes(), [at(3.0)]);
        assert!(changes.take().is_empty(), "taken once");

        // Placement not taking them (it grows on another ground).
        for x in 0..1000 {
            changes.push(at(f64::from(x)));
            forward_changes(&changes, &link);
        }
        let held = link.take_changes();
        assert!(held.len() <= helio_mesh_api::RAY_GROUND_CHANGE_BOXES);
        let covered = |p: f64| held.iter().any(|[lo, hi]| lo.x <= p && p <= hi.x);
        assert!(covered(0.5) && covered(999.5), "nothing is lost: {held:?}");
    }

    /// The shader's normal packing is the api's (`pack_octahedral`), checked
    /// on the CPU transcription of its fold.
    #[test]
    fn the_normal_packing_matches_the_api() {
        fn wgsl_pack(n: glam::Vec3) -> u32 {
            let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-20);
            let mut p = glam::Vec2::new(n.x, n.y);
            if n.z < 0.0 {
                let sign = glam::Vec2::new(
                    if p.x >= 0.0 { 1.0 } else { -1.0 },
                    if p.y >= 0.0 { 1.0 } else { -1.0 },
                );
                p = (glam::Vec2::ONE - glam::Vec2::new(p.y.abs(), p.x.abs())) * sign;
            }
            let s = |x: f32| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i32 as u32) & 0xffff;
            s(p.x) | (s(p.y) << 16)
        }
        for n in [
            glam::Vec3::Y,
            glam::Vec3::new(0.3, 0.9, -0.2).normalize(),
            glam::Vec3::new(-0.5, 0.7, -0.6).normalize(),
            glam::Vec3::new(0.1, 0.99, 0.05).normalize(),
        ] {
            assert_eq!(wgsl_pack(n), helio_foliage_api::pack_octahedral(n), "{n}");
        }
    }
}
