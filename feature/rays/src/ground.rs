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
//! - **Cost**: one dispatch over placement's queries of the frame (tiles
//!   streaming in; none at rest), one ray each over a few metres; nothing
//!   when no batch is asked.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::DVec3;
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_foliage_api::{GroundChart, GroundGeometry, GroundLink, TileFrame};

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

/// Group 0's inputs, by identity: queries, hits, args, instances,
/// vertices, indices, proxy vertices, proxy indices, skinned vertices; the
/// TLAS.
struct Inputs {
    buffers: [wgpu::Buffer; 9],
    tlas: wgpu::Tlas,
}

/// The meshes' answer to foliage placement's ground queries.
pub struct MeshGroundPass {
    ground: Arc<MeshGround>,
    link: Arc<GroundLink>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// No proxy pool or skin cache: a binding for each.
    empty: wgpu::Buffer,
    inputs: Option<(Inputs, wgpu::BindGroup)>,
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
        Some(Self {
            ground,
            link,
            layout,
            pipeline,
            empty,
            inputs: None,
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
        let same = self.inputs.as_ref().is_some_and(|(inputs, _)| {
            inputs.tlas == *scene.tlas && inputs.buffers.iter().zip(&buffers).all(|(a, b)| a == *b)
        });
        if !same {
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = [0, 1, 2, 4, 5, 6, 7, 8, 9]
                .into_iter()
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::AccelerationStructure(scene.tlas),
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Mesh ground"),
                layout: &self.layout,
                entries: &entries,
            });
            let inputs = Inputs {
                buffers: buffers.map(Clone::clone),
                tlas: scene.tlas.clone(),
            };
            self.inputs = Some((inputs, group));
        }
        let Some((_, group)) = &self.inputs else {
            return;
        };
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh ground"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(group), &[]);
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

    fn reads(&self) -> &'static [&'static str] {
        &[helio_core::resource_keys::RENDER_ENVIRONMENT]
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        // Placement's exchange: absent while foliage is not drawn.
        builder.read_optional(helio_foliage_api::GROUND_QUERIES);
        builder.read_optional(helio_foliage_api::GROUND_HITS);
        builder.read_optional(helio_foliage_api::GROUND_ARGS);
        // The traced scene's rows, published with the TLAS (none until it is
        // built, or without ray tracing).
        builder.read_optional(helio_mesh_api::RAY_INSTANCES);
        builder.read_optional(helio_mesh_api::RAY_PROXY_VERTICES);
        builder.read_optional(helio_mesh_api::RAY_PROXY_INDICES);
        builder.read_optional(helio_mesh_api::RAY_SKINNED_VERTICES);
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mesh_api::MESH_INDICES.name(),
        ];
        LIST
    }

    fn diagnostics(&self) -> Option<String> {
        Some(format!("MeshGround: {}", self.state))
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = ctx.scene_buffers.payload(&helio_mesh_api::RAY_GROUND_ROWS);
        let rows = rows.map_or(0, |rows| *rows);
        self.ground.set_present(rows > 0);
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
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let exchange = (
            binding(helio_foliage_api::GROUND_QUERIES),
            binding(helio_foliage_api::GROUND_HITS),
            binding(helio_foliage_api::GROUND_ARGS),
        );
        let (Some(queries), Some(hits), Some(args)) = exchange else {
            self.note("placement's exchange is not published");
            return Ok(());
        };
        let tlas = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment())
            .and_then(|environment| environment.tlas);
        let instances = ctx
            .registry
            .get::<&wgpu::Buffer>(ResourceKey::new(helio_mesh_api::RAY_INSTANCES));
        let pool = |key: helio_core::BufferKey| ctx.scene_buffers.get(key).map(|h| &h.buffer);
        let vertices = pool(helio_mesh_api::MESH_VERTICES.key());
        let indices = pool(helio_mesh_api::MESH_INDICES.key());
        // An unanswered batch is asked again: without the traced scene there
        // is no ground to give.
        let (Some(tlas), Some(instances), Some(vertices), Some(indices)) =
            (tlas, instances, vertices, indices)
        else {
            self.note(match (tlas.is_some(), instances.is_some()) {
                (false, _) => "no TLAS this frame",
                (true, false) => "no traced rows this frame",
                _ => "no mesh pools this frame",
            });
            return Ok(());
        };
        let optional =
            |name: &'static str| ctx.registry.get::<&wgpu::Buffer>(ResourceKey::new(name));
        let scene = MeshRayScene {
            tlas,
            instances,
            space_groups: None,
            vertices,
            indices,
            proxies: optional(helio_mesh_api::RAY_PROXY_VERTICES)
                .zip(optional(helio_mesh_api::RAY_PROXY_INDICES)),
            skinned: optional(helio_mesh_api::RAY_SKINNED_VERTICES),
        };
        let mut cmds = ctx.graphics_cmds();
        self.record(
            ctx.device,
            &mut cmds,
            GroundBindings {
                queries,
                hits,
                args,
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
