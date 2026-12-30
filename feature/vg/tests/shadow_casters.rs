//! Virtual geometry in the shadow atlas, against the same meshes drawn whole. One scene goes
//! through the deferred graph twice: with every mesh classic, and with the detailed ones
//! virtualised. The camera sees the ground they cast on and none of them, so both runs place the
//! same shadow faces, and every texel of every face can be held against the other run's:
//!
//! - at a detail nothing is simplified at, a face holds the full mesh's depth: no caster is lost,
//!   and none is drawn a second time (the classic list is counted);
//! - at the default detail the outline moves by no more than the texel the cut promises, which may
//!   uncover a caster less than two texels across, and the surface by no more than that error and
//!   what quantising it adds;
//! - a layer that was drawn before its detail streamed is drawn again when it has;
//! - a redraw spread over several frames casts them once and loses none;
//! - what moves casts into the dynamic layer from its clusters, where it moved to, by its own row or
//!   by the rigid frame that carries it;
//! - composed plants an owner publishes (`ClusterCasterSource`), with nothing of the scene casting
//!   from clusters, put the full mesh's depth into the sun's faces.
mod common;

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mesh_host::{MeshComponent, StaticObjectComponent};
use helio_vg_build::{build_vgeo_observed, BuildOptions, MeshInput};
use helio_vg_format::composed::{ComposedHeader, ComposedPart};
use helio_vg_format::{
    GpuVgInstance, VertexAttr, ATTR_STRIDE, INST_COMPOSED, INST_CONE_CULL, INST_ENABLED,
    INST_PUBLISHED, INST_SHADOW_CASTER,
};
use helio_vg_stream::{VgRuntime, VgRuntimeSettings, VgeoBytes};
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};
use wgpu::util::DeviceExt;

/// A detail nothing is simplified at.
const FINEST: f32 = 4096.0;
/// Rows the scene's object columns hold: enough for every entity of the test.
const ROWS: u32 = 64;

/// A ball with ridges, so its outline and its depth both have detail to lose.
struct Ball {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl Ball {
    fn new(rings: u32, sides: u32) -> Self {
        let at = |i: u32, j: u32| {
            let (a, b) = (
                std::f32::consts::PI * i as f32 / rings as f32,
                std::f32::consts::TAU * j as f32 / sides as f32,
            );
            let out = Vec3::new(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
            out * (1.0 + 0.09 * a.sin() * (9.0 * b).sin() * (7.0 * a).sin())
        };
        let mut ball = Self {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        };
        for i in 0..=rings {
            for j in 0..sides {
                let p = at(i, j);
                ball.positions.push(p.to_array());
                ball.normals.push(p.normalize().to_array());
            }
        }
        let index = |i: u32, j: u32| i * sides + j % sides;
        for i in 0..rings {
            for j in 0..sides {
                let (a, b, c, d) = (
                    index(i, j),
                    index(i + 1, j),
                    index(i, j + 1),
                    index(i + 1, j + 1),
                );
                if i > 0 {
                    ball.indices.extend([a, c, b]);
                }
                if i + 1 < rings {
                    ball.indices.extend([b, c, d]);
                }
            }
        }
        ball
    }

    fn vertices(&self) -> Vec<helio_mesh_api::PackedVertex> {
        self.positions
            .iter()
            .zip(&self.normals)
            .map(|(&p, &n)| {
                helio_mesh_api::PackedVertex::from_components(p, n, [0.0; 2], [1.0, 0.0, 0.0], 1.0)
            })
            .collect()
    }

    fn file(&self) -> Vec<u8> {
        let attributes: Vec<u8> = self
            .normals
            .iter()
            .flat_map(|&normal| {
                VertexAttr {
                    normal,
                    tangent: [1.0, 0.0, 0.0],
                    bitangent_sign: 1.0,
                    uv0: [0.0; 2],
                    uv1: [0.0; 2],
                }
                .encode()
            })
            .collect();
        build_vgeo_observed(
            &MeshInput {
                positions: &self.positions,
                attributes: &attributes,
                attribute_stride: ATTR_STRIDE as usize,
                indices: &self.indices,
                tri_material: &[],
            },
            None,
            &BuildOptions {
                content_id: [7, 0],
                ..Default::default()
            },
            false,
            &mut |_| {},
        )
        .unwrap()
    }
}

fn cube() -> (Vec<helio_mesh_api::PackedVertex>, Vec<u32>) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let n = Vec3::from_array(std::array::from_fn(|k| if k == axis { sign } else { 0.0 }));
            let u = Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 1) % 3)));
            let v = Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 2) % 3)));
            let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
            let base = vertices.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = n + u * a + v * b;
                vertices.push(helio_mesh_api::PackedVertex::from_components(
                    p.to_array(),
                    n.to_array(),
                    [0.0; 2],
                    u.to_array(),
                    1.0,
                ));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    (vertices, indices)
}

/// Where the balls are, over the camera's view. The last one moves.
const BALLS: usize = 5;
fn placed(ball: usize, step: u32) -> Mat4 {
    let (at, size) = [
        (Vec3::new(-6.0, 11.0, -4.0), 1.6),
        (Vec3::new(1.0, 10.0, 0.0), 1.0),
        (Vec3::new(6.0, 12.0, 3.0), 2.2),
        (Vec3::new(0.0, 10.5, 6.0), 0.5),
        (Vec3::new(-3.0 + 0.7 * step as f32, 10.0, 4.0), 0.9),
    ][ball];
    let turn = Quat::from_euler(
        glam::EulerRot::XYZ,
        0.3 * ball as f32,
        1.1 * ball as f32 + 0.2 * step as f32,
        0.2,
    );
    Mat4::from_scale_rotation_translation(Vec3::new(size, size * 1.2, size), turn, at)
}

/// The rigid frame that carries the moving ball: with the ball's row still, the ball is where
/// [`placed`] puts it.
fn carrier(step: u32) -> Mat4 {
    let still =
        Mat4::from_rotation_translation(Quat::from_rotation_y(0.8), Vec3::new(400.0, -30.0, 90.0));
    placed(BALLS - 1, step) * placed(BALLS - 1, 0).inverse() * still
}

/// The rows that virtualise objects, as the meshes' host derives them.
struct Virtualised {
    instances: wgpu::Buffer,
    suppressed: wgpu::Buffer,
}

impl helio_core::SceneDerivation for Virtualised {
    fn name(&self) -> &'static str {
        "TestVirtualised"
    }

    fn derive(
        &mut self,
        _ctx: &helio_core::SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> helio_core::SceneDerivationOutput {
        let handle = |buffer: &wgpu::Buffer, row_bytes| helio_core::BufferHandle {
            buffer: buffer.clone(),
            epoch: 1,
            row_bytes,
            content_generation: 1,
        };
        helio_core::SceneDerivationOutput {
            buffers: vec![
                (
                    helio_mesh_api::VG_INSTANCE_ROWS.key(),
                    handle(&self.instances, 16),
                ),
                (
                    helio_mesh_api::CLASSIC_SUPPRESSED.key(),
                    handle(&self.suppressed, 4),
                ),
            ],
            ..Default::default()
        }
    }
}

/// [`carrier`] as the host hands it to the renderer (slot 1).
fn carrier_space(step: u32) -> helio::CoordinateSpace {
    helio::CoordinateSpace {
        matrix: carrier(step),
        owner: Some(7),
    }
}

/// What a run draws the balls from.
#[derive(Clone, Copy)]
enum Draw<'a> {
    /// The ground alone.
    Ground,
    Whole,
    /// Their file, the detail its clusters are drawn at, and the triangles a frame may redraw of
    /// the static layer.
    Clusters {
        file: &'a [u8],
        detail: f32,
        triangles: Option<u32>,
        /// The moving ball's row is relative to [`carrier`], which moves in its place.
        carried: bool,
    },
    /// Clusters told to cast no shadow.
    Unshadowed {
        file: &'a [u8],
    },
    /// The balls as composed plants an owner publishes: no object of the scene is one of them.
    Composed {
        file: &'a [u8],
        /// How many, and whether they are published anew each frame (to time a face that redraws).
        plants: usize,
        detail: f32,
        redraw: bool,
    },
}

/// An owner's published casters, as the stored foliage offers its Clade plants.
struct Owner {
    casters: helio_mesh_api::PublishedCasters,
    redraw: bool,
    revision: std::sync::atomic::AtomicU64,
}

impl helio_mesh_api::ClusterCasterSource for Owner {
    fn revision(&self) -> u64 {
        use std::sync::atomic::Ordering;
        if self.redraw {
            self.revision.fetch_add(1, Ordering::Relaxed)
        } else {
            self.revision.load(Ordering::Relaxed)
        }
    }

    fn casters(
        &self,
        _frame: &helio_mesh_api::ShadowSourceFrame<'_>,
        _cmds: &mut helio_core::CommandRecorder<'_>,
    ) -> Option<helio_mesh_api::PublishedCasters> {
        Some(self.casters.clone())
    }
}

/// The owner's feature: it offers its casters before any node is built.
struct Publishes(Arc<Owner>);

impl helio_feature_api::Feature for Publishes {
    fn id(&self) -> &'static str {
        "test.published_casters"
    }

    fn register(&self, registrar: &mut helio_feature_api::FeatureRegistrar<'_>) {
        let owner = self.0.clone();
        registrar.prepare(Arc::new(move |env| {
            env.shared(helio_mesh_api::ShadowProxies::default)
                .offer_cluster_source(owner.clone());
        }));
    }
}

struct Side {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: pulsar_scenedb::SceneDb,
    movers: Vec<(pulsar_scenedb::Entity, StaticObjectComponent)>,
    renderer: Renderer,
    runtime: Option<VgRuntime>,
    carried: bool,
    lamp: bool,
    target: wgpu::TextureView,
}

impl Side {
    fn new(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        ball: &Ball,
        draw: Draw<'_>,
    ) -> Self {
        Self::lit(device, queue, ball, draw, true)
    }

    /// `lamp`: with the point light; without it the balls stand still too, for a run that holds
    /// only what casts into the sun's static faces.
    fn lit(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        ball: &Ball,
        draw: Draw<'_>,
        lamp: bool,
    ) -> Self {
        let clusters = match draw {
            Draw::Clusters { file, detail, .. } => Some((file, detail)),
            Draw::Unshadowed { file } => Some((file, 1.0)),
            Draw::Composed { file, detail, .. } => Some((file, detail)),
            _ => None,
        };
        let carried = matches!(draw, Draw::Clusters { carried: true, .. });
        let mut scene = pulsar_scenedb::SceneDb::new();
        let store = SceneGpuStore::new(
            &EngineGpuContext::new(device.clone(), queue.clone()),
            SceneGpuConfig {
                classes: Vec::new(),
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        );
        MeshComponent::register_gpu_columns_growable(&store, 16, device);
        MaterialComponent::register_gpu_columns_growable(&store, 16, device);
        StaticObjectComponent::register_gpu_columns_growable(&store, ROWS, device);
        LightComponent::register_gpu_columns_growable(&store, 16, device);
        scene
            .world
            .attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), queue.clone()));
        let world = &mut scene.world;

        let material = world.spawn();
        let row = MaterialComponent::from(helio_mats::MaterialRow::new(
            [0.7, 0.7, 0.7, 1.0],
            0.8,
            0.0,
            [0.0; 3],
            0.0,
        ));
        world.insert(material, row);
        let mut mesh = |vertices, indices| {
            let entity = world.spawn();
            world.insert(entity, MeshComponent { vertices, indices });
            let mirror = world.gpu_mirror().cloned().unwrap();
            let vertices =
                MeshComponent::vertices_gpu_handle(mirror.store(), entity.index()).unwrap();
            let indices =
                MeshComponent::indices_gpu_handle(mirror.store(), entity.index()).unwrap();
            (entity, vertices.offset, indices.offset, indices.count)
        };
        let (vertices, indices) = cube();
        let ground = mesh(vertices, indices);
        let balls = mesh(ball.vertices(), ball.indices.clone());
        let object = |(mesh, vertex, first, count): (pulsar_scenedb::Entity, u32, u32, u32),
                      at: Mat4,
                      radius: f32,
                      flags| {
            let centre = at.w_axis.truncate();
            let radius = radius
                * at.x_axis
                    .length()
                    .max(at.y_axis.length())
                    .max(at.z_axis.length());
            StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
                mesh.index(),
                mesh.generation().wrapping_add(1),
                material.index(),
                material.generation().wrapping_add(1),
                at,
                centre.extend(radius).to_array(),
                count,
                first,
                vertex as i32,
                row.material_class,
                0,
                flags,
            ))
        };
        let floor = world.spawn();
        let at = Mat4::from_scale_rotation_translation(
            Vec3::new(60.0, 0.5, 60.0),
            Quat::IDENTITY,
            Vec3::NEG_Y * 0.5,
        );
        world.insert(floor, object(ground, at, 3.0f32.sqrt(), 0));
        let mut movers = Vec::new();
        let mut rows = Vec::new();
        for ball in 0..if matches!(draw, Draw::Ground | Draw::Composed { .. }) {
            0
        } else {
            BALLS
        } {
            let moves = lamp && ball + 1 == BALLS;
            let flags = if moves {
                helio_mesh_api::INSTANCE_FLAG_MOVABLE | helio_mesh_api::INSTANCE_FLAG_CASTS_SHADOW
            } else {
                0
            };
            let (at, flags) = if moves && carried {
                (
                    carrier(0).inverse() * placed(ball, 0),
                    helio_mesh_api::set_coordinate_space(flags, 1),
                )
            } else {
                (placed(ball, 0), flags)
            };
            let entity = world.spawn();
            let component = object(balls, at, 1.1, flags);
            world.insert(entity, component);
            if moves {
                movers.push((entity, component));
            }
            rows.push(entity.index());
        }
        let sun = Vec3::new(0.35, -0.85, 0.2).normalize();
        let mut light = |row: helio_light_api::GpuLight| {
            let entity = world.spawn();
            world.insert(
                entity,
                LightComponent::from(helio_light_api::LightRow::from(row)),
            );
        };
        light(helio_light_api::GpuLight {
            direction_outer: [sun.x, sun.y, sun.z, 0.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Directional as u32,
            ..Default::default()
        });
        if lamp {
            light(helio_light_api::GpuLight {
                position_range: [0.5, 3.0, 1.0, 40.0],
                color_intensity: [1.0, 1.0, 1.0, 500.0],
                shadow_index: 0,
                light_type: helio_light_api::LightType::Point as u32,
                ..Default::default()
            });
        }
        world.flush_gpu_mirror(queue);

        let mut config = RendererConfig::new(320, 180, wgpu::TextureFormat::Rgba8Unorm);
        if let Draw::Clusters {
            triangles: Some(triangles),
            ..
        } = draw
        {
            let mut shadows = helio_light_api::ShadowSettings::default();
            shadows.budget.static_triangles_per_frame = triangles;
            config.features.insert(shadows);
        }
        let runtime = clusters.map(|(file, _)| {
            let runtime = VgRuntime::new(VgRuntimeSettings::default());
            runtime.request_asset(7, Arc::new(VgeoBytes::new(file.to_vec()).unwrap()));
            runtime
        });
        if let Some(runtime) = &runtime {
            config = helio_pass_vg::with_virtual_geometry(config, runtime);
        }
        let mut builder = RendererBuilder::new(
            config.clone(),
            scene.world.gpu_mirror().cloned().expect("mirror"),
        );
        let published = match draw {
            Draw::Composed {
                plants,
                detail,
                redraw,
                ..
            } => Some((plants, detail, redraw)),
            _ => None,
        }
        .map(|(plants, detail, redraw)| {
            // The balls' places, and past them a field of them a few metres apart.
            let plant = |i: usize| {
                if plants == BALLS {
                    return placed(i, 0);
                }
                let (x, z) = ((i % 40) as f32, (i / 40) as f32);
                Mat4::from_translation(Vec3::new(x * 2.5 - 50.0, 10.0, z * 2.5 - 40.0))
            };
            let init = |label, contents: &[u8]| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
            };
            let instances: Vec<_> = (0..plants)
                .map(|object_row| GpuVgInstance {
                    asset_slot: 0,
                    flags: INST_ENABLED | INST_PUBLISHED | INST_COMPOSED,
                    lod_error_scale: detail,
                    object_row: object_row as u32,
                })
                .collect();
            // Each plant's object row: its transform, its part rows from 0 (`first_index`), its
            // ranks from 0 (`index_count`).
            let objects: Vec<_> = (0..plants)
                .map(|ball| {
                    let at = plant(ball);
                    let radius = 1.1
                        * at.x_axis
                            .length()
                            .max(at.y_axis.length())
                            .max(at.z_axis.length());
                    helio_mesh_api::StaticObjectRow::new(
                        0,
                        0,
                        material.index(),
                        material.generation().wrapping_add(1),
                        at,
                        at.w_axis.truncate().extend(radius).to_array(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                })
                .collect();
            // One solid part, which no rule thins: the whole ball, placed by the plant's row.
            let header = ComposedHeader {
                tuning: [1.0, 1.0, 4.0, 1000.0, 0.0, 0.0, 1.0, 0.0],
                frame: 0,
                flags: 0,
                forced_level: 0,
                highlight: 0,
            };
            let part = ComposedPart {
                radius: 1.2,
                level_widen: 1.0,
                ..Default::default()
            };
            let mut parts = bytemuck::bytes_of(&header).to_vec();
            parts.extend_from_slice(bytemuck::bytes_of(&part));
            Owner {
                casters: helio_mesh_api::PublishedCasters {
                    instances: init("test published", bytemuck::cast_slice(&instances)),
                    objects: init("test published objects", bytemuck::cast_slice(&objects)),
                    composed_parts: init("test published parts", &parts),
                },
                redraw,
                revision: 1.into(),
            }
        });
        if let Some((_, detail)) = clusters.filter(|_| published.is_none()) {
            let init = |label, contents: &[u8]| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
            };
            let casts = if matches!(draw, Draw::Clusters { .. }) {
                INST_SHADOW_CASTER
            } else {
                0
            };
            let flags = INST_ENABLED | INST_CONE_CULL | casts;
            let instances: Vec<_> = rows
                .iter()
                .map(|&object_row| GpuVgInstance {
                    asset_slot: 0,
                    flags,
                    lod_error_scale: detail,
                    object_row,
                })
                .collect();
            let mut suppressed = [0u32; ROWS as usize];
            for &row in &rows {
                suppressed[row as usize] = helio_mesh_api::REPRESENTATION_SUPPRESSED;
            }
            builder = builder.with_scene_derivation(Box::new(Virtualised {
                instances: init("test instances", bytemuck::cast_slice(&instances)),
                suppressed: init("test suppressed", bytemuck::cast_slice(&suppressed)),
            }));
        }
        let mut features = helio_feature_api::FeatureSet::new();
        if let Some(casters) = published {
            features = features.with(Publishes(Arc::new(casters)));
        }
        let mut renderer = builder
            .with_external_device()
            .with_pass_build_context(Box::new(move |ctx: helio::PassBuildContext<'_>| {
                helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &features)
                    .build(ctx)
            }))
            .build(
                Arc::clone(device),
                Arc::clone(queue),
                320,
                180,
                config.surface_format,
            );
        if carried {
            renderer.set_coordinate_spaces(&[carrier_space(0)]);
        }
        Self {
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            scene,
            movers,
            renderer,
            runtime,
            carried,
            lamp,
            target: common::target(device),
        }
    }

    fn frame(&mut self) {
        let eye = Vec3::new(0.0, 5.0, 16.0);
        let camera = Camera::perspective_look_at(
            eye,
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::Y,
            0.9,
            320.0 / 180.0,
            0.1,
            100.0,
        );
        self.renderer.render(&camera, &self.target).expect("frame");
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    /// Draws until the balls' asset is there, then `frames` more.
    fn settle(&mut self, frames: usize) {
        let start = std::time::Instant::now();
        while self
            .runtime
            .as_ref()
            .is_some_and(|runtime| !runtime.any_ready())
        {
            assert!(start.elapsed().as_secs() < 120, "the asset never landed");
            self.frame();
        }
        for _ in 0..frames {
            self.frame();
        }
    }

    fn move_to(&mut self, step: u32) {
        if self.carried {
            self.renderer.set_coordinate_spaces(&[carrier_space(step)]);
            return;
        }
        for (entity, component) in &mut self.movers {
            let at = placed(BALLS - 1, step);
            component.prev_transform = component.transform;
            component.transform = at.to_cols_array_2d();
            let normal = glam::Mat3::from_mat4(at)
                .inverse()
                .transpose()
                .to_cols_array_2d();
            component.normal_mat = normal.map(|c| [c[0], c[1], c[2], 0.0]);
            let centre = at.w_axis.truncate();
            component.bounds = centre.extend(component.bounds[3]).to_array();
            self.scene.world.insert(*entity, *component);
        }
        self.scene.world.flush_gpu_mirror(&self.queue);
    }

    fn tiles(&mut self) -> Vec<(usize, [u32; 3])> {
        self.renderer
            .offered(helio_light_api::SHADOW_VIEWS)
            .and_then(|views| views.residency.clone())
            .expect("shadow faces")
            .residents
            .iter()
            .enumerate()
            .filter(|(_, r)| r.owner != 0)
            .flat_map(|(slot, r)| {
                (0..r.tiles.len())
                    .filter(|&f| r.tiles[f].size > 0)
                    .map(move |f| (slot * 6 + f, [r.tiles[f].x, r.tiles[f].y, r.tiles[f].size]))
            })
            .collect()
    }

    /// The depths of a tile of the static atlas, or of the one with what moves.
    fn depths(&mut self, [x, y, size]: [u32; 3], moving: bool) -> Vec<f32> {
        let atlas = if moving {
            helio_light_api::SHADOW_ATLAS
        } else {
            helio_light_api::STATIC_SHADOW_ATLAS
        };
        let atlas = self.renderer.view_of(atlas).expect("atlas");
        let device = &self.device;
        let source = format!(
            "@group(0) @binding(0) var atlas: texture_depth_2d_array;\n\
             @group(0) @binding(1) var<storage, read_write> out: array<f32>;\n\
             @compute @workgroup_size(8, 8)\n\
             fn main(@builtin(global_invocation_id) g: vec3u) {{\n\
                 if g.x >= {size}u || g.y >= {size}u {{ return; }}\n\
                 out[g.y * {size}u + g.x] = textureLoad(atlas, vec2u({x}u, {y}u) + g.xy, 0, 0);\n\
             }}\n"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(size * size) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(atlas),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        self.words(&out).into_iter().map(f32::from_bits).collect()
    }

    fn words(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = staging.slice(..).get_mapped_range().expect("range");
        bytemuck::cast_slice(&mapped).to_vec()
    }
}

/// How two draws of the same faces differ.
#[derive(Debug, Default)]
struct Apart {
    /// Texels either holds a caster of the layer in.
    held: usize,
    /// Texels only one holds one in, and those of them farther than a texel from the other's.
    alone: usize,
    outside: usize,
    /// Texels only one holds one in with nothing of its own or the other's around them. The caster
    /// is less than two texels across, so an outline that moves by one may cover no texel at all.
    specks: usize,
    /// The depths apart where both do, in 65536ths of the range: the 99th percentile.
    depth: f32,
}

fn compare(got: &mut Side, want: &mut Side, ground: &mut Side, moving: bool, when: &str) -> Apart {
    let faces = want.tiles();
    for side in [&mut *got, &mut *ground] {
        assert_eq!(
            side.tiles(),
            faces,
            "{when}: the runs placed faces differently"
        );
    }
    // The sun's four cascades, and a lamp's faces when the run has one.
    let least = if want.lamp { 8 } else { 4 };
    assert!(faces.len() >= least, "{when}: {faces:?}");
    let (mut apart, mut depths) = (Apart::default(), Vec::new());
    for (face, tile) in faces {
        let empty = ground.depths(tile, moving);
        let (a, b) = (got.depths(tile, moving), want.depths(tile, moving));
        let size = tile[2] as i32;
        let holds = |of: &[f32], i: usize| of[i] < empty[i];
        // Whether a texel around `i`, or `i` itself, holds a caster (or is another face's).
        let near = |of: &[f32], i: usize, itself: bool| {
            let (x, y) = (i as i32 % size, i as i32 / size);
            (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    if (dx, dy) == (0, 0) && !itself {
                        return false;
                    }
                    let (x, y) = (x + dx, y + dy);
                    x < 0 || y < 0 || x >= size || y >= size || holds(of, (y * size + x) as usize)
                })
            })
        };
        let mut seen = 0;
        for i in 0..a.len() {
            match (holds(&a, i), holds(&b, i)) {
                (false, false) => continue,
                (true, true) => depths.push((a[i] - b[i]).abs() * 65536.0),
                (one, _) => {
                    apart.alone += 1;
                    let (its, other) = if one { (&a, &b) } else { (&b, &a) };
                    if !near(other, i, true) {
                        if near(its, i, false) {
                            apart.outside += 1;
                        } else {
                            apart.specks += 1;
                        }
                    }
                }
            }
            seen += 1;
        }
        apart.held += seen;
        if std::env::var_os("SHADOW_FACES").is_some() {
            eprintln!("  face {face} {tile:?}: {seen}");
        }
    }
    depths.sort_by(f32::total_cmp);
    apart.depth = depths
        .get(depths.len().saturating_sub(1) * 99 / 100)
        .copied()
        .unwrap_or(0.0);
    eprintln!("{when}: {apart:?}");
    apart
}

#[test]
fn clusters_cast_the_shadow_of_the_mesh_they_are_cut_from() {
    let Some((device, queue)) = common::device_with(false) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: virtual geometry shadows");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&device)
        || !device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    {
        return;
    }
    let ball = Ball::new(192, 256);
    let file = ball.file();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut ground = Side::new(&device, &queue, &ball, Draw::Ground);
    let mut whole = Side::new(&device, &queue, &ball, Draw::Whole);
    // Frames for the views to be placed, the detail to stream and what waited for it to be drawn again.
    ground.settle(48);
    whole.settle(48);
    for (name, detail, triangles, carried) in [
        ("finest", FINEST, None, false),
        ("in a rigid frame", FINEST, None, true),
        ("spread", FINEST, Some(32), false),
        ("default", 1.0, None, false),
    ] {
        let mut clusters = Side::new(
            &device,
            &queue,
            &ball,
            Draw::Clusters {
                file: &file,
                detail,
                triangles,
                carried,
            },
        );
        clusters.settle(if triangles.is_some() { 96 } else { 48 });
        let mut check = |clusters: &mut Side, whole: &mut Side, moving: bool, when: String| {
            let apart = compare(clusters, whole, &mut ground, moving, &when);
            assert!(apart.held > 1000, "{when}: {apart:?}");
            assert_eq!(apart.outside, 0, "{when}: {apart:?}");
            if detail == FINEST {
                // The rounding of positions computed two ways.
                assert_eq!(apart.specks, 0, "{when}: {apart:?}");
                assert!(
                    apart.alone * 200 <= apart.held && apart.depth < 4.0,
                    "{when}: {apart:?}"
                );
            } else {
                assert!(
                    apart.alone * 12 <= apart.held && apart.depth < 160.0,
                    "{when}: {apart:?}"
                );
            }
        };
        check(&mut clusters, &mut whole, false, format!("{name}, still"));
        check(
            &mut clusters,
            &mut whole,
            true,
            format!("{name}, with what moves"),
        );
        // Only the ground is left in the classic lists.
        let (faces, kept) = clusters
            .renderer
            .offered(helio_pass_shadow::CASTER_CULL)
            .and_then(|report| report.last())
            .expect("a caster cull");
        assert!(!faces.is_empty() || triangles.is_some());
        let kept = clusters.words(&kept);
        assert!(
            kept[..faces.len()].iter().all(|&draws| draws <= 1),
            "drawn whole as well: {kept:?}"
        );
        for step in 1..4 {
            for side in [&mut clusters, &mut whole] {
                side.move_to(step);
                side.settle(1);
            }
        }
        for side in [&mut clusters, &mut whole] {
            side.settle(24);
        }
        check(&mut clusters, &mut whole, true, format!("{name}, moved"));
        for side in [&mut whole] {
            side.move_to(0);
            side.settle(24);
        }
    }
    let mut unshadowed = Side::new(&device, &queue, &ball, Draw::Unshadowed { file: &file });
    unshadowed.settle(24);
    let apart = compare(
        &mut unshadowed,
        &mut ground,
        &mut whole,
        false,
        "told to cast none",
    );
    assert_eq!((apart.held, apart.depth), (0, 0.0), "{apart:?}");
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "GPU validation: {error:?}");
}

#[test]
fn published_composed_plants_cast_the_shadow_of_their_mesh() {
    let Some((device, queue)) = common::device_with(false) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: published cluster casters");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&device)
        || !device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    {
        return;
    }
    let ball = Ball::new(192, 256);
    let file = ball.file();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut ground = Side::lit(&device, &queue, &ball, Draw::Ground, false);
    let mut whole = Side::lit(&device, &queue, &ball, Draw::Whole, false);
    let mut composed = Side::lit(
        &device,
        &queue,
        &ball,
        Draw::Composed {
            file: &file,
            plants: BALLS,
            detail: FINEST,
            redraw: false,
        },
        false,
    );
    ground.settle(48);
    whole.settle(48);
    composed.settle(48);
    let apart = compare(
        &mut composed,
        &mut whole,
        &mut ground,
        false,
        "published plants",
    );
    assert!(apart.held > 1000, "{apart:?}");
    assert_eq!(apart.outside, 0, "{apart:?}");
    assert!(
        apart.alone * 200 <= apart.held && apart.depth < 4.0,
        "{apart:?}"
    );
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "GPU validation: {error:?}");
}

/// What drawing published plants into the sun's faces costs when they are all redrawn: the GPU
/// time of a frame with them less that of a frame with none. Prints it; the plants are the test's
/// balls at a detail of one texel, not cooked Clades.
#[test]
#[ignore = "a measurement: run alone, on the GPU it is for"]
fn cost_of_a_thousand_published_plants() {
    let Some((device, queue)) = common::device_with(false) else {
        return;
    };
    let ball = Ball::new(192, 256);
    let file = ball.file();
    let time = |plants: usize, redraw: bool| {
        let mut side = Side::lit(
            &device,
            &queue,
            &ball,
            Draw::Composed {
                file: &file,
                plants,
                detail: 1.0,
                redraw,
            },
            false,
        );
        side.settle(96);
        let mut ms: Vec<f32> = (0..128)
            .filter_map(|_| {
                side.frame();
                side.renderer.timing_snapshot().total_gpu_ms
            })
            .collect();
        ms.sort_by(f32::total_cmp);
        ms.get(ms.len() / 2).copied().expect("GPU timings")
    };
    for round in 0..3 {
        let (kept, one, thousand) = (time(1000, false), time(1, true), time(1000, true));
        eprintln!(
            "round {round}: 1000 cached {kept:.3} ms, 1 redrawn {one:.3} ms, \
             1000 redrawn {thousand:.3} ms"
        );
    }
}
