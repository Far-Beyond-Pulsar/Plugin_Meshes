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
//!
//! The dynamic layer is also held against the mesh drawn by the test itself, through the view the
//! face shows (the published one), which is what a shaded surface looks it up with:
//!
//! - a face that keeps an older view, or takes the one its spread redraw began with, holds the
//!   clusters where that view sees them, not where the light has moved to since;
//! - more faces than the drawer lists casters for in a frame hold what moves all the same.
mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::Virtualised;
use glam::{Mat4, Quat, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_light_api::ShadowFaceMode;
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
/// Faces the shadow drawer lists what moves for in a frame (`CULL_REGIONS` of its `caster_cull`).
/// Any more draw every moving caster's mesh whole, those with clusters too.
const LISTED_FACES: usize = 8;
/// Frames by which the CPU has read back the dirty words of a lamp that started to move.
const READBACK_STEPS: u32 = 8;
/// The slices a face's redraw is spread over where a frame may redraw 32 triangles, once the balls
/// cast from their clusters: the ground's 12 triangles, all that is left in the lists, count as 64.
const GROUND_SLICES: u32 = 2;
/// Where the scene's lamp is.
const LAMP: Vec3 = Vec3::new(0.5, 3.0, 1.0);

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
                    color: helio_vg_format::VertexAttr::WHITE,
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

/// Puts `component` where `at` is. Its bounds keep their radius.
fn place(component: &mut StaticObjectComponent, at: Mat4) {
    component.prev_transform = component.transform;
    component.transform = at.to_cols_array_2d();
    let normal = glam::Mat3::from_mat4(at)
        .inverse()
        .transpose()
        .to_cols_array_2d();
    component.normal_mat = normal.map(|c| [c[0], c[1], c[2], 0.0]);
    let centre = at.w_axis.truncate();
    component.bounds = centre.extend(component.bounds[3]).to_array();
}

/// A lamp that casts shadows every way.
fn lamp_at(at: Vec3) -> LightComponent {
    LightComponent::from(helio_light_api::LightRow::from(helio_light_api::GpuLight {
        position_range: at.extend(40.0).to_array(),
        color_intensity: [1.0, 1.0, 1.0, 500.0],
        shadow_index: 0,
        light_type: helio_light_api::LightType::Point as u32,
        ..Default::default()
    }))
}

/// The rigid frame that carries the moving ball: with the ball's row still, the ball is where
/// [`placed`] puts it.
fn carrier(step: u32) -> Mat4 {
    let still =
        Mat4::from_rotation_translation(Quat::from_rotation_y(0.8), Vec3::new(400.0, -30.0, 90.0));
    placed(BALLS - 1, step) * placed(BALLS - 1, 0).inverse() * still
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
    /// The point light, in a run that has one.
    lamp: Option<pulsar_scenedb::Entity>,
    renderer: Renderer,
    runtime: Option<VgRuntime>,
    carried: bool,
    target: wgpu::TextureView,
    /// Whether the asset and the pipelines have been waited for.
    ready: bool,
    /// The static casters each face was last given to draw from their meshes, since then.
    classic: BTreeMap<usize, u32>,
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
        LightComponent::register_gpu_columns_growable(&store, ROWS, device);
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
        let light = world.spawn();
        let row = helio_light_api::GpuLight {
            direction_outer: [sun.x, sun.y, sun.z, 0.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Directional as u32,
            ..Default::default()
        };
        world.insert(
            light,
            LightComponent::from(helio_light_api::LightRow::from(row)),
        );
        let lit = lamp.then(|| {
            let entity = world.spawn();
            world.insert(entity, lamp_at(LAMP));
            entity
        });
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
            lamp: lit,
            renderer,
            runtime,
            carried,
            target: common::target(device),
            ready: false,
            classic: BTreeMap::new(),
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
        if self.runtime.is_some() {
            self.note_classic();
        }
    }

    /// Takes in the last frame's lists of static casters. A list is empty where its face was clean.
    fn note_classic(&mut self) {
        let Some((faces, kept)) = self
            .renderer
            .offered(helio_pass_shadow::CASTER_CULL)
            .and_then(|report| report.last())
            .filter(|(faces, _)| !faces.is_empty())
        else {
            return;
        };
        let kept = self.words(&kept);
        let drawn = faces.into_iter().zip(kept).filter(|&(_, draws)| draws > 0);
        self.classic.extend(drawn);
    }

    /// Whether frames may still draw the balls from their mesh: their asset is not there, or
    /// pipelines are being compiled.
    fn waits(&self) -> bool {
        helio_core::compile::in_flight() > 0
            || self
                .runtime
                .as_ref()
                .is_some_and(|runtime| !runtime.any_ready())
    }

    /// Draws until the balls' asset and the pipelines are there, then `frames` more.
    fn settle(&mut self, frames: usize) {
        let start = std::time::Instant::now();
        let first = !self.ready;
        while !self.ready || self.waits() {
            assert!(
                start.elapsed().as_secs() < 120,
                "the asset or the pipelines never came"
            );
            let (waited, asked) = (self.waits(), helio_core::compile::started());
            self.frame();
            // A frame may be the first to ask for a pipeline.
            self.ready = !waited && helio_core::compile::started() == asked;
        }
        if first && self.runtime.is_some() {
            // The lists until now may have had the balls' mesh, and a clean face gets none: every
            // static layer again.
            self.renderer
                .offered(helio_light_api::SHADOW_ATLAS_CONTROL)
                .expect("the atlas's control")
                .invalidate_static();
            self.classic.clear();
        }
        for _ in 0..frames {
            self.frame();
        }
    }

    /// Draws until no redraw of a static layer is spread over frames any more. A face that was drawn
    /// before its casters had clusters counts their meshes' triangles, and takes 64 frames.
    fn finish_spread(&mut self) {
        let mut idle = 0;
        for _ in 0..1024 {
            self.frame();
            let atlas = self
                .renderer
                .offered(helio_light_api::SHADOW_ATLAS_TARGET)
                .expect("the shadow atlas");
            idle = if atlas.spread.is_none() { idle + 1 } else { 0 };
            if idle == 8 {
                return;
            }
        }
        panic!("the static layers are still being redrawn");
    }

    /// Only the ground is left in the lists of what is drawn from its mesh.
    fn assert_clustered(&self) {
        assert!(!self.classic.is_empty(), "no list of static casters");
        assert!(
            self.classic.values().all(|&draws| draws <= 1),
            "drawn whole as well (face, casters): {:?}",
            self.classic
        );
    }

    fn move_to(&mut self, step: u32) {
        if self.carried {
            self.renderer.set_coordinate_spaces(&[carrier_space(step)]);
            return;
        }
        for (entity, component) in &mut self.movers {
            place(component, placed(BALLS - 1, step));
            self.scene.world.insert(*entity, *component);
        }
        self.scene.world.flush_gpu_mirror(&self.queue);
    }

    /// Another ball that moves, drawn from its mesh: it has no clusters.
    fn spawn_mover(&mut self, at: Mat4) -> pulsar_scenedb::Entity {
        let mut component = self.movers[0].1;
        place(&mut component, at);
        let entity = self.scene.world.spawn();
        self.scene.world.insert(entity, component);
        self.scene.world.flush_gpu_mirror(&self.queue);
        entity
    }

    fn despawn(&mut self, entity: pulsar_scenedb::Entity) {
        self.scene.world.despawn(entity);
        self.scene.world.flush_gpu_mirror(&self.queue);
    }

    fn move_lamp(&mut self, at: Vec3) {
        let lamp = self.lamp.expect("a run with a lamp");
        self.scene.world.insert(lamp, lamp_at(at));
        self.scene.world.flush_gpu_mirror(&self.queue);
    }

    /// The faces the last frame visited, and how.
    fn visits(&self) -> Vec<helio_light_api::ShadowFaceService> {
        self.renderer
            .offered(helio_light_api::SHADOW_ATLAS_TARGET)
            .expect("the shadow atlas")
            .selected
            .to_vec()
    }

    /// Every face's view as the shaders read it, and as its light wants it.
    fn views(&self) -> [Vec<Mat4>; 2] {
        const ROW_WORDS: usize = std::mem::size_of::<helio_light_api::GpuShadowMatrix>() / 4;
        let views = self
            .renderer
            .offered(helio_light_api::SHADOW_VIEWS)
            .expect("the shadow views");
        let desired = views.desired_matrices.as_ref().expect("this frame's views");
        [&views.shadow_matrices, desired].map(|buffer| {
            let words = self.words(buffer);
            let rows = words.as_chunks::<ROW_WORDS>().0.iter();
            rows.map(|row| {
                Mat4::from_cols_array(&std::array::from_fn(|word| f32::from_bits(row[word])))
            })
            .collect()
        })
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

impl Apart {
    /// Takes in two draws of a face `size` texels across, `empty` without its casters; the depths
    /// apart go to `depths`. Returns the texels either holds a caster in.
    fn add(
        &mut self,
        a: &[f32],
        b: &[f32],
        empty: &[f32],
        size: u32,
        depths: &mut Vec<f32>,
    ) -> usize {
        let size = size as i32;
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
            match (holds(a, i), holds(b, i)) {
                (false, false) => continue,
                (true, true) => depths.push((a[i] - b[i]).abs() * 65536.0),
                (one, _) => {
                    self.alone += 1;
                    let (its, other) = if one { (a, b) } else { (b, a) };
                    if !near(other, i, true) {
                        if near(its, i, false) {
                            self.outside += 1;
                        } else {
                            self.specks += 1;
                        }
                    }
                }
            }
            seen += 1;
        }
        self.held += seen;
        seen
    }

    /// Both are the same mesh in the same view, but for the rounding of positions computed two ways.
    fn assert_same(&self, when: &str) {
        assert_eq!((self.outside, self.specks), (0, 0), "{when}: {self:?}");
        assert!(
            self.alone * 200 <= self.held && self.depth < 4.0,
            "{when}: {self:?}"
        );
    }
}

/// The 99th percentile of the depths two draws are apart by.
fn most_apart(depths: &mut [f32]) -> f32 {
    depths.sort_by(f32::total_cmp);
    depths
        .get(depths.len().saturating_sub(1) * 99 / 100)
        .copied()
        .unwrap_or(0.0)
}

/// The ball's mesh drawn by the test, through a view it is given.
struct Reference {
    pipeline: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
}

impl Reference {
    fn new(device: &wgpu::Device, ball: &Ball) -> Self {
        let init = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("reference ball"),
                contents,
                usage,
            })
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reference casters"),
            source: wgpu::ShaderSource::Wgsl(
                "// The view, then where each caster is.
                 @group(0) @binding(0) var<storage, read> matrices: array<mat4x4f>;
                 @vertex
                 fn main(
                     @location(0) position: vec3f,
                     @builtin(instance_index) caster: u32,
                 ) -> @builtin(position) vec4f {
                     return matrices[0] * (matrices[1u + caster] * vec4f(position, 1.0));
                 }"
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("reference casters"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            vertices: init(
                bytemuck::cast_slice(&ball.positions),
                wgpu::BufferUsages::VERTEX,
            ),
            indices: init(
                bytemuck::cast_slice(&ball.indices),
                wgpu::BufferUsages::INDEX,
            ),
        }
    }

    /// The depths of a tile `size` texels across that holds a ball at each of `casters`.
    fn depths(&self, side: &Side, view: Mat4, casters: &[Mat4], size: u32) -> Vec<f32> {
        let device = &side.device;
        let matrices: Vec<[f32; 16]> = std::iter::once(&view)
            .chain(casters)
            .map(Mat4::to_cols_array)
            .collect();
        let matrices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference views"),
            contents: bytemuck::cast_slice(&matrices),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: matrices.as_entire_binding(),
            }],
        });
        let extent = wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        };
        let tile = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("reference tile"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(size * size) * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("reference casters"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &tile.create_view(&Default::default()),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
            let indices = (self.indices.size() / 4) as u32;
            pass.draw_indexed(0..indices, 0, 0..casters.len() as u32);
        }
        // A tile is at least 128 texels across and a power of two: its rows need no padding.
        encoder.copy_texture_to_buffer(
            tile.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &out,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: None,
                },
            },
            extent,
        );
        side.queue.submit([encoder.finish()]);
        side.words(&out).into_iter().map(f32::from_bits).collect()
    }
}

/// Faces' dynamic layers against the reference drawn through the views they show.
#[derive(Default)]
struct Checked {
    apart: Apart,
    depths: Vec<f32>,
    /// Faces that hold a caster.
    faces: usize,
}

impl Checked {
    fn face(
        &mut self,
        side: &mut Side,
        reference: &Reference,
        view: Mat4,
        casters: &[Mat4],
        tile: [u32; 3],
    ) {
        let want = reference.depths(side, view, casters, tile[2]);
        let got = side.depths(tile, true);
        let empty = vec![1.0; want.len()];
        self.apart
            .add(&got, &want, &empty, tile[2], &mut self.depths);
        self.faces += usize::from(want.iter().any(|&depth| depth < 1.0));
    }

    fn assert_same(mut self, when: &str) {
        self.apart.depth = most_apart(&mut self.depths);
        eprintln!("{when}: {} faces, {:?}", self.faces, self.apart);
        self.apart.assert_same(when);
    }
}

/// A device that draws clusters into shadow faces, or `None` where there is none.
fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let Some((device, queue)) = common::device_with(false) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: virtual geometry shadows");
        return None;
    };
    let able = helio_pass_vg::virtual_geometry_supported(&device)
        && device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    if !able {
        eprintln!("GPU_VALIDATION_SKIPPED_UNSUPPORTED: virtual geometry shadows");
        return None;
    }
    Some((device, queue))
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
    let least = if want.lamp.is_some() { 8 } else { 4 };
    assert!(faces.len() >= least, "{when}: {faces:?}");
    let (mut apart, mut depths) = (Apart::default(), Vec::new());
    for (face, tile) in faces {
        let empty = ground.depths(tile, moving);
        let (a, b) = (got.depths(tile, moving), want.depths(tile, moving));
        let seen = apart.add(&a, &b, &empty, tile[2], &mut depths);
        if std::env::var_os("SHADOW_FACES").is_some() {
            eprintln!("  face {face} {tile:?}: {seen}");
        }
    }
    apart.depth = most_apart(&mut depths);
    eprintln!("{when}: {apart:?}");
    apart
}

#[test]
fn clusters_cast_the_shadow_of_the_mesh_they_are_cut_from() {
    let Some((device, queue)) = gpu() else {
        return;
    };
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
        clusters.settle(48);
        if triangles.is_some() {
            clusters.finish_spread();
        }
        let mut check = |clusters: &mut Side, whole: &mut Side, moving: bool, when: String| {
            let apart = compare(clusters, whole, &mut ground, moving, &when);
            assert!(apart.held > 1000, "{when}: {apart:?}");
            assert_eq!(apart.outside, 0, "{when}: {apart:?}");
            if detail == FINEST {
                apart.assert_same(&when);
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
        // A face that is redrawn over frames is in no list of these.
        if triangles.is_none() {
            clusters.assert_clustered();
        }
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

/// The lamp moves in every frame and its static layers are redrawn over two, so its faces show older
/// views than it has: a face that waits is `Held` and keeps the view it was last drawn with, and one
/// whose redraw ends is `Swapped` and takes the view the redraw began with. What moves is drawn into
/// either in every such frame. Drawn with the lamp's newest view instead, it stands texels away from
/// where the shaders look for it.
#[test]
fn clusters_are_drawn_with_the_view_a_held_or_swapped_face_shows() {
    let Some((device, queue)) = gpu() else {
        return;
    };
    let ball = Ball::new(96, 128);
    let file = ball.file();
    let reference = Reference::new(&device, &ball);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut side = Side::new(
        &device,
        &queue,
        &ball,
        Draw::Clusters {
            carried: false,
            file: &file,
            detail: FINEST,
            triangles: Some(32),
        },
    );
    side.settle(48);
    side.finish_spread();
    let mover = [placed(BALLS - 1, 0)];
    let (mut held, mut swapped) = (Checked::default(), Checked::default());
    let mut clustered = false;
    for step in 1..=240 {
        // Around a circle, 0.3 m a frame: what a face sees moves by several texels.
        let turn = 0.2 * step as f32;
        side.move_lamp(LAMP + 1.5 * Vec3::new(turn.cos(), 0.0, turn.sin()));
        side.frame();
        let spread = side
            .renderer
            .offered(helio_light_api::SHADOW_ATLAS_TARGET)
            .and_then(|atlas| atlas.spread);
        if let Some(spread) = spread {
            clustered = spread.slices == GROUND_SLICES;
        }
        // The atlas visits every face, more than are listed for. The lamp's faces come first
        // among the lists once their dirty words are read back.
        if !clustered || step <= READBACK_STEPS {
            continue;
        }
        let visits = side.visits();
        let [shown, wanted] = side.views();
        let stale = |face: usize| shown[face] != wanted[face];
        if visits.iter().filter(|visit| stale(visit.face)).count() > LISTED_FACES {
            // The mesh was drawn whole, into some of them at least.
            continue;
        }
        let tiles: BTreeMap<_, _> = side.tiles().into_iter().collect();
        for visit in visits {
            let checked = match visit.mode {
                ShadowFaceMode::InPlace => continue,
                ShadowFaceMode::Held => &mut held,
                ShadowFaceMode::Swapped => &mut swapped,
            };
            // With the same view for both, a face says nothing of which it was drawn with.
            if !stale(visit.face) {
                continue;
            }
            let tile = tiles[&visit.face];
            checked.face(&mut side, &reference, shown[visit.face], &mover, tile);
        }
        if held.apart.held > 1000 && swapped.apart.held > 1000 {
            break;
        }
    }
    assert!(clustered, "the balls' meshes are still in the faces' lists");
    for (checked, when) in [(held, "held"), (swapped, "swapped")] {
        assert!(
            checked.apart.held > 1000,
            "hardly a {when} face with an older view held what moves: {:?}",
            checked.apart
        );
        checked.assert_same(when);
    }
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "GPU validation: {error:?}");
}

/// A caster that comes dirties the dynamic layer of every face, and one frame redraws them all: more
/// than the drawer lists casters for. The faces left without a list hold the casters with clusters
/// as well, and each face holds the new caster in that same frame.
#[test]
fn faces_beyond_the_listed_ones_hold_what_moves_in_the_frame_a_caster_comes() {
    let Some((device, queue)) = gpu() else {
        return;
    };
    let ball = Ball::new(96, 128);
    let file = ball.file();
    let reference = Reference::new(&device, &ball);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut side = Side::new(
        &device,
        &queue,
        &ball,
        Draw::Clusters {
            carried: false,
            file: &file,
            detail: FINEST,
            triangles: None,
        },
    );
    let mover = placed(BALLS - 1, 0);
    // Lamps around what moves: a face of each looks at it, besides the sun's cascades.
    for turn in 0..8 {
        let turn = std::f32::consts::TAU * turn as f32 / 8.0;
        let at = mover.w_axis.truncate() + Vec3::new(5.0 * turn.cos(), -3.0, 5.0 * turn.sin());
        let entity = side.scene.world.spawn();
        side.scene.world.insert(entity, lamp_at(at));
    }
    side.scene.world.flush_gpu_mirror(&side.queue);
    side.settle(96);
    let comes = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.8),
        Quat::IDENTITY,
        mover.w_axis.truncate() + Vec3::new(1.0, -1.5, -2.0),
    );
    // One comes and goes first, so the frame that is judged asks for nothing new.
    let first = side.spawn_mover(comes);
    side.settle(24);
    side.despawn(first);
    side.settle(24);
    side.assert_clustered();

    side.spawn_mover(comes);
    side.frame();
    let visits = side.visits().len();
    let [shown, _] = side.views();
    let mut checked = Checked::default();
    for (face, tile) in side.tiles() {
        checked.face(&mut side, &reference, shown[face], &[mover, comes], tile);
    }
    assert!(
        visits > LISTED_FACES && checked.faces > LISTED_FACES,
        "{visits} faces visited, {} with a caster: every one may have had a list",
        checked.faces
    );
    checked.assert_same("a caster came");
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
