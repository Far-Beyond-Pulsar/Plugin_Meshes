//! Plants that are no entities, as the ray-traced scene holds them (`helio_mesh_api::RayPlants`): a source's
//! group baked by the world's ray scene, then met by the meshes' tracer. What stops a ray is the picture of
//! the plant's card, from both sides and wherever the plant stands; a hit's surface is what the picture shows;
//! a wide ray is stopped as often as the plant covers it; a ray that leaves a drawn plant passes that plant's
//! own card; and the group goes when the eye does. Needs ray queries: without them the test returns at once.
//! `what_a_forest_costs_its_rays` measures, by hand on a quiet card.

// The plugin as a game links it: its root, with every registration.
use meshes_plugin as _;

use std::sync::Arc;

use glam::{DVec3, Mat3, Vec2, Vec3};
use helio_frame_api::rays::stream::{
    MASK_ALL, MASK_SURFACES, RayClass, SceneHit, SceneRay, SceneSurface, Stream, StreamBuffers,
    SurfaceDetail, TracerId, space_of_slot, surface_flags, unpack_unit,
};
use helio_mesh_api::{ImpostorWant, RayPlant, RayPlantGroup, RayPlantSource, RayPlants};
use helio_pass_mesh_rays::surfaces::MeshHitScene;
use helio_pass_mesh_rays::{
    HitPrograms, MeshHitSurfaces, MeshRayScene, MeshRayTracer, RayTracingSettings, StreamBindings,
};
use meshes_component::plant_cards::{PlantCard, PlantCards};
use meshes_component::ray_scene::WorldRayScene;
use meshes_component::skin_cache::{SkinCache, SkinCacheFrame};
use pulsar_scenedb::World;
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};

const MESHES: TracerId = TracerId(3);
/// What the measurement times with, where the device has it.
const CLOCKS: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
/// The atlas of the plant.
const CONTENT: u128 = 77;
/// The frame's origin, ten metres before the group's.
const ORIGIN: DVec3 = DVec3::new(990.0, 0.0, 0.0);

fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("no ray queries on {:?}: skipped", adapter.get_info().name);
        return None;
    }
    let extras = adapter.features() & (helio_mats::BINDLESS_MATERIAL_FEATURES | CLOCKS);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY | extras,
        required_limits: adapter.limits(),
        // Ray queries are what is tested.
        // SAFETY: wgpu asks the caller to accept that an experimental feature may have undefined
        // behaviour in it; this test accepts that for ray queries.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// A plant 2 m high and wide: from each side its card shows it left of its axis only, its normals leaning to
/// the right of the viewer.
fn card() -> PlantCard {
    let mut words = vec![4, 4, 3, 0.25f32.to_bits(), 0];
    for side in [4u32, 2, 1] {
        for i in 0..3 * side * side {
            let coverage = match side {
                1 => 128,
                _ if i % side < side / 2 => 255,
                _ => 0,
            };
            // (0.6, 0, 0.8) on the octahedron; roughness 0.4, a leaf's transmission.
            words.push(u32::from_le_bytes([128, 255, 64, coverage]));
            words.push(u32::from_le_bytes([182, 128, 102, 32]));
            words.push(u32::from_le_bytes([204, 255, 0, 0]));
        }
    }
    // Right and up of the viewer in +X, in +Z and in +Y.
    let views = [
        (Vec3::NEG_Z, Vec3::Y),
        (Vec3::X, Vec3::Y),
        (Vec3::X, Vec3::NEG_Z),
    ];
    let triangles = views.map(|(right, up)| {
        [Vec2::ZERO, Vec2::new(2.0, 0.0), Vec2::new(0.0, 2.0)].map(|uv| {
            (
                Vec3::Y + right * (uv.x * 2.0 - 1.0) + up * (uv.y * 2.0 - 1.0),
                uv,
            )
        })
    });
    PlantCard {
        words,
        triangles,
        reach: 1.0,
    }
}

/// One group about x 1000: a plant there, and one twice the size 20 m on, a quarter turn about the vertical.
struct Grove(Vec<ImpostorWant>);

impl RayPlantSource for Grove {
    fn kinds(&self) -> &[ImpostorWant] {
        &self.0
    }

    fn groups_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<RayPlantGroup>) {
        let group = RayPlantGroup {
            id: 4,
            origin: [1000.0, 0.0, 0.0],
            center: [1010.0, 2.0, 0.0],
            half_extents: [12.0, 2.0, 2.0],
            count: 2,
        };
        if group.distance_squared(eye) <= f64::from(radius).powi(2) {
            out.push(group);
        }
    }

    fn plants_of(&self, id: u32, out: &mut Vec<RayPlant>) {
        assert_eq!(id, 4);
        let turned = |yaw: f32, scale: f32| (Mat3::from_rotation_y(yaw) * scale).to_cols_array_2d();
        out.push(RayPlant {
            position: [0.0; 3],
            axes: turned(0.0, 1.0),
            kind: 0,
        });
        out.push(RayPlant {
            position: [20.0, 0.0, 0.0],
            axes: turned(std::f32::consts::FRAC_PI_2, 2.0),
            kind: 0,
        });
    }
}

/// How a measurement repeats a trace, and the two clock readings it leaves around the repeats.
struct Timed<'a> {
    repeats: u32,
    clock: &'a wgpu::QuerySet,
}

struct Bench {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    world: World,
    rays: WorldRayScene,
    skins: SkinCache,
    materials: wgpu::Buffer,
    stand_in: helio_mats::MaterialStandIn,
    /// The mesh pools of a scene without meshes.
    empty: wgpu::Buffer,
}

impl Bench {
    /// A bench whose world offers `source`'s plants, their cards those of `cards`.
    fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        source: Arc<dyn RayPlantSource>,
        cards: PlantCards,
    ) -> Self {
        let context = EngineGpuContext::new(device.clone(), queue.clone());
        let store = SceneGpuStore::new(
            &context,
            SceneGpuConfig {
                classes: Vec::new(),
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        );
        let mut world = World::new();
        world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), queue.clone()));
        let owner = world.spawn();
        world.insert(owner, RayPlants(source));
        let buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        Self {
            rays: WorldRayScene::new(device.clone(), queue.clone(), cards).expect("ray queries"),
            skins: SkinCache::new(device.clone()),
            materials: buffer(
                "materials",
                std::mem::size_of::<helio_mats::GpuMaterial>() as u64,
            ),
            stand_in: helio_mats::MaterialStandIn::new(&device, &queue),
            empty: buffer("no meshes", 256),
            world,
            device,
            queue,
        }
    }

    /// The ray scene of a frame whose eye is at `eye`.
    fn prepare(&mut self, eye: DVec3) {
        self.prepare_within(eye, 500.0);
    }

    /// [`Self::prepare`] with the plants within `plant_radius` traced.
    fn prepare_within(&mut self, eye: DVec3, plant_radius: f64) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.rays.prepare(
            &self.world,
            ORIGIN,
            eye,
            RayTracingSettings {
                plant_radius,
                ..Default::default()
            },
            &mut self.skins,
            &SkinCacheFrame::default(),
            &mut encoder,
        );
        self.rays.upload();
        self.rays
            .record(&mut encoder, &helio_core::FrameStats::new(&self.device));
        self.queue.submit([encoder.finish()]);
    }

    /// What `rays` meet, each leaving `origin`.
    fn trace(
        &self,
        class: RayClass,
        rays: &[SceneRay],
        origin: u32,
    ) -> (Vec<SceneHit>, Vec<SceneSurface>) {
        self.trace_timed(class, rays, origin, None)
    }

    fn trace_timed(
        &self,
        class: RayClass,
        rays: &[SceneRay],
        origin: u32,
        timed: Option<Timed<'_>>,
    ) -> (Vec<SceneHit>, Vec<SceneSurface>) {
        let scene_rays = self.rays.scene_rays().expect("a TLAS");
        let buffer = |slot| scene_rays.buffer(slot);
        let proxies = buffer(helio_mesh_api::RAY_PROXY_VERTICES)
            .zip(buffer(helio_mesh_api::RAY_PROXY_INDICES));
        let instances = buffer(helio_mesh_api::RAY_INSTANCES).expect("rows");
        let scene = MeshRayScene {
            tlas: &scene_rays.tlas,
            instances,
            space_groups: buffer(helio_mesh_api::RAY_SPACE_GROUPS),
            vertices: &self.empty,
            indices: &self.empty,
            proxies,
            skinned: None,
        };
        let hit_scene = MeshHitScene {
            instances,
            transforms: buffer(helio_mesh_api::RAY_INSTANCE_TRANSFORMS).expect("transforms"),
            vertices: &self.empty,
            indices: &self.empty,
            proxies,
            skinned: None,
        };
        let stream = Stream::new("ray_plants_test", class, rays.len() as u32).with_origins();
        let buffers = StreamBuffers::new(&self.device, &stream);
        let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
            self.queue.write_buffer(buffer, offset, bytes)
        };
        write(&buffers.rays, 0, bytemuck::cast_slice(rays));
        let asked = vec![SceneHit::ask(0, origin); rays.len()];
        write(&buffers.hits, 0, bytemuck::cast_slice(&asked));
        if let Some(origins) = &buffers.origins {
            write(origins, 0, bytemuck::cast_slice(&vec![origin; rays.len()]));
        }
        buffers.set_count(&self.queue, rays.len() as u32);
        let bindings = StreamBindings {
            header: &buffers.header,
            rays: &buffers.rays,
            hits: &buffers.hits,
            surfaces: buffers.surfaces.as_ref(),
            origins: buffers.origins.as_ref(),
        };
        let materials = Some((&self.materials, self.stand_in.textures()));
        let mut tracer =
            MeshRayTracer::new(&self.device, &self.queue, class, MESHES).expect("the tracer");
        tracer.write_frame(1, |buffer, bytes| write(buffer, 0, bytes));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let programs = Arc::new(HitPrograms::new(&self.device, &self.queue, None));
        let mut surfaces =
            MeshHitSurfaces::new(&self.device, programs.clone(), SurfaceDetail::Full, MESHES);
        surfaces.dispatch().set_programs(&self.device, None, write);
        programs.wait();
        surfaces.dispatch().set_programs(&self.device, None, write);
        surfaces.write_frame(1, |buffer, bytes| write(buffer, 0, bytes));
        if let Some(timed) = &timed {
            encoder.write_timestamp(timed.clock, 0);
        }
        for _ in 0..timed.as_ref().map_or(1, |t| t.repeats) {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            if timed.is_some() {
                buffers.clear(&mut cmds);
            }
            tracer.record(&self.device, &mut cmds, bindings, Some(scene), materials);
            if class == RayClass::Nearest {
                surfaces.record(
                    &self.device,
                    &mut cmds,
                    bindings,
                    Some(hit_scene),
                    materials,
                );
            }
        }
        if let Some(timed) = &timed {
            encoder.write_timestamp(timed.clock, 1);
        }
        self.queue.submit([encoder.finish()]);
        (
            self.read(&buffers.hits),
            buffers
                .surfaces
                .as_ref()
                .map(|s| self.read(s))
                .unwrap_or_default(),
        )
    }

    fn read<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer) -> Vec<T> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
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
            .expect("poll");
        let bytes = staging.slice(..).get_mapped_range().expect("range");
        bytemuck::cast_slice(&bytes).to_vec()
    }
}

/// A ray from `from` (from the group's origin) towards `dir`, `width` wide where it starts.
fn ray(from: [f32; 3], dir: Vec3, width: f32) -> SceneRay {
    let at = (DVec3::new(1000.0, 0.0, 0.0) - ORIGIN).as_vec3() + Vec3::from_array(from);
    SceneRay::new(
        at.to_array(),
        15.0,
        dir.to_array(),
        SceneRay::cone(width, 0.0, MASK_ALL),
    )
}

#[test]
fn a_grove_is_met_as_its_plants_pictures() {
    let Some((device, queue)) = gpu() else { return };
    let want = ImpostorWant::new("tree.mesh", "");
    let cards = PlantCards::default();
    let mut bench = Bench::new(
        device,
        queue,
        Arc::new(Grove(vec![want.clone()])),
        cards.clone(),
    );
    let near = DVec3::new(900.0, 2.0, 0.0);
    let front = ray([5.0, 0.7, 0.5], Vec3::NEG_X, 0.0);

    // Its atlas is not loaded: nothing to trace.
    bench.prepare(near);
    assert_eq!(bench.rays.instance_count(), 0);
    want.publish(Some(CONTENT));
    cards.set(CONTENT, Some(Arc::new(card())));
    bench.prepare(near);

    // Where a ray starts and goes, how far off it is stopped and the normal it finds there.
    let lean = |right: Vec3, front: Vec3| Some(right * 0.6 + front * 0.8);
    let cases = [
        (front, 5.0, lean(Vec3::NEG_Z, Vec3::X)),
        // The picture is empty on the other side of the axis.
        (ray([5.0, 0.7, -0.5], Vec3::NEG_X, 0.0), 0.0, None),
        // From behind, the same outline with its back lit from behind.
        (
            ray([-5.0, 0.7, 0.5], Vec3::X, 0.0),
            5.0,
            lean(Vec3::NEG_Z, Vec3::NEG_X),
        ),
        (
            ray([-0.5, 0.7, 5.0], Vec3::NEG_Z, 0.0),
            5.0,
            lean(Vec3::X, Vec3::Z),
        ),
        (
            ray([-0.5, 6.0, 0.4], Vec3::NEG_Y, 0.0),
            5.0,
            lean(Vec3::X, Vec3::Y),
        ),
        // The other plant: its +x is the world's -z, its right the world's -x, and all twice as far.
        (
            ray([21.0, 1.4, -8.0], Vec3::Z, 0.0),
            8.0,
            lean(Vec3::NEG_X, Vec3::NEG_Z),
        ),
        (ray([19.0, 1.4, -8.0], Vec3::Z, 0.0), 0.0, None),
        // Over them both.
        (ray([-5.0, 4.5, 0.5], Vec3::X, 0.0), 0.0, None),
    ];
    let rays: Vec<SceneRay> = cases.iter().map(|case| case.0).collect();
    let (hits, surfaces) = bench.trace(RayClass::Nearest, &rays, 0);
    for (k, (_, stopped, normal)) in cases.iter().enumerate() {
        assert!(
            (hits[k].t - stopped).abs() < 1e-3,
            "ray {k} is stopped at {}, not {stopped}",
            hits[k].t
        );
        let Some(normal) = normal else { continue };
        let surface = &surfaces[k];
        let found = Vec3::from_array(unpack_unit(surface.normal));
        assert!(
            found.dot(*normal) > 0.999,
            "ray {k} finds the normal {found}, not {normal}"
        );
        let colour = Vec3::from_slice(&surface.base_color());
        let shown = Vec3::new(128.0, 255.0, 64.0) / 255.0;
        assert!(
            colour.distance(shown * shown) < 0.01,
            "ray {k} finds {colour}"
        );
        assert!((surface.roughness() - 0.4).abs() < 0.01 && (surface.ao() - 0.8).abs() < 0.01);
        assert_ne!(
            surface.flags() & surface_flags::BROAD_TRANSMISSION,
            0,
            "a crown lets light through"
        );
        // What it reflects it does not let through: all of the green, a quarter of the red.
        assert!(
            (surface.transmission()[0] - 0.25).abs() < 0.01,
            "{:?}",
            surface.transmission()
        );
    }

    // The same rays between two points: what is in the way stops them.
    let (hits, _) = bench.trace(RayClass::Occlusion, &rays, 0);
    for (hit, (_, stopped, _)) in hits.iter().zip(&cases) {
        assert_eq!(hit.t > 0.0, *stopped > 0.0);
    }
    // A pixel's own light ray asks for surfaces alone: the plants' shadows are drawn from their atlases.
    let own = SceneRay {
        cone: SceneRay::cone(0.0, 0.0, MASK_SURFACES),
        ..front
    };
    assert_eq!(bench.trace(RayClass::Occlusion, &[own], 0).0[0].t, 0.0);
    // They stand in the world's space.
    let spaces = [
        front.in_space(space_of_slot(0)),
        front.in_space(space_of_slot(2)),
    ];
    let (hits, _) = bench.trace(RayClass::Occlusion, &spaces, 0);
    assert_eq!(
        hits.iter().map(|h| h.t > 0.0).collect::<Vec<_>>(),
        [true, false]
    );
    // As wide as the plant, a ray is stopped as often as the plant covers it.
    let wide: Vec<SceneRay> = (0..1024)
        .map(|k| ray([5.0, 0.2 + k as f32 * 1e-3, 0.5], Vec3::NEG_X, 4.0))
        .collect();
    let stopped = |rays: &[SceneRay], origin| {
        bench
            .trace(RayClass::Occlusion, rays, origin)
            .0
            .iter()
            .filter(|h| h.t > 0.0)
            .count()
    };
    let share = stopped(&wide, 0) as f32 / wide.len() as f32;
    assert!(
        (share - 0.5).abs() < 0.06,
        "{share} of the wide rays are stopped"
    );

    // A ray that leaves a leaf of the first plant passes its card; one that leaves the ground 5 m off does not.
    let leaving = [ray([0.6, 0.7, 0.5], Vec3::NEG_X, 0.0)];
    assert_eq!(stopped(&leaving, 0), 1);
    assert_eq!(stopped(&leaving, SceneHit::ORIGIN_SURFACE), 0);
    assert_eq!(stopped(&[front], SceneHit::ORIGIN_SURFACE), 1);

    // Out of range it is not traced, back in range it is, and without its atlas it is not.
    for (eye, traced) in [(near - DVec3::X * 600.0, false), (near, true)] {
        bench.prepare(eye);
        assert_eq!(
            bench.trace(RayClass::Nearest, &[front], 0).0[0].t > 0.0,
            traced,
            "eye at {eye}"
        );
    }
    cards.forget(CONTENT);
    bench.prepare(near);
    assert_eq!(bench.trace(RayClass::Nearest, &[front], 0).0[0].t, 0.0);
}

/// A forest without end: cells of 128 m, `COUNT` plants each, of four kinds.
struct Forest(Vec<ImpostorWant>);

impl Forest {
    const EDGE: f64 = 128.0;
    /// The mean of the engine's 10 km forest level: 4.0 million plants on 100 square kilometres.
    const COUNT: u32 = 655;
    /// Cells a side.
    const SIDE: u32 = 128;

    fn group(id: u32) -> RayPlantGroup {
        let along = |cell: u32| (f64::from(cell) - f64::from(Self::SIDE / 2) + 0.5) * Self::EDGE;
        let origin = [along(id % Self::SIDE), 0.0, along(id / Self::SIDE)];
        RayPlantGroup {
            id,
            origin,
            center: [origin[0], 8.0, origin[2]],
            half_extents: [70.0, 8.0, 70.0],
            count: Self::COUNT,
        }
    }
}

/// Numbers from 0 to 1.
struct Random(u32);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let x = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((x >> 22) ^ x) as f32 / u32::MAX as f32
    }
}

impl RayPlantSource for Forest {
    fn kinds(&self) -> &[ImpostorWant] {
        &self.0
    }

    fn groups_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<RayPlantGroup>) {
        let reach = f64::from(radius).powi(2);
        out.extend(
            (0..Self::SIDE * Self::SIDE)
                .map(Self::group)
                .filter(|g| g.distance_squared(eye) <= reach),
        );
    }

    fn plants_of(&self, id: u32, out: &mut Vec<RayPlant>) {
        let mut random = Random(id);
        out.extend((0..Self::COUNT).map(|k| RayPlant {
            position: [
                (random.next() - 0.5) * 128.0,
                0.0,
                (random.next() - 0.5) * 128.0,
            ],
            axes: {
                let turn = Mat3::from_rotation_y(random.next() * std::f32::consts::TAU);
                (turn * (0.7 + 0.6 * random.next())).to_cols_array_2d()
            },
            kind: k % 4,
        }));
    }
}

/// A tree 13 m high whose crown is 8 m across, half its texels open.
fn tree_card(seed: u32) -> PlantCard {
    let mut random = Random(seed);
    let holes: Vec<bool> = (0..32 * 32).map(|_| random.next() > 0.5).collect();
    let mut words = vec![128, 128, 8, 0.25f32.to_bits(), 0];
    let covers = |view: u32, u: f32, v: f32| {
        // From the side a cone over a trunk, from above a disc.
        let within = match view {
            2 => Vec2::new(u, v).length() < 0.6,
            _ if v < -0.7 => u.abs() < 0.04,
            _ => u.abs() < 0.6 * (1.0 - v) / 1.7,
        };
        within
            && holes[(((v + 1.0) * 16.0) as usize * 32 + ((u + 1.0) * 16.0) as usize) % holes.len()]
    };
    let finest = |view: u32, x: u32, y: u32| {
        f32::from(covers(
            view,
            (x as f32 + 0.5) / 64.0 - 1.0,
            (y as f32 + 0.5) / 64.0 - 1.0,
        ))
    };
    for level in 0..8 {
        let side = 128 >> level;
        for i in 0..3 * side * side {
            let (view, x, y, over) = (i / (side * side), i % side, i / side % side, 1u32 << level);
            let sum: f32 = (0..over * over)
                .map(|k| finest(view, x * over + k % over, y * over + k / over))
                .sum();
            let coverage = (sum / (over * over) as f32 * 255.0).ceil() as u8;
            words.push(u32::from_le_bytes([60, 110, 40, coverage]));
            words.push(u32::from_le_bytes([128, 128, 160, 60]));
            words.push(u32::from_le_bytes([200, 160, 0, 0]));
        }
    }
    let half = 6.5;
    let views = [
        (Vec3::NEG_Z, Vec3::Y),
        (Vec3::X, Vec3::Y),
        (Vec3::X, Vec3::NEG_Z),
    ];
    let mut triangles = views.map(|(right, up)| {
        // Round the crown: its base's corners and past its top.
        [
            Vec2::new(-0.1, 0.0),
            Vec2::new(1.1, 0.0),
            Vec2::new(0.5, 1.5),
        ]
        .map(|uv| {
            (
                Vec3::Y * half + (right * (uv.x * 2.0 - 1.0) + up * (uv.y * 2.0 - 1.0)) * half,
                uv,
            )
        })
    });
    // The disc's: an equilateral triangle about it.
    for (k, corner) in triangles[2].iter_mut().enumerate() {
        let out = Vec2::from_angle(k as f32 * std::f32::consts::TAU / 3.0) * 1.2;
        *corner = (Vec3::new(out.x, 1.0, -out.y) * half, out * 0.5 + 0.5);
    }
    PlantCard {
        words,
        triangles,
        reach: 4.0,
    }
}

/// What a forest's plants cost its rays, by how far off they are traced: GPU milliseconds of a trace with the
/// surfaces of what it hits, the memory, and the frames and time to build them all. `BENCH_RAYS` sets the rays
/// of a stream (518,400, a quarter of a 1080p frame's pixels), `BENCH_RADIUS` the farthest (4000 m). Run by hand on a quiet card:
/// `ray_plants_gpu what_a_forest --ignored --nocapture`.
#[test]
#[ignore = "a measurement; run by hand"]
fn what_a_forest_costs_its_rays() {
    let Some((device, queue)) = gpu() else { return };
    if !device.features().contains(CLOCKS) {
        eprintln!("skipped: no timestamps");
        return;
    }
    let count: u32 = std::env::var("BENCH_RAYS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(960 * 540);
    let kinds: Vec<ImpostorWant> = (0..4)
        .map(|k| ImpostorWant::new(format!("tree{k}.mesh"), ""))
        .collect();
    let cards = PlantCards::default();
    for (k, kind) in kinds.iter().enumerate() {
        kind.publish(Some(k as u128 + 1));
        cards.set(k as u128 + 1, Some(Arc::new(tree_card(k as u32))));
    }
    let mut bench = Bench::new(
        device.clone(),
        queue.clone(),
        Arc::new(Forest(kinds)),
        cards,
    );
    let eye = DVec3::new(0.0, 2.0, 0.0);
    let from_origin = |at: Vec3| (at.as_dvec3() - ORIGIN).as_vec3().to_array();
    let mut random = Random(9);
    // Bounces off the ground: anywhere within 80 m, any way up, a probe's wide cone.
    let bounces: Vec<SceneRay> = (0..count)
        .map(|_| {
            let (angle, away) = (
                random.next() * std::f32::consts::TAU,
                80.0 * random.next().sqrt(),
            );
            let (turn, up) = (random.next() * std::f32::consts::TAU, random.next());
            let flat = (1.0 - up).sqrt();
            SceneRay::new(
                from_origin(Vec3::new(away * angle.cos(), 0.05, away * angle.sin())),
                1e5,
                [flat * turn.cos(), up.sqrt(), flat * turn.sin()],
                SceneRay::cone(0.0, 0.443, MASK_ALL),
            )
        })
        .collect();
    // Reflections off still water seen from above it: up to 20 degrees over the horizon, a pixel wide.
    let mirrors: Vec<SceneRay> = (0..count)
        .map(|_| {
            let (turn, climb) = (random.next() * 1.4 - 0.7, 0.02 + 0.33 * random.next());
            let away = 30.0 / climb.tan();
            SceneRay::new(
                from_origin(Vec3::new(away * turn.cos(), 0.0, away * turn.sin())),
                4000.0,
                [
                    turn.cos() * climb.cos(),
                    climb.sin(),
                    turn.sin() * climb.cos(),
                ],
                SceneRay::cone(0.0015 * away, 0.0015, MASK_ALL),
            )
        })
        .collect();
    let clock = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let ticks = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ticks"),
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    println!(
        "| Radius (m) | Plants | Built in | Structures (MB) | Corners and pictures (MB) | Bounces (ms) | hit | Mirrors (ms) | hit | Shadows (ms) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let most: f64 = std::env::var("BENCH_RADIUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000.0);
    for radius in [0.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]
        .into_iter()
        .filter(|r| *r <= most)
    {
        let started = std::time::Instant::now();
        let (mut frames, mut settled) = (0, 0);
        let mut plants = 0;
        while settled < 4 {
            bench.prepare_within(eye, radius);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let now = bench.rays.plants_traced().1;
            settled = if now == plants { settled + 1 } else { 0 };
            plants = now;
            frames += 1;
        }
        let built = started.elapsed();
        // The structures are compacted a few a frame, some frames after they are built.
        let (mut still, mut bytes) = (0, 0);
        while still < 8 {
            bench.prepare_within(eye, radius);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let now = bench.rays.own_blas_memory().bytes;
            still = if now == bytes { still + 1 } else { 0 };
            bytes = now;
        }
        let time = |class, rays: &[SceneRay]| {
            let mut runs: Vec<(f64, usize)> = (0..5)
                .map(|_| {
                    let timed = Timed {
                        repeats: 8,
                        clock: &clock,
                    };
                    let (hits, _) = bench.trace_timed(class, rays, 0, Some(timed));
                    let mut encoder = device.create_command_encoder(&Default::default());
                    encoder.resolve_query_set(&clock, 0..2, &ticks, 0);
                    queue.submit([encoder.finish()]);
                    let at = bench.read::<u64>(&ticks);
                    let ms =
                        (at[1] - at[0]) as f64 * f64::from(queue.get_timestamp_period()) * 1e-6
                            / 8.0;
                    (
                        ms,
                        hits.iter().filter(|h| h.t > 0.0).count() * 100 / hits.len(),
                    )
                })
                .collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            runs[runs.len() / 2]
        };
        let (bounce, bounced) = time(RayClass::Nearest, &bounces);
        let (mirror, mirrored) = time(RayClass::Nearest, &mirrors);
        let (shadow, _) = time(RayClass::Occlusion, &bounces);
        println!(
            "| {radius} | {plants} | {frames} frames, {:.0} ms | {:.1} | {:.1} | {bounce:.2} | {bounced} % | {mirror:.2} | {mirrored} % | {shadow:.2} |",
            built.as_secs_f64() * 1e3,
            bytes as f64 / 1e6,
            bench.rays.plants_traced().2 as f64 / 1e6,
        );
    }
}
