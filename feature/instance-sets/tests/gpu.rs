//! The view's stages on the GPU against the same tests on the CPU, with a
//! million records, and with no room for what they find.

use glam::{DMat4, DVec3, Mat3, Mat4, Vec3};
use helio_core::{CommandRecorder, GpuCameraUniforms};
use helio_mesh_api::instance_set_rows::*;
use helio_mesh_api::{sort_into_cells, GpuVgInstance, MeshInstanceRecord, StaticObjectRow};
use helio_pass_instance_sets::cull::{word, Capacity, Inputs, SetCull, FLAG_RUN};
use wgpu::util::DeviceExt;

const SIZE: (u32, u32) = (1920, 1080);

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
        ..Default::default()
    }))
    .ok()?;
    let limits = adapter.limits();
    if limits.max_storage_buffers_per_shader_stage < 18 {
        eprintln!("skipping: the adapter binds too few buffers");
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .ok()
}

struct Random(u32);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Turned, stretched, some mirrored, over a square of `edge` metres.
fn scattered(count: usize, edge: f32) -> Vec<MeshInstanceRecord> {
    let mut random = Random(11);
    (0..count)
        .map(|_| {
            let mut r = || random.next();
            let at = [(r() - 0.5) * edge, r() * 8.0, (r() - 0.5) * edge];
            let turn = Mat3::from_euler(glam::EulerRot::YXZ, r() * 6.0, r() * 6.0, r() * 6.0);
            let mirror = if r() < 0.3 { -1.0 } else { 1.0 };
            let m = turn
                * Mat3::from_diagonal(Vec3::new(
                    mirror * (0.2 + r() * 3.0),
                    0.2 + r(),
                    0.2 + r() * 0.5,
                ));
            MeshInstanceRecord::new(at, m.to_cols_array_2d(), (r() * 255.0) as u8).unwrap()
        })
        .collect()
}

struct Scene {
    records: Vec<MeshInstanceRecord>,
    row: MeshSetRow,
    /// The frame's world origin.
    origin: DVec3,
    table: MeshSetTable,
    camera: GpuCameraUniforms,
    buffers: [wgpu::Buffer; 6],
}

const SECTIONS: u32 = 2;

fn scene(
    device: &wgpu::Device,
    mut records: Vec<MeshInstanceRecord>,
    clusters: bool,
    draw_distance: f32,
) -> Scene {
    let cells: Vec<MeshSetCell> = sort_into_cells(&mut records)
        .iter()
        .map(|cell| {
            MeshSetCell::new(
                cell,
                &records[cell.first as usize..(cell.first + cell.count) as usize],
                0,
                0,
            )
        })
        .collect();
    let object = Mat4::from_translation(Vec3::new(5.0, 1.0, -3.0)) * Mat4::from_rotation_y(0.4);
    let object = MeshSetPlace::new(object.as_dmat4());
    let row = MeshSetRow {
        object,
        prev_object: object,
        mesh_min: [-0.5, 0.0, -0.25],
        flags: MESH_SET_ENABLED
            | if clusters {
                MESH_SET_VIRTUAL_GEOMETRY
            } else {
                0
            },
        mesh_max: [0.5, 2.0, 0.25],
        asset_slot: 3,
        section_first: 1,
        section_count: SECTIONS,
        fade_start: draw_distance,
        draw_distance,
        draw_first: 0,
        triangles: 24,
        ..Default::default()
    };
    let draws: Vec<MeshSetDraw> = (0..SECTIONS)
        .map(|i| MeshSetDraw {
            draw: 1 - i,
            first_index: 100 * i,
            index_count: 36,
            base_vertex: 7,
        })
        .collect();
    let sections: Vec<StaticObjectRow> = (0..=SECTIONS)
        .map(|i| StaticObjectRow {
            material_slot: 40 + i,
            section_index: i.wrapping_sub(1),
            ..bytemuck::Zeroable::zeroed()
        })
        .collect();
    let view = glam::camera::rh::view::look_at_mat4(
        Vec3::new(0.0, 12.0, 60.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::Y,
    );
    let proj = helio_core::depth::perspective(1.0, SIZE.0 as f32 / SIZE.1 as f32, 0.1);
    let camera = GpuCameraUniforms::new(
        view,
        proj,
        Vec3::new(0.0, 12.0, 60.0),
        0.1,
        1000.0,
        1,
        [0.0; 2],
        proj * view,
    );
    let storage = |bytes: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    };
    let buffers = [
        storage(bytemuck::cast_slice(&[camera, camera])),
        storage(bytemuck::cast_slice(&cells)),
        storage(bytemuck::bytes_of(&row)),
        storage(bytemuck::cast_slice(&records)),
        storage(bytemuck::cast_slice(&sections)),
        storage(bytemuck::cast_slice(&draws)),
    ];
    let table = MeshSetTable {
        cells: cells.len() as u32,
        sets: 1,
        groups: 1,
        records: records.len() as u32,
        draws: SECTIONS,
        classic: !clusters,
        virtual_geometry: clusters,
        ..Default::default()
    };
    Scene {
        records,
        row,
        origin: DVec3::ZERO,
        table,
        camera,
        buffers,
    }
}

impl Scene {
    /// Where the CPU says record `r` is, if the view sees it. `slack` widens (or, below 0, narrows) every test.
    fn seen(&self, r: &MeshInstanceRecord, slack: f32) -> Option<Mat4> {
        let object = self.row.object.matrix().as_mat4();
        let local =
            Mat4::from_mat3_translation(Mat3::from_cols_array_2d(&r.columns()), r.position.into());
        let m = object * local;
        let (min, max) = (Vec3::from(self.row.mesh_min), Vec3::from(self.row.mesh_max));
        let (middle, half) = ((min + max) * 0.5, (max - min) * 0.5);
        let at = m.transform_point3(middle);
        let axes = [
            m.x_axis.truncate() * half.x,
            m.y_axis.truncate() * half.y,
            m.z_axis.truncate() * half.z,
        ];
        for plane in &helio_core::depth::frustum_planes(self.camera.view_proj)[..5] {
            let n = Vec3::from_slice(plane);
            if n.dot(at) + plane[3] < -axes.iter().map(|a| n.dot(*a).abs()).sum::<f32>() - slack {
                return None;
            }
        }
        let boxed = axes[0].abs() + axes[1].abs() + axes[2].abs();
        let forward = Vec3::from_slice(&self.camera.forward_far);
        let eye = Vec3::from_slice(&self.camera.position_near);
        let nearest = (forward.dot(at - eye) - forward.abs().dot(boxed)).max(0.1);
        let pixels =
            2.0 * boxed.length() * self.camera.proj[5].abs() * 0.5 * SIZE.1 as f32 / nearest;
        if pixels < helio_pass_vg_cull::INSTANCE_MIN_PX * (1.0 - slack) {
            return None;
        }
        if self.row.draw_distance > 0.0 && at.distance(eye) >= self.row.draw_distance + slack {
            return None;
        }
        Some(m)
    }

    /// Runs the stages `frames` times, as frames do, and returns the last counters.
    fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cull: &mut SetCull,
        frames: u32,
    ) -> Vec<u32> {
        for _ in 0..frames {
            cull.follow(device, &self.table);
            let flags = if self.table.virtual_geometry {
                FLAG_RUN
            } else {
                0
            };
            let params = cull.params(
                &self.table,
                self.camera.view_proj,
                self.origin,
                SIZE.1,
                flags,
            );
            queue.write_buffer(cull.uniforms(), 0, bytemuck::bytes_of(&params));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut cmds = CommandRecorder::from_encoder(&mut encoder);
                let [cameras, cells, sets, records, sections, draws] = &self.buffers;
                let inputs = Inputs {
                    cameras,
                    cells,
                    sets,
                    records,
                    sections,
                    draws,
                };
                cull.record(device, &mut cmds, &inputs, &self.table, None);
                cull.count(device, &mut cmds);
            }
            queue.submit([encoder.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        read(device, queue, &cull.buffers.work, word::COUNT * 4)
    }
}

fn read<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Vec<T> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::pod_collect_to_vec(&mapped)
}

#[test]
fn a_million_records_leave_what_the_view_sees() {
    let Some((device, queue)) = gpu() else { return };
    let mut scene = scene(&device, scattered(1_000_000, 900.0), true, 220.0);
    scene.row.flags |= MESH_SET_NO_DECALS;
    queue.write_buffer(&scene.buffers[2], 0, bytemuck::bytes_of(&scene.row));
    let mut cull = SetCull::new(&device);
    // The first frames grow the buffers from the counts read back.
    let words = scene.run(&device, &queue, &mut cull, 8);
    let drawn = words[word::DRAWN] as usize;
    let (inner, outer) = [-0.02f32, 0.02]
        .map(|slack| {
            scene
                .records
                .iter()
                .filter(|r| scene.seen(r, slack).is_some())
                .count()
        })
        .into();
    println!("{drawn} drawn of 1,000,000; the CPU says {inner} to {outer}");
    assert!(
        (inner..=outer).contains(&drawn) && inner > 10_000,
        "{inner} <= {drawn} <= {outer}"
    );
    assert_eq!(
        (words[word::LOST], words[word::INSTANCES] as usize),
        (0, drawn)
    );
    let count: Vec<u32> = read(&device, &queue, &cull.buffers.count, 16);
    assert!(
        count.contains(&(drawn as u32)),
        "the run is told how many: {count:?}"
    );

    // The rows are the records' matrices, each once.
    let instances: Vec<GpuVgInstance> =
        read(&device, &queue, &cull.buffers.instances, drawn as u64 * 16);
    let objects: Vec<StaticObjectRow> = read(
        &device,
        &queue,
        &cull.buffers.objects,
        words[word::OBJECTS] as u64 * std::mem::size_of::<StaticObjectRow>() as u64,
    );
    let key = |at: [f32; 3]| at.map(|v| (v * 64.0).round() as i32);
    let mut at: std::collections::HashMap<[i32; 3], Vec<(Mat4, u8)>> = Default::default();
    for record in &scene.records {
        if let Some(m) = scene.seen(record, 0.02) {
            let place = m.w_axis.truncate().to_array();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let k = key(place);
                        at.entry([k[0] + dx, k[1] + dy, k[2] + dz])
                            .or_default()
                            .push((m, record.random));
                    }
                }
            }
        }
    }
    for instance in instances.iter().step_by(37) {
        assert_eq!(instance.asset_slot, 3);
        for section in 0..SECTIONS {
            let object = &objects[(instance.object_row + section) as usize];
            assert_eq!(
                object.material_slot,
                41 + section,
                "the section's own template"
            );
            assert_ne!(
                object.flags & helio_mesh_api::INSTANCE_FLAG_NO_DECALS,
                0,
                "as the set says"
            );
            let held = Mat4::from_cols_array_2d(&object.transform);
            let place = held.w_axis.truncate().to_array();
            let found = at[&key(place)].iter().any(|(m, random)| {
                held.abs_diff_eq(*m, 2e-3) && object.vertex_offset == i32::from(*random)
            });
            assert!(found, "{held}");
            // The normals point out of a mirrored instance too.
            let normal = object.normal_mat;
            let n = Vec3::new(normal[0][0], normal[0][1], normal[0][2]);
            assert!(n.dot(held.x_axis.truncate()) > 0.0);
        }
    }
}

/// On a planet a position has steps of half a metre in `f32`. A set there, seen from an origin there,
/// is drawn where the same set in the middle of the world is seen from the middle.
#[test]
fn a_set_far_from_the_worlds_middle_is_drawn_where_it_stands() {
    let Some((device, queue)) = gpu() else { return };
    let mut scene = scene(&device, scattered(2_000, 120.0), true, 220.0);
    // Off the steps of `f32` out there, or the rounding of both would cancel.
    let near = DMat4::from_translation(DVec3::new(0.21, 0.0, 0.13)) * scene.row.object.matrix();
    let mut drawn_from = |origin: DVec3| -> Vec<Mat4> {
        scene.origin = origin;
        scene.row.object = MeshSetPlace::new(DMat4::from_translation(origin) * near);
        scene.row.prev_object = scene.row.object;
        queue.write_buffer(&scene.buffers[2], 0, bytemuck::bytes_of(&scene.row));
        let mut cull = SetCull::new(&device);
        let words = scene.run(&device, &queue, &mut cull, 8);
        let bytes = words[word::OBJECTS] as u64 * std::mem::size_of::<StaticObjectRow>() as u64;
        let rows: Vec<StaticObjectRow> = read(&device, &queue, &cull.buffers.objects, bytes);
        rows.iter()
            .map(|row| Mat4::from_cols_array_2d(&row.transform))
            .collect()
    };
    let middle = drawn_from(DVec3::ZERO);
    let planet = drawn_from(DVec3::new(4_504_977.303, 12.71, -4_504_976.862));
    assert!(middle.len() > 200, "{}", middle.len());
    assert_eq!(planet.len(), middle.len());
    for row in &planet {
        let off = middle
            .iter()
            .map(|other| row.w_axis.distance(other.w_axis))
            .fold(f32::MAX, f32::min);
        assert!(off < 1.0e-3, "{off} m from where it stands: {row}");
    }
}

#[test]
fn the_classic_list_draws_each_seen_instance_once() {
    let Some((device, queue)) = gpu() else { return };
    let mut scene = scene(&device, scattered(20_000, 200.0), false, 150.0);
    classic_list(&device, &queue, &scene, false);
    // The other faces: a mirror shows its own, everything else is drawn as a mirror is. And no decals.
    scene.row.flags |= MESH_SET_REVERSED_FACES | MESH_SET_NO_DECALS;
    queue.write_buffer(&scene.buffers[2], 0, bytemuck::bytes_of(&scene.row));
    classic_list(&device, &queue, &scene, true);
}

fn classic_list(device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene, reversed: bool) {
    let mut cull = SetCull::new(device);
    let words = scene.run(device, queue, &mut cull, 8);
    let drawn = words[word::DRAWN];
    assert_eq!((words[word::LOST], words[word::OVER_BUDGET]), (0, 0));
    assert!(drawn > 1000, "{drawn}");
    // Index count, instances, first index, base vertex, first instance; the mirrored draws after the plain ones.
    let draws: Vec<[u32; 5]> = read(device, queue, &cull.buffers.draws, 4 * 20);
    for list in 0..2 {
        let [second, first] = [draws[list * 2], draws[list * 2 + 1]];
        assert_eq!((first[0], first[2], first[3]), (36, 0, 7));
        assert_eq!((second[0], second[2], second[3]), (36, 100, 7));
        assert_eq!(first[1], second[1], "both sections of every instance");
    }
    assert_eq!(draws[0][1] + draws[2][1], drawn);
    let rows: Vec<helio_mesh_api::GpuInstanceData> = read(
        device,
        queue,
        &cull.buffers.rows,
        u64::from(words[word::ROWS_ASKED])
            * std::mem::size_of::<helio_mesh_api::GpuInstanceData>() as u64,
    );
    assert_eq!(rows.len() as u32, drawn * SECTIONS);
    for (list, mirrored) in [(0, false), (2, true)] {
        for section in 0..2usize {
            let draw = draws[list + 1 - section];
            for row in &rows[draw[4] as usize..(draw[4] + draw[1]) as usize] {
                let m = Mat4::from_cols_array(&row.model);
                assert_eq!(Mat3::from_mat4(m).determinant() < 0.0, mirrored != reversed);
                assert_eq!(row.material_id, 41 + section as u32);
                let no_decals = scene.row.flags & MESH_SET_NO_DECALS != 0;
                assert_eq!(
                    row.flags & helio_mesh_api::INSTANCE_FLAG_NO_DECALS != 0,
                    no_decals
                );
            }
        }
    }
}

/// `mesh_instances.max_instances` and `mesh_instances.classic_triangles`: less of either draws less.
#[test]
fn a_lower_limit_draws_fewer() {
    let Some((device, queue)) = gpu() else { return };
    let scene_of = |clusters| scene(&device, scattered(200_000, 120.0), clusters, 0.0);
    let run = |clusters: bool, limits: MeshSetLimits| {
        let mut cull = SetCull::new(&device);
        cull.limit(&device, limits);
        scene_of(clusters).run(&device, &queue, &mut cull, 6)
    };
    let shipped = MeshSetLimits::default();
    let few = MeshSetLimits {
        instances: 20_000,
        ..shipped
    };
    let [all, less] = [shipped, few].map(|limits| run(true, limits));
    assert!(less[word::DRAWN] < all[word::DRAWN], "{less:?} of {all:?}");
    let light = MeshSetLimits {
        classic_triangles: 1_000,
        ..shipped
    };
    let [all, less] = [shipped, light].map(|limits| run(false, limits));
    assert!(less[word::DRAWN] < all[word::DRAWN], "{less:?} of {all:?}");
}

/// Past the triangle budget the largest on screen stay, and a still view keeps the same ones every
/// frame: chosen by which lane came first, whole meshes flicker in and out.
#[test]
fn a_full_triangle_budget_keeps_the_largest_and_the_same_ones() {
    let Some((device, queue)) = gpu() else { return };
    let scene = scene(&device, scattered(200_000, 120.0), false, 0.0);
    let budget = 5_000;
    let limits = MeshSetLimits {
        classic_triangles: budget,
        ..Default::default()
    };
    let mut cull = SetCull::new(&device);
    cull.limit(&device, limits);
    let mut kept = || {
        let words = scene.run(&device, &queue, &mut cull, 6);
        let bytes = u64::from(words[word::ROWS_ASKED])
            * std::mem::size_of::<helio_mesh_api::GpuInstanceData>() as u64;
        let rows: Vec<helio_mesh_api::GpuInstanceData> =
            read(&device, &queue, &cull.buffers.rows, bytes);
        let mut kept: Vec<[u32; 16]> = rows.iter().map(|row| row.model.map(f32::to_bits)).collect();
        kept.sort_unstable();
        (words, kept)
    };
    let (words, first) = kept();
    assert!(words[word::OVER_BUDGET] > 0, "{words:?}");
    let drawn = words[word::CLASSIC_TRIANGLES];
    assert!(
        (budget * 9 / 10..=budget * 11 / 10).contains(&drawn),
        "{drawn} of {budget}"
    );
    for _ in 0..4 {
        assert!(kept().1 == first, "a still view drew other instances");
    }
    // Widths fall with distance: nothing kept is much smaller on screen than anything left out.
    let eye = Vec3::new(0.0, 12.0, 60.0);
    let forward = (Vec3::new(10.0, 0.0, 0.0) - eye).normalize();
    let (min, max) = (
        Vec3::from(scene.row.mesh_min),
        Vec3::from(scene.row.mesh_max),
    );
    let width = |m: Mat4| {
        let axis = |i: usize| m.col(i).truncate() * ((max - min) * 0.5)[i];
        let half = axis(0).abs() + axis(1).abs() + axis(2).abs();
        let nearest =
            forward.dot(m.transform_point3((min + max) * 0.5) - eye) - forward.abs().dot(half);
        half.length() / nearest.max(0.1)
    };
    // Each is there once a section.
    let kept: Vec<f32> = first
        .iter()
        .step_by(SECTIONS as usize)
        .map(|m| width(Mat4::from_cols_array(&m.map(f32::from_bits))))
        .collect();
    let smallest = kept.iter().copied().fold(f32::MAX, f32::min);
    let larger = |widths: &mut dyn Iterator<Item = f32>, than: f32| {
        widths.filter(|width| *width > than).count()
    };
    let seen = larger(
        &mut scene
            .records
            .iter()
            .filter_map(|r| scene.seen(r, -0.01))
            .map(width),
        smallest * 1.25,
    );
    let drawn = larger(&mut kept.iter().copied(), smallest * 1.24);
    assert!(
        seen > 100 && seen <= drawn,
        "{seen} are clearly larger than the smallest drawn, {drawn} of them drawn"
    );
}

#[test]
fn what_finds_no_room_is_counted_and_the_rest_is_drawn() {
    let Some((device, queue)) = gpu() else { return };
    for clusters in [true, false] {
        let scene = scene(&device, scattered(200_000, 120.0), clusters, 0.0);
        let mut cull = SetCull::new(&device);
        cull.most = Capacity::START;
        let words = scene.run(&device, &queue, &mut cull, 6);
        assert!(cull.lost() > 0, "told: {words:?}");
        assert_eq!(cull.buffers.capacity, Capacity::START, "the bound holds");
        let count: Vec<u32> = read(&device, &queue, &cull.buffers.count, 16);
        assert!(count
            .iter()
            .all(|count| *count <= Capacity::START.instances));
        assert!(words[word::DRAWN] > 0);
        if !clusters {
            let draws: Vec<[u32; 5]> = read(&device, &queue, &cull.buffers.draws, 4 * 20);
            assert!(
                draws
                    .iter()
                    .all(|draw| draw[4] + draw[1] <= Capacity::START.classic_rows),
                "{draws:?}"
            );
        }
    }
}
