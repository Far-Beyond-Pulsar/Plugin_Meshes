//! Headless GPU test: the compute cull on the synthetic DAG must select the
//! same (instance, cluster, bin) set as the CPU reference, including page
//! requests, frustum culling, two-phase deferral and bin overflow handling.
//! The synthetic DAG is written in the REAL page format and read through the
//! real `helio-vg-stream` bindings. Skips when no adapter is available.

mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use common::{bounds_of, build, SynthDag};
use helio_core::graph::ports::{Io, Port, PortDecl, Texture};
use helio_core::{
    CommandRecorder, GpuCameraUniforms, PassContext, PortReads, RenderGraph, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_frame_api::depth::HIZ;
use helio_pass_vg_bvh::gpu_types::{GpuBvhHeader, GpuBvhNode, NODE_LEAF_BIT};
use helio_pass_vg_cull::reference::{choose_bin, select_clusters, RefBox, RefInstance, RefView};
use helio_pass_vg_cull::{
    pyramid, run_columns, state, stats, stats_ext, TileValve, TileValveSample, VgCullConfig,
    VgCullCore, VgCullDemand, VgCullEarlyPass, VgCullFrame, VgCullInputs, VgCullShare, BIN_COUNT,
    BIN_SW, BIN_SW_MASKED, FADE_ONE, MAX_BIN_CAPACITY, QUEUE_DEMAND_CEILING, TILE_WORDS,
};
use helio_vg_format::*;
use helio_vg_stream::feedback::{self, FeedbackLayout};
use helio_vg_stream::{VgStreamBuffers, PAGE_NOT_RESIDENT};

const W: u32 = 1920;
const H: u32 = 1080;
const FOV: f32 = std::f32::consts::FRAC_PI_3; // 60 degrees

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let mut adapter = None;
    // `HELIO_TEST_FALLBACK_ADAPTER` set: the software adapter only.
    let order = if std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some() {
        [true, true]
    } else {
        [false, true]
    };
    for force_fallback_adapter in order {
        if let Ok(a) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter,
            apply_limit_buckets: false,
        })) {
            adapter = Some(a);
            break;
        }
    }
    let adapter = adapter?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vg-cull test"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    if device.limits().max_storage_buffers_per_shader_stage < helio_pass_vg_cull::STORAGE_BUFFERS {
        eprintln!(
            "skipping: adapter has fewer than {} storage buffers per stage",
            helio_pass_vg_cull::STORAGE_BUFFERS
        );
        return None;
    }
    device.on_uncaptured_error(std::sync::Arc::new(|e| {
        panic!("GPU validation error: {e:?}")
    }));
    Some(Gpu { device, queue })
}

fn buf<T: bytemuck::Pod>(g: &Gpu, label: &str, data: &[T]) -> wgpu::Buffer {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let b = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (bytes.len() as u64).max(16).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        g.queue.write_buffer(&b, 0, bytes);
    }
    b
}

fn read_words(g: &Gpu, src: &wgpu::Buffer, words: u64) -> Vec<u32> {
    let staging = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: words * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, words * 4);
    g.queue.submit([enc.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let v = {
        let view = staging.slice(..).get_mapped_range().expect("mapped");
        bytemuck::cast_slice::<u8, u32>(&view).to_vec()
    };
    staging.unmap();
    v
}

/// A `StaticObjectRow` (60 words): the cull reads `transform` (words 4..20), the
/// instance BVH `mesh_generation` (1) and `bounds` (48..52).
fn object_row(m: [f32; 16], bounds: [f32; 4]) -> [u32; 60] {
    let mut w = [0u32; 60];
    w[1] = 1; // mesh_generation: live row (the instance BVH skips dead rows)
    for i in 0..4 {
        w[48 + i] = bounds[i].to_bits();
    }
    for i in 0..16 {
        w[4 + i] = m[i].to_bits();
        w[20 + i] = m[i].to_bits();
    }
    w
}

struct Scene {
    dag: SynthDag,
    resident: Vec<bool>,
    instances: Vec<RefInstance>,
}

struct Resources {
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
    pool: wgpu::Buffer,
    residency: wgpu::Buffer,
    nodes: wgpu::Buffer,
    group_refs: wgpu::Buffer,
    headers: wgpu::Buffer,
    bases: wgpu::Buffer,
    quant: wgpu::Buffer,
    feedback: wgpu::Buffer,
    layout: FeedbackLayout,
    bvh_nodes: wgpu::Buffer,
    bvh_header: wgpu::Buffer,
    bvh_items: wgpu::Buffer,
    camera: wgpu::Buffer,
    page_count: u32,
    resident: Vec<bool>,
    instance_count: u32,
    /// The scene's `materials` table; `Some` turns on alpha-mask routing.
    materials: Option<wgpu::Buffer>,
}

impl Resources {
    fn inputs(&self) -> VgCullInputs<'_> {
        VgCullInputs {
            instances: &self.instances,
            objects: &self.objects,
            stream: VgStreamBuffers {
                page_pool: &self.pool,
                residency: &self.residency,
                nodes: &self.nodes,
                group_refs: &self.group_refs,
                asset_headers: &self.headers,
                asset_bases: &self.bases,
                asset_quant: &self.quant,
                feedback: &self.feedback,
            },
            tree: Some(helio_pass_vg_cull::VgCullTree {
                nodes: &self.bvh_nodes,
                header: &self.bvh_header,
                items: &self.bvh_items,
            }),
            materials: self.materials.as_ref(),
            instance_count: self.instance_count,
            demand: VgCullDemand::default(),
            remaps: None,
            published_objects: None,
            composed_parts: None,
            poses: None,
            classic_while_compiling: false,
            first_seeded: self.instance_count,
            instance_count_words: None,
        }
    }

    /// Clear the feedback buffer (a new readback epoch).
    fn reset_feedback(&self, g: &Gpu) {
        g.queue.write_buffer(
            &self.feedback,
            0,
            &vec![0; self.layout.total_bytes() as usize],
        );
    }
}

/// The scene's asset header as the production store uploads it.
fn asset_header(s: &Scene) -> GpuAssetHeader {
    let header = GpuAssetHeader {
        root_node: s.dag.root_node,
        node_count: s.dag.nodes.len() as u32,
        group_count: s.dag.group_refs.len() as u32,
        page_count: s.dag.page_count() as u32,
        cluster_count: s.dag.clusters.len() as u32,
        root_page_count: 1,
        ..Default::default()
    };
    helio_vg_format::gpu_header(header, &s.dag.nodes, &s.dag.group_refs)
}

/// The synthetic DAG as real pages: pool slot == page id, each page holds
/// a `PageHeader` and the group's `GpuCluster` records.
fn pool_bytes(dag: &SynthDag) -> Vec<u8> {
    let mut pool = vec![0u8; dag.page_count() * PAGE_BYTES as usize];
    for (p, r) in dag.group_refs.iter().enumerate() {
        let base = p * PAGE_BYTES as usize;
        let hdr = PageHeader {
            magic: PAGE_MAGIC,
            version: FORMAT_VERSION,
            page_id: p as u32,
            cluster_count: r.cluster_count(),
            clusters_offset: 32,
            ..Default::default()
        };
        pool[base..base + 32].copy_from_slice(bytemuck::bytes_of(&hdr));
        for i in 0..r.cluster_count() {
            let c = dag.clusters[(dag.page_first_slot[p] + i) as usize];
            let at = base + hdr.cluster_offset(i);
            pool[at..at + 64].copy_from_slice(bytemuck::bytes_of(&c));
            let at = base + hdr.bounds_offset(i);
            pool[at..at + 28].copy_from_slice(bytemuck::bytes_of(&common::bounds_of(&c)));
        }
    }
    pool
}

fn upload(g: &Gpu, s: &Scene) -> Resources {
    let n = s.instances.len() as u32;
    let inst: Vec<GpuVgInstance> = s.instances.iter().map(|i| i.inst).collect();
    let mut rows = Vec::new();
    for (i, r) in s.instances.iter().enumerate() {
        // Rows are addressed through `object_row`; keep them in order.
        assert_eq!(r.inst.object_row as usize, i);
        let m = r.matrix;
        rows.extend_from_slice(&object_row(m, [m[12], m[13], m[14], 300.0 * r.scale()]));
    }
    let residency: Vec<u32> = (0..s.dag.page_count())
        .map(|p| {
            if s.resident[p] {
                p as u32
            } else {
                PAGE_NOT_RESIDENT
            }
        })
        .collect();
    // One batch leaf covering every instance with a generous AABB.
    let bvh_node = GpuBvhNode {
        min: [-1.0e4; 3],
        a: NODE_LEAF_BIT | n,
        max: [1.0e4; 3],
        b: 0,
    };
    let bvh_header = GpuBvhHeader {
        root_node: 0,
        node_count: 1,
        leaf_count: 1,
        instance_count: n,
        ..GpuBvhHeader::empty()
    };
    let items: Vec<u32> = (0..n).collect();
    let layout = FeedbackLayout::new(s.dag.page_count() as u32);
    let feedback = buf(g, "feedback", &vec![0u32; layout.words as usize]);
    Resources {
        instances: buf(g, "instances", &inst),
        objects: buf(g, "objects", &rows),
        pool: buf(g, "pool", &pool_bytes(&s.dag)),
        residency: buf(g, "residency", &residency),
        nodes: buf(g, "nodes", &s.dag.nodes),
        group_refs: buf(g, "group_refs", &s.dag.group_refs),
        headers: buf(g, "headers", &[asset_header(s)]),
        bases: buf(g, "bases", &[[0u32, 0, 0, 1]]),
        quant: buf(
            g,
            "quant",
            &[GpuAssetQuant {
                origin: [0.0; 3],
                step: 1.0,
            }],
        ),
        feedback,
        layout,
        bvh_nodes: buf(g, "bvh_nodes", &[bvh_node]),
        bvh_header: buf(g, "bvh_header", &[bvh_header]),
        bvh_items: buf(g, "bvh_items", &items),
        camera: g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: 2 * std::mem::size_of::<GpuCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        page_count: s.dag.page_count() as u32,
        resident: s.resident.clone(),
        instance_count: n,
        materials: None,
    }
}

fn set_camera(g: &Gpu, r: &Resources, eye: [f32; 3]) -> RefView {
    let eye_v = glam::Vec3::from(eye);
    let view = glam::camera::rh::view::look_at_mat4(
        eye_v,
        glam::Vec3::new(eye[0], 0.0, 0.0),
        glam::Vec3::Y,
    );
    let proj = helio_core::depth::perspective(FOV, W as f32 / H as f32, 0.1);
    let cam = GpuCameraUniforms::new(view, proj, eye_v, 0.1, 1.0e6, 0, [0.0, 0.0], proj * view);
    g.queue
        .write_buffer(&r.camera, 0, bytemuck::cast_slice(&[cam, cam]));
    RefView {
        view: view.to_cols_array(),
        proj_y: proj.y_axis.y,
        near: 0.1,
        screen_height: H as f32,
    }
}

type Item = (u32, u32, u32); // instance, cluster slot, bin

struct PhaseOut {
    items: BTreeSet<Item>,
    /// (first, count) per bin.
    ranges: Vec<(u32, u32)>,
    state: Vec<u32>,
}

fn collect(g: &Gpu, core: &VgCullCore, res: &Resources, phase: usize) -> (PhaseOut, Vec<u32>) {
    let b = core.buffers();
    let st = read_words(g, &b.state, state::WORDS as u64);
    let vis = read_words(g, &b.visible, BIN_COUNT as u64 * b.bin_capacity as u64 * 2);
    let mut items = BTreeSet::new();
    let mut ranges = Vec::new();
    for bin in 0..BIN_COUNT as usize {
        let o = state::RANGES as usize + phase * BIN_COUNT as usize * 2 + bin * 2;
        let (first, count) = (st[o], st[o + 1]);
        ranges.push((first, count));
        for k in 0..count {
            let e = (first + k) as usize * 2;
            assert!(
                items.insert((vis[e], vis[e + 1], bin as u32)),
                "duplicate (instance, cluster) in bin {bin}"
            );
        }
    }
    let req = requests(g, res).into_iter().map(|(page, _)| page).collect();
    (
        PhaseOut {
            items,
            ranges,
            state: st,
        },
        req,
    )
}

fn expected(s: &Scene, v: &RefView, tau: f32, mode: VgMode) -> (BTreeSet<Item>, BTreeSet<u32>) {
    let mut items = BTreeSet::new();
    let mut pages = BTreeSet::new();
    let slots = s.dag.slots(&s.resident);
    let (lookup, bounds) = (s.dag.lookup(), s.dag.bounds());
    let asset = s.dag.asset(&slots, &lookup, &bounds);
    for (i, inst) in s.instances.iter().enumerate() {
        if inst.matrix[12].abs() > 5000.0 {
            continue; // outside the frustum: culled on the GPU
        }
        let sel = select_clusters(&asset, v, tau, inst);
        for slot in sel.drawn {
            let c = &s.dag.clusters[s.dag.index_of(slot)];
            let edge = VgCullConfig::default().sw_edge_px;
            let bin = choose_bin(v, inst, c, &common::bounds_of(c), mode, edge);
            items.insert((i as u32, slot, bin));
        }
        pages.extend(sel.requested_pages);
    }
    (items, pages)
}

fn scene(resident_root_only: bool) -> Scene {
    let dag = build(64, true);
    let resident = if resident_root_only {
        dag.close_upward(
            &(0..dag.page_count())
                .map(|p| p == dag.root_group())
                .collect::<Vec<_>>(),
        )
    } else {
        vec![true; dag.page_count()]
    };
    let flags = INST_ENABLED;
    let mk = |t: [f32; 3], s: f32, lod: f32, row: u32| {
        RefInstance::translated_scaled(
            t,
            s,
            GpuVgInstance {
                asset_slot: 0,
                flags,
                lod_error_scale: lod,
                object_row: row,
            },
        )
    };
    Scene {
        dag,
        resident,
        instances: vec![
            mk([-150.0, 0.0, 0.0], 1.0, 1.0, 0),
            mk([0.0, 0.0, 0.0], 2.0, 0.5, 1),
            // Far outside the frustum: must contribute nothing.
            mk([20000.0, 0.0, 0.0], 1.0, 1.0, 2),
        ],
    }
}

fn run_phase(g: &Gpu, core: &mut VgCullCore, r: &Resources, phase: u32) {
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut rec = CommandRecorder::from_encoder(&mut enc);
        core.record_phase(
            &mut rec,
            &g.device,
            &g.queue,
            &r.camera,
            &r.inputs(),
            None,
            phase,
        );
    }
    g.queue.submit([enc.finish()]);
}

fn begin(g: &Gpu, core: &mut VgCullCore, r: &Resources) {
    begin_with(g, core, r, VgCullDemand::default());
}

/// [`begin`] for a frame that names what it can ask of the cull.
fn begin_with(g: &Gpu, core: &mut VgCullCore, r: &Resources, demand: VgCullDemand) {
    core.begin_frame(
        &g.device,
        &g.queue,
        &VgCullFrame {
            width: W,
            height: H,
        },
        &VgCullInputs {
            demand,
            ..r.inputs()
        },
    );
}

/// Run one frame with the camera far away from everything, so the hysteresis
/// memory (last frame's refined groups, SW/HW classes) is empty for the next one:
/// the tests that compare against the stateless reference start from it.
fn flush_history(g: &Gpu, core: &mut VgCullCore, r: &Resources) {
    set_camera(g, r, [1.0e7, 0.0, 300.0]);
    begin(g, core, r);
    run_phase(g, core, r, 0);
    if core.config.two_phase_occlusion {
        run_phase(g, core, r, 1);
    }
}

fn check_args(out: &PhaseOut, phase: usize, bin_capacity: u32) {
    let a = state::ARGS as usize + phase * state::ARGS_PHASE_WORDS as usize;
    for b in 0..BIN_SW as usize {
        let (first, count) = out.ranges[b];
        assert_eq!(
            &out.state[a + b * 4..a + b * 4 + 4],
            &[
                helio_pass_vg_cull::hw_bin_vertex_count(b as u32),
                count,
                0,
                0
            ],
            "hw draw args bin {b} (the base is the range word, not first_instance)"
        );
        assert_eq!(
            first / bin_capacity,
            b as u32,
            "bin {b} range lies in its region"
        );
    }
    for b in [BIN_SW as usize, BIN_SW_MASKED as usize] {
        let o = a + b * 4;
        let n = out.ranges[b].1;
        let w = helio_pass_vg_cull::SW_GROUP_WIDTH;
        assert_eq!(
            &out.state[o..o + 3],
            &[n.min(w), n.div_ceil(w), 1],
            "dispatch args bin {b}"
        );
    }
}

fn triangle_count(s: &Scene, items: &BTreeSet<Item>) -> u32 {
    items
        .iter()
        .map(|&(_, slot, _)| s.dag.clusters[s.dag.index_of(slot)].counts_material & 0xff)
        .sum()
}

/// The runs of a graph build compile one set of cull pipelines, whatever each
/// is configured for; a cull made alone has its own.
#[test]
fn culls_of_one_share_use_one_set_of_pipelines() {
    let Some(g) = gpu() else { return };
    let share = VgCullShare::default();
    let first = VgCullCore::new_sharing(&g.device, VgCullConfig::default(), &share);
    let second = VgCullCore::new_sharing(
        &g.device,
        VgCullConfig {
            current_hiz: true,
            ..VgCullConfig::default()
        },
        &share,
    );
    assert!(first.shares_pipelines_with(&second));
    let alone = VgCullCore::new(&g.device, VgCullConfig::default());
    assert!(!first.shares_pipelines_with(&alone));
}

#[test]
fn distance_reduces_gpu_triangles_and_history_does_not_pin_fine_lod() {
    let Some(g) = gpu() else {
        return;
    };
    // Exercise both traversal paths, and move back toward the object after
    // retreating. Scaling object and camera together must preserve the cut.
    for two_phase in [false, true] {
        let mut baseline = Vec::new();
        for scale in [1.0, 0.01, 10.0] {
            let mut s = scene(false);
            s.instances = vec![RefInstance::translated_scaled(
                [-63.0 * scale, 0.0, 0.0],
                scale,
                GpuVgInstance {
                    asset_slot: 0,
                    flags: INST_ENABLED,
                    lod_error_scale: 1.0,
                    object_row: 0,
                },
            )];
            let r = upload(&g, &s);
            let mut core = VgCullCore::new(
                &g.device,
                VgCullConfig {
                    two_phase_occlusion: two_phase,
                    initial_bin_capacity: 4096,
                    tau_px: 1.0,
                    ..Default::default()
                },
            );
            let mut counts = Vec::new();
            for distance in [300.0, 1000.0, 3000.0, 10000.0, 100000.0, 300.0] {
                flush_history(&g, &mut core, &r);
                let v = set_camera(&g, &r, [0.0, 0.0, distance * scale]);
                begin(&g, &mut core, &r);
                run_phase(&g, &mut core, &r, 0);
                let (early, _) = collect(&g, &core, &r, 0);
                let mut items = early.items;
                let state = if two_phase {
                    run_phase(&g, &mut core, &r, 1);
                    let (late, _) = collect(&g, &core, &r, 1);
                    assert!(
                        items.is_disjoint(&late.items),
                        "phases must not double draw"
                    );
                    items.extend(late.items);
                    late.state
                } else {
                    early.state
                };
                let (want, _) = expected(&s, &v, 1.0, VgMode::Auto);
                assert_eq!(
                    items, want,
                    "distance={distance} scale={scale} two_phase={two_phase}"
                );
                let triangles = triangle_count(&s, &items);
                assert_eq!(
                    state[(state::STATS + stats::TRIANGLES) as usize],
                    triangles,
                    "title counter must equal emitted triangles across both phases"
                );
                assert_eq!(state[(state::STATS + stats::VISIBLE_OVERFLOW) as usize], 0);
                assert!(triangles > 0, "distance must simplify, not lose the object");
                counts.push(triangles);
            }
            assert!(counts[..5].windows(2).all(|w| w[1] <= w[0]), "{counts:?}");
            assert!(
                counts[4] * 8 < counts[0],
                "distant geometry must be substantially cheaper: {counts:?}"
            );
            assert_eq!(counts[0], counts[5], "returning near restores fine detail");
            if baseline.is_empty() {
                baseline = counts.clone();
            }
            assert_eq!(
                counts, baseline,
                "world units must not change projected LOD"
            );
            eprintln!("GPU distance sweep: two_phase={two_phase} scale={scale}: {counts:?}");

            // Move the camera sideways, preserving its direction, until every
            // object/cluster is outside the frustum. Counters must reset too.
            set_camera(&g, &r, [1.0e6 * scale, 0.0, 300.0 * scale]);
            begin(&g, &mut core, &r);
            run_phase(&g, &mut core, &r, 0);
            let (early, _) = collect(&g, &core, &r, 0);
            assert!(early.items.is_empty());
            if two_phase {
                run_phase(&g, &mut core, &r, 1);
            }
            let (last, _) = collect(&g, &core, &r, u32::from(two_phase) as usize);
            assert!(last.items.is_empty());
            assert_eq!(last.state[(state::STATS + stats::TRIANGLES) as usize], 0);
        }
    }
}

#[test]
fn single_phase_matches_the_reference_over_taus_and_residencies() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    for root_only in [false, true] {
        let s = scene(root_only);
        let r = upload(&g, &s);
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                // The reference is the stateless cut, requesting only what the
                // cut needs: no overdraw valve, no prefetch band.
                tile_density_limit: 0.0,
                prefetch_factor: 1.0,
                ..Default::default()
            },
        );
        for dist in [300.0f32, 700.0] {
            let v = set_camera(&g, &r, [31.0, 0.0, dist]);
            for tau in [0.01f32, 0.5, 2.0, 6.0, 20.0, 100.0, 1.0e5] {
                core.config.tau_px = tau;
                flush_history(&g, &mut core, &r);
                set_camera(&g, &r, [31.0, 0.0, dist]);
                r.reset_feedback(&g);
                begin(&g, &mut core, &r);
                run_phase(&g, &mut core, &r, 0);
                let (out, req) = collect(&g, &core, &r, 0);
                let (want, want_pages) = expected(&s, &v, tau, VgMode::Auto);
                assert_eq!(
                    out.items, want,
                    "root_only={root_only} dist={dist} tau={tau}: GPU != reference"
                );
                check_args(&out, 0, core.buffers().bin_capacity);
                let got_pages: BTreeSet<u32> = req.iter().copied().collect();
                assert_eq!(got_pages.len(), req.len(), "requests are deduplicated");
                assert_eq!(got_pages, want_pages, "page requests, tau={tau}");
                let stat = |i: u32| out.state[(state::STATS + i) as usize];
                assert_eq!(stat(stats::JOB_OVERFLOW), 0);
                assert_eq!(stat(stats::VISIBLE_OVERFLOW), 0);
                assert_eq!(stat(stats::EMITTED) as usize, want.len());
            }
        }
    }
}

/// A group whose clusters are all refined is left out as a whole: what is drawn and which pages are
/// asked for stay the same as when each cluster is tested, with the overdraw limit acting or not.
#[test]
fn a_group_of_refined_clusters_is_left_out_whole() {
    let Some(g) = gpu() else {
        return;
    };
    for (finest_out, limit) in [(false, 0.0f32), (true, 0.0), (false, 0.5)] {
        let mut s = scene(false);
        if finest_out {
            for page in s.dag.consumer_group[..s.dag.leaf_count].iter().flatten() {
                s.resident[*page as usize] = false;
            }
        }
        let whole = upload(&g, &s);
        for r in &mut s.dag.group_refs {
            *r = GpuGroupRef::new(r.page_id, r.first_cluster(), r.cluster_count());
        }
        let each = upload(&g, &s);
        let taus = [0.05f32, 0.5, 2.0, 8.0];
        let run = |r: &Resources| {
            let config = VgCullConfig {
                tile_density_limit: limit,
                ..stability_config()
            };
            let mut core = VgCullCore::new(&g.device, config);
            let mut frames = Vec::new();
            for tau in taus {
                core.config.tau_px = tau;
                flush_history(&g, &mut core, r);
                for d in [300.0, 340.0, 380.0] {
                    let (out, _) = frame_at(&g, &mut core, r, [31.0, 0.0, d]);
                    let words = read_words(&g, &r.feedback, u64::from(r.layout.words));
                    let asked: BTreeSet<u32> = feedback::decode(&words, r.page_count)
                        .wanted
                        .iter()
                        .map(|w| w.0)
                        .collect();
                    let tested = out.state[stats_index(stats::CLUSTERS_TESTED)];
                    frames.push((
                        format!("finest_out={finest_out} limit={limit} tau={tau} distance={d}"),
                        out.items,
                        asked,
                        tested,
                    ));
                }
            }
            frames
        };
        let mut saved = 0;
        for ((what, drawn, asked, tested), (_, drawn_each, asked_each, tested_each)) in
            run(&whole).into_iter().zip(run(&each))
        {
            assert!(!drawn.is_empty(), "{what}");
            assert_eq!(drawn, drawn_each, "{what}: drawn");
            assert_eq!(asked, asked_each, "{what}: asked for");
            assert!(
                tested <= tested_each,
                "{what}: tested {tested} of {tested_each}"
            );
            saved += tested_each - tested;
        }
        assert!(
            saved > 0,
            "finest_out={finest_out} limit={limit}: no group was left out"
        );
        eprintln!("finest_out={finest_out} limit={limit}: {saved} cluster tests saved");
    }
}

/// Close to one end of a mesh, `ask_in_view` leaves out the finest pages of what lies outside the
/// view and says how many; a margin brings back those beside it; the default asks for all.
#[test]
fn only_what_is_in_the_view_asks_for_its_finer_page() {
    let Some(g) = gpu() else {
        return;
    };
    let mut s = scene(false);
    s.instances.truncate(1);
    let leaves = s.dag.leaf_count;
    let finest: BTreeSet<u32> = s.dag.consumer_group[..leaves]
        .iter()
        .flatten()
        .copied()
        .collect();
    for page in &finest {
        s.resident[*page as usize] = false;
    }
    let r = upload(&g, &s);
    // The mesh's groups lie side by side, 8 wide; the first ends at the eye's x + 8.
    let (eye, dist) = (-150.0f32, 12.0f32);
    let run = |ask_in_view: Option<f32>| {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                tile_density_limit: 0.0,
                prefetch_factor: 1.0,
                tau_px: 0.01,
                ask_in_view,
                ..Default::default()
            },
        );
        flush_history(&g, &mut core, &r);
        set_camera(&g, &r, [eye, 0.0, dist]);
        r.reset_feedback(&g);
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let words = read_words(&g, &r.feedback, u64::from(r.layout.words));
        let asked = feedback::decode(&words, r.page_count);
        (
            asked.wanted.iter().map(|w| w.0).collect::<BTreeSet<u32>>(),
            asked.left_out as usize,
        )
    };
    let ((all, none_out), (view, view_out), (wide, wide_out)) =
        (run(None), run(Some(0.0)), run(Some(0.25)));
    assert!(
        !all.is_disjoint(&finest) && none_out == 0,
        "{all:?}, {none_out} left out by default"
    );
    assert!(
        view.is_subset(&wide) && wide.is_subset(&all),
        "{view:?} {wide:?} {all:?}"
    );
    assert!(
        view.len() < wide.len(),
        "the margin asks for more: {view:?} {wide:?}"
    );
    assert_eq!(
        (view.len() + view_out, wide.len() + wide_out),
        (all.len(), all.len()),
        "every page is asked for or counted"
    );
    // What is wholly inside the picture is asked for.
    let slope = (FOV * 0.5).tan() * W as f32 / H as f32;
    for &page in all.intersection(&finest) {
        let [x, _, _, radius] = s.dag.clusters[s.dag.produced_by[page as usize][0] as usize].sphere;
        if (x - 150.0 - eye).abs() + radius < slope * (dist - radius) {
            assert!(view.contains(&page), "page {page} is in the view");
        }
    }
    assert!(!view.is_disjoint(&finest));
}

#[test]
fn modes_and_tier_locks_route_to_the_right_bins() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            ..Default::default()
        },
    );
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    for mode in [VgMode::Auto, VgMode::ForceHwRaster] {
        core.config.mode = mode;
        core.config.tau_px = 2.0;
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let (out, _) = collect(&g, &core, &r, 0);
        let (want, _) = expected(&s, &v, 2.0, mode);
        assert_eq!(out.items, want, "{mode:?}");
        if mode == VgMode::ForceHwRaster {
            assert!(
                out.items.iter().all(|i| i.2 < 4),
                "ForceHwRaster leaves only hw bins"
            );
        }
    }
    // Off: nothing at all.
    core.config.mode = VgMode::Off;
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    assert!(out.items.is_empty());
}

#[test]
fn two_phase_defers_new_work_then_replays_history() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            initial_bin_capacity: 4096,
            tau_px: 2.0,
            ..Default::default()
        },
    );
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    assert!(!want.is_empty());

    // Frame 1: nothing was visible before, so phase 0 draws nothing and phase
    // 1 (no Hi-Z hook wired: no occlusion) draws everything.
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (p0, _) = collect(&g, &core, &r, 0);
    assert!(p0.items.is_empty(), "phase 0 of a cold frame draws nothing");
    run_phase(&g, &mut core, &r, 1);
    let (p1, _) = collect(&g, &core, &r, 1);
    assert_eq!(p1.items, want);
    check_args(&p1, 1, core.buffers().bin_capacity);
    assert!(p1.state[(state::STATS + stats::DEFERRED) as usize] > 0);

    // Frame 2: the same set is last frame's visible set, so phase 0 redraws
    // it all and phase 1 has nothing left.
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (p0, _) = collect(&g, &core, &r, 0);
    assert_eq!(p0.items, want, "phase 0 replays the previous visible set");
    run_phase(&g, &mut core, &r, 1);
    let (p1, _) = collect(&g, &core, &r, 1);
    assert!(p1.items.is_empty(), "phase 1 draws only the delta");
    // Phase-1 ranges start after phase 0's.
    for b in 0..BIN_COUNT as usize {
        assert_eq!(p1.ranges[b].0, p0.ranges[b].0 + p0.ranges[b].1);
    }
}

#[test]
fn bin_overflow_is_contained_and_capacity_grows() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 16,
            tau_px: 0.01,
            ..Default::default()
        },
    );
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 0.01, VgMode::Auto);
    let start_cap = core.buffers().bin_capacity;
    assert_eq!(start_cap, 16);
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    assert!(out.state[(state::STATS + stats::VISIBLE_OVERFLOW) as usize] > 0);
    assert!(out.items.len() < want.len());
    assert!(out.ranges.iter().all(|r| r.1 <= start_cap));
    // The stats read-back (mapped on the next frame, delivered the one after)
    // grows the bins; then the full set fits.
    for _ in 0..3 {
        begin(&g, &mut core, &r);
        g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        run_phase(&g, &mut core, &r, 0);
    }
    begin(&g, &mut core, &r);
    assert!(core.buffers().bin_capacity > start_cap, "bins grew lazily");
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    assert_eq!(out.items, want);
}

fn hiz_texture(g: &Gpu, value: f32) -> wgpu::TextureView {
    let mips = helio_pass_vg_cull_mips(W, H);
    let tex = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test hiz"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    for m in 0..mips {
        let (w, h) = ((W >> m).max(1), (H >> m).max(1));
        let data = vec![value; (w * h) as usize];
        g.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: m,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }
    tex.create_view(&Default::default())
}

fn helio_pass_vg_cull_mips(w: u32, h: u32) -> u32 {
    (u32::BITS - w.max(h).leading_zeros()).max(1)
}

#[test]
fn late_phase_hiz_occlusion_drops_hidden_work_and_keeps_visible_work() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    for (value, occluded) in [(1.0f32, true), (0.0, false)] {
        let hiz = hiz_texture(&g, value);
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                initial_bin_capacity: 4096,
                tau_px: 2.0,
                ..Default::default()
            },
        );
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut rec = CommandRecorder::from_encoder(&mut enc);
            core.record_phase(
                &mut rec,
                &g.device,
                &g.queue,
                &r.camera,
                &r.inputs(),
                Some(&hiz),
                1,
            );
        }
        g.queue.submit([enc.finish()]);
        let (p1, _) = collect(&g, &core, &r, 1);
        if occluded {
            assert!(
                p1.items.is_empty(),
                "everything is behind a near-plane occluder"
            );
            assert!(p1.state[(state::STATS + stats::CULLED_OCCLUSION) as usize] > 0);
        } else {
            assert_eq!(p1.items, want, "an empty Hi-Z occludes nothing");
        }
    }
}

#[test]
fn cone_cull_honours_the_instance_flag() {
    let Some(g) = gpu() else {
        return;
    };
    let mut s = scene(false);
    // Normals point away from the camera (-Z), 30 degree half-angle (cos convention).
    let cone = helio_vg_format::pack_cone([0.0, 0.0, -1.0], 0.866); // cos(30 deg)
    for c in &mut s.dag.clusters {
        c.cone = cone;
    }
    s.instances[0].inst.flags |= helio_vg_format::INST_CONE_CULL;
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            tau_px: 2.0,
            ..Default::default()
        },
    );
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    let (all, _) = expected(&s, &v, 2.0, VgMode::Auto);
    let want: BTreeSet<Item> = all.into_iter().filter(|i| i.0 != 0).collect();
    assert!(!want.is_empty());
    assert_eq!(
        out.items, want,
        "instance 0 is cone culled, instance 1 (no flag) is not"
    );
    assert!(out.state[(state::STATS + stats::CULLED_CONE) as usize] > 0);
}

/// The scene of the cone tests: every cluster faces away from the camera and
/// instance 0 asks for cone culling with `axes` as the columns of its
/// transform's linear part. `world` scales the instances' places and the
/// camera, so a uniform scale of that size keeps the same view.
fn cone_frame(g: &Gpu, axes: [[f32; 3]; 3], world: f32) -> (Scene, RefView, PhaseOut) {
    let mut s = scene(false);
    let cone = helio_vg_format::pack_cone([0.0, 0.0, -1.0], 0.866); // cos(30 deg)
    for c in &mut s.dag.clusters {
        c.cone = cone;
    }
    s.instances[0].inst.flags |= helio_vg_format::INST_CONE_CULL;
    for (column, axis) in axes.iter().enumerate() {
        s.instances[0].matrix[column * 4..column * 4 + 3].copy_from_slice(axis);
    }
    for (i, inst) in s.instances.iter_mut().enumerate() {
        for place in &mut inst.matrix[12..15] {
            *place *= world;
        }
        if i > 0 {
            for k in [0, 5, 10] {
                inst.matrix[k] *= world;
            }
        }
    }
    let r = upload(g, &s);
    let v = set_camera(g, &r, [31.0 * world, 0.0, 400.0 * world]);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            tau_px: 2.0,
            ..Default::default()
        },
    );
    begin(g, &mut core, &r);
    run_phase(g, &mut core, &r, 0);
    let (out, _) = collect(g, &core, &r, 0);
    (s, v, out)
}

/// Every VG instance asks for cone culling; the cull applies it only while the
/// instance transform preserves angles and orientation (`cone_cull_allowed`).
/// A mirrored, non-uniformly scaled or sheared instance with back-facing cones
/// therefore keeps all its clusters.
#[test]
fn cone_cull_is_dropped_where_the_transform_does_not_preserve_angles() {
    let Some(g) = gpu() else {
        return;
    };
    for (name, axes) in [
        (
            "mirrored",
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        (
            "non-uniform",
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
        ),
        // Equal axis lengths and a positive determinant, but not perpendicular.
        (
            "sheared",
            [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
        ),
    ] {
        let (s, v, out) = cone_frame(&g, axes, 1.0);
        // The reference applies no cone test: the whole cut of every instance.
        let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
        assert!(want.iter().any(|i| i.0 == 0));
        assert_eq!(out.items, want, "{name}");
        assert_eq!(
            out.state[(state::STATS + stats::CULLED_CONE) as usize],
            0,
            "{name}"
        );
    }
}

/// f32 rounding of a rotated, uniformly scaled transform does not count as
/// shear, however small or large the scale.
#[test]
fn cone_cull_stays_for_rotated_uniform_scales() {
    let Some(g) = gpu() else {
        return;
    };
    let rotation = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.2, 0.15, 0.3);
    for scale in [0.001f32, 1.0, 1000.0] {
        let m = glam::Mat3::from_quat(rotation) * scale;
        let (_, _, out) = cone_frame(&g, m.to_cols_array_2d(), scale);
        assert!(out.items.iter().all(|i| i.0 != 0), "scale {scale}");
        assert!(out.items.iter().any(|i| i.0 == 1), "scale {scale}");
        assert!(
            out.state[(state::STATS + stats::CULLED_CONE) as usize] > 0,
            "scale {scale}"
        );
    }
}

#[test]
fn instances_through_the_real_gcbvh_match_the_reference() {
    use helio_pass_vg_bvh::{BvhMode, VgBvhPass};
    let Some(g) = gpu() else {
        return;
    };
    // Many instances so the tree has internal nodes: copies of the three
    // scene instances spread along x, plus the far-away one.
    let mut s = scene(false);
    let base = s.instances.clone();
    for k in 1..12 {
        for b in &base[..2] {
            let mut i = *b;
            i.matrix[12] += 400.0 * k as f32;
            i.inst.object_row = s.instances.len() as u32;
            s.instances.push(i);
        }
    }
    let mut r = upload(&g, &s);
    let mut bvh = VgBvhPass::new(&g.device);
    bvh.run_for_testing(
        &g.device,
        &g.queue,
        &r.instances,
        &r.objects,
        BvhMode::Rebuild,
    );
    r.bvh_nodes = bvh.nodes_buffer().clone();
    r.bvh_header = bvh.header_buffer().clone();
    r.bvh_items = bvh.items_buffer().clone();
    let hdr = read_words(&g, &r.bvh_header, 8);
    assert!(
        hdr[1] > 1,
        "expected an interior tree, node_count = {}",
        hdr[1]
    );
    assert_eq!(
        hdr[3],
        s.instances.len() as u32,
        "every instance is in the tree"
    );

    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 8192,
            tau_px: 2.0,
            ..Default::default()
        },
    );
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    r.reset_feedback(&g);
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    // Instances far outside the frustum are culled on the GPU by their BVH
    // bounds; `expected` only drops those beyond 5000 units, so compare the
    // set restricted to instances wholly inside the frustum (x < 260).
    let near = |i: u32| s.instances[i as usize].matrix[12] < 260.0;
    let got: BTreeSet<Item> = out.items.iter().copied().filter(|i| near(i.0)).collect();
    let want: BTreeSet<Item> = want.into_iter().filter(|i| near(i.0)).collect();
    assert!(!want.is_empty());
    assert_eq!(got, want, "BVH-fed cull != reference");
    let far_emitted = out.items.iter().any(|i| !near(i.0));
    assert!(
        !far_emitted || s.instances.len() > 3,
        "far instances are culled by node bounds"
    );
}

#[test]
fn redistributed_frontier_matches_reference_without_lost_or_duplicate_clusters() {
    use helio_pass_vg_bvh::{BvhMode, VgBvhPass};
    let Some(g) = gpu() else {
        return;
    };
    let mut s = scene(false);
    let template = s.instances[0];
    s.instances = (0..128)
        .map(|i| {
            let mut instance = template;
            instance.matrix[12] = (i % 16) as f32 * 3.0 - 24.0;
            instance.matrix[13] = (i / 16) as f32 * 3.0 - 12.0;
            instance.inst.object_row = i;
            instance
        })
        .collect();
    let mut r = upload(&g, &s);
    let mut bvh = VgBvhPass::new(&g.device);
    bvh.run_for_testing(
        &g.device,
        &g.queue,
        &r.instances,
        &r.objects,
        BvhMode::Rebuild,
    );
    r.bvh_nodes = bvh.nodes_buffer().clone();
    r.bvh_header = bvh.header_buffer().clone();
    r.bvh_items = bvh.items_buffer().clone();
    let view = set_camera(&g, &r, [0.0, 0.0, 700.0]);
    let (want, _) = expected(&s, &view, 0.01, VgMode::Auto);
    assert!(want.len() > 4000);
    // One persistent dispatch per phase, any workgroup count, and a job queue
    // from roomy down to the minimum (shares that do not fit stay in the
    // deque): the cut is exact, nothing lost or duplicated.
    for (max_groups, queue_capacity) in [
        (1, 65536),
        (4, 65536),
        (256, 65536),
        (512, 65536),
        (1, 256),
        (256, 256),
        (512, 256),
    ] {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                max_groups,
                two_phase_occlusion: false,
                tau_px: 0.01,
                initial_bin_capacity: 32768,
                initial_queue_capacity: queue_capacity,
                ..Default::default()
            },
        );
        r.reset_feedback(&g);
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let (out, _) = collect(&g, &core, &r, 0);
        let what = format!("groups={max_groups}, queue={queue_capacity}");
        assert_eq!(out.items, want, "{what}");
        let stat = |i: u32| out.state[(state::STATS + i) as usize];
        assert_eq!(stat(stats::JOB_OVERFLOW), 0, "{what}");
        assert_eq!(stat(stats::VISIBLE_OVERFLOW), 0, "{what}");
        assert!(stat(stats::PEAK_QUEUE) <= queue_capacity, "{what}");
        assert_eq!(out.state[state::OUTSTANDING as usize], 0, "{what}");
        if max_groups > 1 {
            assert!(stat(stats::SPILLED) > 0, "{what}: work was never shared");
        }
    }
}

/// The traversal enters the instance tree below its root, one thread a path (`cs_seed`): whatever
/// the tree's depth, and where a leaf is met above the last level, every instance is walked once.
#[test]
fn a_tree_of_any_size_is_entered_without_losing_or_repeating_an_instance() {
    use helio_pass_vg_bvh::{BvhMode, VgBvhPass};
    let Some(g) = gpu() else {
        return;
    };
    let template = scene(false).instances[0];
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            tau_px: 2.0,
            initial_bin_capacity: 32768,
            ..Default::default()
        },
    );
    for count in [1u32, 2, 3, 5, 33, 64, 65, 150] {
        let mut s = scene(false);
        // Ever wider steps: a tree over them is far from balanced.
        s.instances = (0..count)
            .map(|i| {
                let mut instance = template;
                instance.matrix[12] = (i * i) as f32 * 0.002 - 20.0;
                instance.inst.object_row = i;
                instance
            })
            .collect();
        let mut r = upload(&g, &s);
        let mut bvh = VgBvhPass::new(&g.device);
        bvh.run_for_testing(
            &g.device,
            &g.queue,
            &r.instances,
            &r.objects,
            BvhMode::Rebuild,
        );
        r.bvh_nodes = bvh.nodes_buffer().clone();
        r.bvh_header = bvh.header_buffer().clone();
        r.bvh_items = bvh.items_buffer().clone();
        let view = set_camera(&g, &r, [0.0, 0.0, 700.0]);
        let (want, _) = expected(&s, &view, 2.0, VgMode::Auto);
        r.reset_feedback(&g);
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let (out, _) = collect(&g, &core, &r, 0);
        assert_eq!(out.items, want, "{count} instances");
        assert_eq!(
            statx(&out, stats_ext::INSTANCES_WALKED),
            count,
            "{count} instances"
        );
        assert_eq!(out.state[state::OUTSTANDING as usize], 0);
    }
}

/// The two phases share the work through the deferred queue: their cuts are
/// disjoint and together the reference, for any workgroup count and a
/// minimum-size queue, and the queues are left clean for the next frame.
#[test]
fn two_phase_persistent_traversal_splits_the_cut_without_loss() {
    use helio_pass_vg_bvh::{BvhMode, VgBvhPass};
    let Some(g) = gpu() else {
        return;
    };
    let mut s = scene(false);
    let template = s.instances[0];
    s.instances = (0..64)
        .map(|i| {
            let mut instance = template;
            instance.matrix[12] = (i % 8) as f32 * 3.0 - 12.0;
            instance.matrix[13] = (i / 8) as f32 * 3.0 - 12.0;
            instance.inst.object_row = i;
            instance
        })
        .collect();
    let mut r = upload(&g, &s);
    let mut bvh = VgBvhPass::new(&g.device);
    bvh.run_for_testing(
        &g.device,
        &g.queue,
        &r.instances,
        &r.objects,
        BvhMode::Rebuild,
    );
    r.bvh_nodes = bvh.nodes_buffer().clone();
    r.bvh_header = bvh.header_buffer().clone();
    r.bvh_items = bvh.items_buffer().clone();
    for max_groups in [1, 256, 512] {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                max_groups,
                tau_px: 0.05,
                initial_bin_capacity: 32768,
                initial_queue_capacity: 256,
                ..Default::default()
            },
        );
        flush_history(&g, &mut core, &r);
        // The same view each frame, so the hysteresis memory agrees with the
        // stateless reference; frame 0 defers everything (empty history), the
        // later frames replay it in the early phase.
        for frame in 0..3 {
            let view = set_camera(&g, &r, [0.0, 0.0, 700.0]);
            let (want, _) = expected(&s, &view, 0.05, VgMode::Auto);
            r.reset_feedback(&g);
            begin(&g, &mut core, &r);
            run_phase(&g, &mut core, &r, 0);
            let (early, _) = collect(&g, &core, &r, 0);
            run_phase(&g, &mut core, &r, 1);
            let (late, _) = collect(&g, &core, &r, 1);
            let what = format!("groups={max_groups}, frame {frame}");
            assert!(
                early.items.is_disjoint(&late.items),
                "{what}: a cluster drawn in both phases"
            );
            let all: BTreeSet<Item> = early.items.union(&late.items).copied().collect();
            assert_eq!(all, want, "{what}");
            let stat = |i: u32| late.state[(state::STATS + i) as usize];
            assert_eq!(stat(stats::JOB_OVERFLOW), 0, "{what}");
            assert_eq!(late.state[state::OUTSTANDING as usize], 0, "{what}");
            if frame > 0 {
                assert!(!early.items.is_empty(), "{what}: history replayed nothing");
            }
        }
    }
}

/// One `GpuMaterial` row (24 words) with the given flags.
fn material_table(g: &Gpu, flags: u32) -> wgpu::Buffer {
    let mut row = [0u32; 24];
    row[18] = flags;
    buf(g, "materials", &row)
}

fn masked_cull(
    g: &Gpu,
    s: &Scene,
    flags: u32,
    sw_masked: bool,
    cone: bool,
    fit_surface_bins: bool,
) -> (PhaseOut, BTreeSet<(u32, u32)>, Vec<u32>) {
    let mut r = upload(g, s);
    r.materials = Some(material_table(g, flags));
    let v = set_camera(g, &r, [31.0, 0.0, 400.0]);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            tau_px: 2.0,
            sw_masked,
            fit_surface_bins,
            ..Default::default()
        },
    );
    begin(g, &mut core, &r);
    run_phase(g, &mut core, &r, 0);
    let (out, _) = collect(g, &core, &r, 0);
    let (all, _) = expected(s, &v, 2.0, VgMode::Auto);
    let want: BTreeSet<(u32, u32)> = all
        .into_iter()
        .filter(|i| !cone || i.0 != 0)
        .map(|i| (i.0, i.1))
        .collect();
    let args = out.state.clone();
    (out, want, args)
}

/// Each surface family gets the clusters of the one-sided cut, in the class its triangle
/// count asks for, and nothing lands in another family's bins.
#[test]
fn each_surface_family_bins_the_same_clusters_by_their_triangle_count() {
    use helio_pass_vg_cull::{hw_class, BIN_HW, BIN_HW_CUT_OUT, BIN_HW_TWO_SIDED};
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let (cut, two) = (helio_mats::FLAG_ALPHA_TEST, helio_mats::FLAG_DOUBLE_SIDED);
    for (flags, first) in [
        (0, BIN_HW),
        (two, BIN_HW_TWO_SIDED),
        (cut, BIN_HW_CUT_OUT),
        (cut | two, BIN_HW_CUT_OUT),
    ] {
        for sw_masked in [false, true] {
            let (out, want, _) = masked_cull(&g, &s, flags, sw_masked, false, true);
            assert!(!want.is_empty());
            let got: BTreeSet<(u32, u32)> = out.items.iter().map(|i| (i.0, i.1)).collect();
            assert_eq!(
                got, want,
                "flags {flags}: the same clusters, only the bin differs"
            );
            let software = match (flags, sw_masked) {
                (0, _) => Some(BIN_SW),
                (_, true) => Some(BIN_SW_MASKED),
                _ => None,
            };
            let mut classes = BTreeSet::new();
            for &(_, slot, bin) in &out.items {
                if Some(bin) == software {
                    continue;
                }
                let class = hw_class(s.dag.clusters[s.dag.index_of(slot)].tri_count());
                assert_eq!(bin, first + class, "flags {flags}, sw_masked {sw_masked}");
                classes.insert(class);
            }
            if let Some(bin) = software {
                assert!(
                    out.ranges[bin as usize].1 > 0,
                    "the scene has software-class clusters"
                );
            }
            check_args(&out, 0, 4096);
        }
        // Off (`fit_surface_bins`): the same clusters, every cut-out and two-sided one in one bin.
        let (out, want, _) = masked_cull(&g, &s, flags, false, false, false);
        assert_eq!(
            out.items
                .iter()
                .map(|i| (i.0, i.1))
                .collect::<BTreeSet<_>>(),
            want
        );
        if flags != 0 {
            assert!(
                out.items.iter().all(|i| i.2 == BIN_HW_CUT_OUT + 3),
                "flags {flags}"
            );
        }
    }
}

/// `sw_edge_px` moves one-sided clusters alone, `sw_edge_masked_px` cut-out and two-sided ones alone,
/// and what is drawn stays the same.
#[test]
fn each_kind_of_surface_has_its_own_limit_for_the_software_raster() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let run = |flags: u32, solid: f32, masked: f32| {
        let mut r = upload(&g, &s);
        r.materials = Some(material_table(&g, flags));
        set_camera(&g, &r, [31.0, 0.0, 400.0]);
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                tau_px: 2.0,
                sw_masked: true,
                sw_edge_px: solid,
                sw_edge_masked_px: masked,
                ..Default::default()
            },
        );
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let (out, _) = collect(&g, &core, &r, 0);
        let drawn: BTreeSet<(u32, u32)> = out.items.iter().map(|i| (i.0, i.1)).collect();
        (
            drawn,
            out.items
                .iter()
                .filter(|i| i.2 == BIN_SW || i.2 == BIN_SW_MASKED)
                .count(),
        )
    };
    for (flags, solid) in [
        (0, true),
        (helio_mats::FLAG_DOUBLE_SIDED, false),
        (helio_mats::FLAG_ALPHA_TEST, false),
    ] {
        let (all, own) = run(flags, 4.0, 4.0);
        assert!(own > 0, "flags {flags}: some are small enough");
        let (without_solid, a) = run(flags, 0.0, 4.0);
        let (without_masked, b) = run(flags, 4.0, 0.0);
        assert_eq!(
            (a, b),
            if solid { (0, own) } else { (own, 0) },
            "flags {flags}"
        );
        assert!(
            without_solid == all && without_masked == all,
            "flags {flags}: the same clusters"
        );
    }
}

/// `crowded_error`: a mesh drawn with more triangles than pixels is cut as if its errors were
/// smaller by how many more, at most to `crowded_error` (the whole cut, so it stays closed); one
/// with fewer triangles than pixels is cut at its own.
#[test]
fn crowded_meshes_are_cut_by_a_share_of_the_stored_error() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let cut = |v: &_, tau: f32| -> BTreeSet<(u32, u32)> {
        expected(&s, v, tau, VgMode::Auto)
            .0
            .into_iter()
            .map(|i| (i.0, i.1))
            .collect()
    };
    let r = upload(&g, &s);
    let eye = (1..)
        .map(|i| [31.0, 0.0, 400.0 * 1.25f32.powi(i)])
        .find(|&eye| {
            let v = set_camera(&g, &r, eye);
            cut(&v, 1.0) != cut(&v, 2.0)
        })
        .unwrap();
    let run = |crowding: f32, crowded_error: f32| {
        let mut r = upload(&g, &s);
        let header = GpuAssetHeader {
            triangle_count: crowding.to_bits(),
            ..asset_header(&s)
        };
        r.headers = buf(&g, "headers", &[header]);
        let v = set_camera(&g, &r, eye);
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                tau_px: 1.0,
                crowded_error,
                ..Default::default()
            },
        );
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let (out, _) = collect(&g, &core, &r, 0);
        (
            out.items
                .iter()
                .map(|i| (i.0, i.1))
                .collect::<BTreeSet<_>>(),
            v,
        )
    };
    let (got, v) = run(8.0, 0.5);
    assert_eq!(got, cut(&v, 2.0), "half the error is twice the threshold");
    assert_eq!(
        run(2.0, 0.25).0,
        got,
        "twice the triangles, half the error, whatever is allowed"
    );
    assert_eq!(run(8.0, 1.0).0, cut(&v, 1.0), "off");
    assert_eq!(run(0.5, 0.5).0, cut(&v, 1.0), "not crowded");
}

#[test]
fn two_sided_masked_clusters_skip_the_normal_cone_test() {
    let Some(g) = gpu() else {
        return;
    };
    let mut s = scene(false);
    let cone = helio_vg_format::pack_cone([0.0, 0.0, -1.0], 0.866);
    for c in &mut s.dag.clusters {
        c.cone = cone;
    }
    s.instances[0].inst.flags |= helio_vg_format::INST_CONE_CULL;
    // Single-sided masked: instance 0 faces away and is cone culled.
    let (out, want, _) = masked_cull(&g, &s, helio_mats::FLAG_ALPHA_TEST, false, true, true);
    let got: BTreeSet<(u32, u32)> = out.items.iter().map(|i| (i.0, i.1)).collect();
    assert_eq!(got, want);
    assert!(out.state[(state::STATS + stats::CULLED_CONE) as usize] > 0);
    // Two-sided masked (foliage): back faces are visible, nothing is cone culled.
    let (out, _, _) = masked_cull(
        &g,
        &s,
        helio_mats::FLAG_ALPHA_TEST | helio_mats::FLAG_DOUBLE_SIDED,
        false,
        false,
        true,
    );
    assert_eq!(out.state[(state::STATS + stats::CULLED_CONE) as usize], 0);
    assert!(
        out.items.iter().any(|i| i.0 == 0),
        "instance 0 survives for two-sided foliage"
    );
}

/// The per-instance root early-out must not change the cut: identical visible
/// sets and page requests with and without it, over distances (including ones
/// where it fires for every instance), taus, scales and partial residency.
#[test]
fn root_shortcut_gives_the_same_cut_as_the_full_walk() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let mut fired_total = 0u32;
    for root_only in [false, true] {
        let s = scene(root_only);
        let r = upload(&g, &s);
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                ..Default::default()
            },
        );
        for dist in [300.0f32, 700.0, 4000.0, 30000.0] {
            let _v = set_camera(&g, &r, [31.0, 0.0, dist]);
            for tau in [0.01f32, 0.5, 2.0, 20.0, 1.0e3, 1.0e5] {
                core.config.tau_px = tau;
                let mut results = Vec::new();
                for shortcut in [false, true] {
                    core.config.root_shortcut = shortcut;
                    r.reset_feedback(&g);
                    begin(&g, &mut core, &r);
                    run_phase(&g, &mut core, &r, 0);
                    let (out, req) = collect(&g, &core, &r, 0);
                    let stat = |i: u32| out.state[(state::STATS + i) as usize];
                    if !shortcut {
                        assert_eq!(stat(stats::ROOT_SHORTCUT), 0);
                    }
                    results.push((
                        out.items.clone(),
                        req.iter().copied().collect::<BTreeSet<u32>>(),
                        stat(stats::ROOT_SHORTCUT),
                        stat(stats::JOBS),
                    ));
                }
                assert_eq!(
                    results[0].0, results[1].0,
                    "root_only={root_only} dist={dist} tau={tau}: cut differs"
                );
                assert_eq!(
                    results[0].1, results[1].1,
                    "root_only={root_only} dist={dist} tau={tau}: page requests differ"
                );
                fired_total += results[1].2;
                if results[1].2 > 0 {
                    assert!(
                        results[1].3 <= results[0].3,
                        "the early-out never adds jobs"
                    );
                }
            }
        }
    }
    assert!(
        fired_total > 0,
        "the early-out never fired: the test would prove nothing"
    );
}

// ── Stability: hysteresis, prefetch, the overdraw valve ────────────────────

/// One frame (single phase, no occlusion) at `eye`, from the current history.
fn frame_at(g: &Gpu, core: &mut VgCullCore, r: &Resources, eye: [f32; 3]) -> (PhaseOut, Vec<u32>) {
    set_camera(g, r, eye);
    r.reset_feedback(g);
    begin(g, core, r);
    run_phase(g, core, r, 0);
    collect(g, core, r, 0)
}

fn one_instance_scene(resident_root_only: bool) -> Scene {
    let mut s = scene(resident_root_only);
    s.instances.truncate(1);
    s
}

fn stateless_triangles(g: &Gpu, s: &Scene, r: &Resources, d: f32) -> u32 {
    let v = set_camera(g, r, [-87.0, 0.0, d]);
    triangle_count(s, &expected(s, &v, 1.0, VgMode::Auto).0)
}

/// A distance `d` where the cut (stateless) is finer than at `d * 1.004`: the
/// threshold of some group sits between them.
fn find_transition(g: &Gpu, s: &Scene, r: &Resources) -> (f32, f32) {
    let mut d = 200.0f32;
    let mut last = stateless_triangles(g, s, r, d);
    while d < 1.0e5 {
        let next = d * 1.004;
        let t = stateless_triangles(g, s, r, next);
        if t < last {
            return (d, next);
        }
        last = t;
        d = next;
    }
    panic!("the cut never changes over the scanned distances");
}

fn stability_config() -> VgCullConfig {
    VgCullConfig {
        two_phase_occlusion: false,
        initial_bin_capacity: 4096,
        tile_density_limit: 0.0,
        ..Default::default()
    }
}

#[test]
fn hysteresis_keeps_the_cut_still_under_jitter_and_releases_it_outside_the_band() {
    let Some(g) = gpu() else {
        return;
    };
    let s = one_instance_scene(false);
    let r = upload(&g, &s);
    let (d_fine, d_coarse) = find_transition(&g, &s, &r);
    let mut core = VgCullCore::new(&g.device, stability_config());
    let fine = {
        let v = set_camera(&g, &r, [-87.0, 0.0, d_fine]);
        expected(&s, &v, 1.0, VgMode::Auto).0
    };
    let coarse = {
        let v = set_camera(&g, &r, [-87.0, 0.0, d_coarse]);
        expected(&s, &v, 1.0, VgMode::Auto).0
    };
    assert!(
        triangle_count(&s, &fine) > triangle_count(&s, &coarse),
        "the test needs a threshold between {d_fine} and {d_coarse}"
    );

    // Jitter across the threshold every frame: a stateless cut flaps between
    // `fine` and `coarse`; the held cut stays on the finer one, which is never
    // coarser than tau requires.
    flush_history(&g, &mut core, &r);
    for frame in 0..16 {
        let d = if frame % 2 == 0 { d_fine } else { d_coarse };
        let (out, _) = frame_at(&g, &mut core, &r, [-87.0, 0.0, d]);
        assert_eq!(out.items, fine, "frame {frame} at {d}: the cut flapped");
    }
    // A still camera on the coarse side after the finer cut was chosen: held.
    for frame in 0..4 {
        let (out, _) = frame_at(&g, &mut core, &r, [-87.0, 0.0, d_coarse]);
        assert_eq!(out.items, fine, "still frame {frame} lost the held detail");
    }
    // Far outside the band (error well below tau / (1 + TAU_HYST)) it releases.
    // The levels are discrete: find the first distance whose stateless cut is
    // coarser than `coarse`, then go a clear margin beyond the hold band of the
    // groups that cut released.
    let mut d_far = d_coarse * (1.0 + helio_pass_vg_cull::TAU_HYST);
    while {
        let v = set_camera(&g, &r, [-87.0, 0.0, d_far]);
        let want = expected(&s, &v, 1.0, VgMode::Auto).0;
        triangle_count(&s, &want) >= triangle_count(&s, &coarse)
    } {
        d_far *= 1.02;
        assert!(d_far < 1.0e7, "no coarser cut beyond the band");
    }
    d_far *= (1.0 + helio_pass_vg_cull::TAU_HYST) * 1.1;
    let far_want = {
        let v = set_camera(&g, &r, [-87.0, 0.0, d_far]);
        expected(&s, &v, 1.0, VgMode::Auto).0
    };
    assert!(triangle_count(&s, &far_want) < triangle_count(&s, &coarse));
    let mut released = BTreeSet::new();
    for _ in 0..3 {
        released = frame_at(&g, &mut core, &r, [-87.0, 0.0, d_far]).0.items;
    }
    assert_eq!(released, far_want, "the hold never releases");
}

#[test]
fn the_sw_hw_edge_test_has_hysteresis() {
    let Some(g) = gpu() else {
        return;
    };
    let s = one_instance_scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(&g.device, stability_config());
    // Software-class population of the stateless cut over distance; find the
    // distance where it first changes.
    let sw_count = |g: &Gpu, core: &mut VgCullCore, d: f32| {
        flush_history(g, core, &r);
        let (out, _) = frame_at(g, core, &r, [-87.0, 0.0, d]);
        out.items.iter().filter(|i| i.2 == BIN_SW).count()
    };
    let mut d = 100.0f32;
    let mut last = sw_count(&g, &mut core, d);
    let mut found = None;
    while d < 1.0e5 {
        let next = d * 1.004;
        let n = sw_count(&g, &mut core, next);
        if n != last {
            found = Some((d, next, last, n));
            break;
        }
        last = n;
        d = next;
    }
    let (d_a, d_b, n_a, n_b) =
        found.expect("the SW class never changes over the scanned distances");
    // Jitter across that threshold: after the first frame the classes stay put.
    // Start on the software side (a cluster becomes software at the threshold and
    // is held there); a stateless classifier would flip on every frame.
    let (first, second) = if n_a > n_b { (d_a, d_b) } else { (d_b, d_a) };
    flush_history(&g, &mut core, &r);
    let mut seen = Vec::new();
    for frame in 0..12 {
        let d = if frame % 2 == 0 { first } else { second };
        let (out, _) = frame_at(&g, &mut core, &r, [-87.0, 0.0, d]);
        seen.push(out.items.iter().filter(|i| i.2 == BIN_SW).count());
    }
    assert!(
        seen.windows(2).all(|w| w[0] == w[1]),
        "SW/HW classes flapped (stateless: {n_a} vs {n_b}): {seen:?}"
    );
}

/// The absent pages the feedback buffer asks for, with their error classes.
fn requests(g: &Gpu, r: &Resources) -> Vec<(u32, u8)> {
    let words = read_words(g, &r.feedback, u64::from(r.layout.words));
    let mut wanted = feedback::decode(&words, r.page_count).wanted;
    wanted.retain(|&(page, _)| !r.resident[page as usize]);
    wanted
}

/// Page requests and the urgent subset of one frame at distance `d`.
fn requests_at(
    g: &Gpu,
    core: &mut VgCullCore,
    r: &Resources,
    d: f32,
) -> (BTreeSet<u32>, BTreeSet<u32>) {
    flush_history(g, core, r);
    set_camera(g, r, [-87.0, 0.0, d]);
    r.reset_feedback(g);
    begin(g, core, r);
    run_phase(g, core, r, 0);
    let requests = requests(g, r);
    (
        requests.iter().map(|r| r.0).collect(),
        requests
            .iter()
            .filter(|r| r.1 >= feedback::CLASS_NEEDED)
            .map(|r| r.0)
            .collect(),
    )
}

#[test]
fn prefetch_requests_children_while_the_error_is_within_the_band() {
    use helio_pass_vg_cull::reference::select_clusters_prefetch;
    let Some(g) = gpu() else {
        return;
    };
    // Only the roots are resident: every child page is a request candidate.
    let s = one_instance_scene(true);
    let r = upload(&g, &s);
    let slots = s.dag.slots(&s.resident);
    let (lookup, bounds) = (s.dag.lookup(), s.dag.bounds());
    let asset = s.dag.asset(&slots, &lookup, &bounds);
    let reference = |d: f32, k: f32| {
        let v = set_camera(&g, &r, [-87.0, 0.0, d]);
        let sel = select_clusters_prefetch(&asset, &v, 1.0, &s.instances[0], false, k);
        (sel.requested_pages, sel.urgent_pages)
    };
    // A distance where the cut does not need the next level yet, but is within
    // 4x of needing it.
    let mut d = 100.0f32;
    let band = loop {
        let (need, _) = reference(d, 1.0);
        let (early, _) = reference(d, 4.0);
        if need.is_empty() && !early.is_empty() {
            break d;
        }
        d *= 1.01;
        assert!(d < 1.0e6, "no prefetch-only distance found");
    };
    let core = |k: f32| {
        VgCullCore::new(
            &g.device,
            VgCullConfig {
                prefetch_factor: k,
                ..stability_config()
            },
        )
    };
    let mut demand_only = core(1.0);
    let (requests, _) = requests_at(&g, &mut demand_only, &r, band);
    assert!(requests.is_empty(), "k=1 requested early: {requests:?}");
    drop(demand_only);
    let mut prefetching = core(4.0);
    let (requests, urgent) = requests_at(&g, &mut prefetching, &r, band);
    let (want, want_urgent) = reference(band, 4.0);
    assert_eq!(requests, want, "prefetch band requests at {band}");
    assert!(
        urgent.is_empty() && want_urgent.is_empty(),
        "nothing is urgent yet"
    );
    // Close enough that the cut needs the pages: those are urgent, and the band
    // still holds the prefetches below them.
    let (requests, urgent) = requests_at(&g, &mut prefetching, &r, band / 3.0);
    let (want, want_urgent) = reference(band / 3.0, 4.0);
    assert_eq!(requests, want);
    assert_eq!(urgent, want_urgent);
    assert!(!urgent.is_empty() && urgent.is_subset(&requests));
}

/// The tile block as it is now (a direct read of `state`).
fn tile_block(g: &Gpu, core: &VgCullCore) -> Vec<TileValve> {
    let b = core.buffers();
    let words = u64::from(b.tile_base()) + u64::from(b.tiles[0] * b.tiles[1] * TILE_WORDS);
    let all = read_words(g, &b.state, words);
    TileValveSample::decode(core.frame_index(), b.tiles, &all[b.tile_base() as usize..]).valve
}

#[test]
fn overdraw_valve_coarsens_only_the_hot_tiles_stably() {
    use helio_pass_vg_cull::TILE_SCALE_MAX;
    let Some(g) = gpu() else {
        return;
    };
    // 48 copies of the asset stacked at one place (a hot patch), and one lone
    // copy far to the side on screen (its tiles are below the limit).
    const STACK: usize = 48;
    let mut s = scene(false);
    let make = |x: f32, row: u32| {
        RefInstance::translated_scaled(
            [x, 0.0, 0.0],
            1.0,
            GpuVgInstance {
                asset_slot: 0,
                flags: INST_ENABLED,
                lod_error_scale: 1.0,
                object_row: row,
            },
        )
    };
    s.instances = (0..STACK).map(|i| make(-150.0, i as u32)).collect();
    s.instances.push(make(700.0, STACK as u32));
    let r = upload(&g, &s);
    let eye = [-87.0, 0.0, 1500.0];
    let lone = STACK as u32;
    let run = |limit: f32, frames: usize| -> (Vec<BTreeSet<Item>>, Vec<f32>, Vec<TileValve>) {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                initial_bin_capacity: 1 << 16,
                tile_density_limit: limit,
                ..stability_config()
            },
        );
        let mut sets = Vec::new();
        for _ in 0..frames {
            let (out, _) = frame_at(&g, &mut core, &r, eye);
            sets.push(out.items);
        }
        let tiles = tile_block(&g, &core);
        let scales = tiles.iter().map(|t| t.scale).collect();
        (sets, scales, tiles)
    };
    let (open, _, tiles) = run(0.0, 2);
    let hot = tiles.iter().map(TileValve::density).fold(0.0f32, f32::max);
    assert!(
        hot > 25.0,
        "the stacked patch is not hot enough for the test: {hot}"
    );
    let triangles = |items: &BTreeSet<Item>, lone_only: bool| -> u32 {
        triangle_count(
            &s,
            &items
                .iter()
                .copied()
                .filter(|i| (i.0 == lone) == lone_only)
                .collect(),
        )
    };
    let (valved, scales, _) = run(16.0, 40);
    let last = valved.last().unwrap();
    assert!(
        triangles(last, false) * 10 < triangles(&open[1], false) * 9,
        "the hot stack was not coarsened: {} vs {}",
        triangles(last, false),
        triangles(&open[1], false)
    );
    // The lone copy is not over the limit: its cut is exactly the unvalved one.
    let lone_open: BTreeSet<_> = open[1].iter().copied().filter(|i| i.0 == lone).collect();
    let lone_valved: BTreeSet<_> = last.iter().copied().filter(|i| i.0 == lone).collect();
    assert_eq!(
        lone_valved, lone_open,
        "the valve moved an unrelated instance"
    );
    // Stable: the last frames are identical (no oscillation), within the ceiling.
    let tail = &valved[valved.len() - 8..];
    assert!(
        tail.windows(2).all(|w| w[0] == w[1]),
        "the valve oscillates"
    );
    assert!(scales.iter().all(|&g| g <= TILE_SCALE_MAX + 1e-3));
    assert!(scales.iter().any(|&g| g > 1.5), "no tile coarsened");
}

/// The watched tile-valve readback (#1642): one sample per watched frame, in
/// order, delivered without the caller waiting (the non-blocking take sees the
/// earlier frames while later ones are in flight), decoded as the valve reads
/// it: each sample's scale is `cs_tiles`' step from the previous sample's scale
/// and density, and the last sample is the tile block as it is.
#[test]
fn the_tile_valve_readback_samples_every_watched_frame_as_the_valve_steps() {
    use helio_pass_vg_cull::reference::tile_valve_step;
    use helio_pass_vg_cull::TILE_SCALE_MAX;
    let Some(g) = gpu() else {
        return;
    };
    // A hot stack (48 copies at one place), so the valve climbs, then holds.
    let mut s = scene(false);
    s.instances = (0..48)
        .map(|row| {
            RefInstance::translated_scaled(
                [-150.0, 0.0, 0.0],
                1.0,
                GpuVgInstance {
                    asset_slot: 0,
                    flags: INST_ENABLED,
                    lod_error_scale: 1.0,
                    object_row: row,
                },
            )
        })
        .collect();
    let r = upload(&g, &s);
    let eye = [-87.0, 0.0, 1500.0];
    let limit = 16.0;
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            initial_bin_capacity: 1 << 16,
            tile_density_limit: limit,
            ..stability_config()
        },
    );
    // Two unwatched frames, then 24 watched ones.
    for _ in 0..2 {
        frame_at(&g, &mut core, &r, eye);
    }
    const WATCHED: u64 = 24;
    core.watch_tile_valve(WATCHED as u32);
    let mut samples = Vec::new();
    for _ in 0..WATCHED {
        frame_at(&g, &mut core, &r, eye);
        samples.extend(core.take_tile_valve_samples());
    }
    let early = samples.len();
    assert!(early > 0, "nothing arrived before the blocking read");
    samples.extend(core.tile_valve_samples_blocking(&g.device));
    assert_eq!(
        samples.last().map(|s| &s.valve),
        Some(&tile_block(&g, &core)),
        "the last sample is not the tile block"
    );
    // Past the watch, frames record nothing.
    frame_at(&g, &mut core, &r, eye);
    assert!(core.tile_valve_samples_blocking(&g.device).is_empty());
    let frames: Vec<u64> = samples.iter().map(|s| s.frame).collect();
    assert_eq!(
        frames,
        (3..3 + WATCHED).collect::<Vec<_>>(),
        "missing or out-of-order frames"
    );

    let tiles = core.buffers().tiles;
    for pair in samples.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        assert_eq!(a.tiles, tiles);
        for (t, (ta, tb)) in a.valve.iter().zip(&b.valve).enumerate() {
            let want = tile_valve_step(ta, ta.density(), limit);
            assert!(
                (tb.scale - want.scale).abs() <= want.scale * 1e-5
                    && (tb.park - want.park).abs() <= want.park * 1e-5
                    && tb.step == want.step,
                "frame {} tile {t}: {tb:?} after {ta:?} at density {}, the valve's step gives {want:?}",
                b.frame,
                ta.density()
            );
        }
    }
    let last = samples.last().unwrap();
    let peak = last.valve.iter().map(|t| t.scale).fold(1.0f32, f32::max);
    assert!(
        peak > 1.5 && peak <= TILE_SCALE_MAX,
        "the stack did not engage the valve: {peak}"
    );
}

/// One valve step on the GPU with a test-written estimate: tile `tile` gets
/// `density` triangles per covered pixel (a full tile), every other tile none,
/// and nothing is drawn (no instances), so `cs_tiles` steps from exactly that.
/// Returns the tile's valve after the frame.
fn valve_frame(
    g: &Gpu,
    core: &mut VgCullCore,
    r: &Resources,
    tile: u32,
    density: f32,
) -> TileValve {
    use helio_pass_vg_cull::{tile_word, TILE_FIXED, TILE_PIXELS};
    let mut inputs = r.inputs();
    inputs.instance_count = 0;
    core.begin_frame(
        &g.device,
        &g.queue,
        &VgCullFrame {
            width: W,
            height: H,
        },
        &inputs,
    );
    let b = core.buffers().clone();
    let word = |w: u32| u64::from(b.tile_base() + tile * TILE_WORDS + w) * 4;
    let fixed = |v: f32| (v * TILE_FIXED).round() as u32;
    g.queue.write_buffer(
        &b.state,
        word(tile_word::TRIANGLES),
        bytemuck::cast_slice(&[fixed(density * TILE_PIXELS), fixed(TILE_PIXELS)]),
    );
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut rec = CommandRecorder::from_encoder(&mut enc);
        core.record_phase(&mut rec, &g.device, &g.queue, &r.camera, &inputs, None, 0);
    }
    g.queue.submit([enc.finish()]);
    tile_block(g, core)[tile as usize]
}

/// The cut is discrete: one group swapping can move a tile's density across the
/// whole dead band, and then no scale puts the tile in it. On the forest scene
/// the valve cycled between the two sides of such a cliff on a still camera
/// (32x: 3.4 triangles per pixel, 30.4x: 28) in hundreds of tiles (#1642). A tile
/// that falls under the band right after coarsening parks: it holds while its
/// density stays, and a content change releases it. Driven through `cs_tiles`
/// on the GPU with a model density per scale, and checked step by step against
/// the reference.
#[test]
fn the_valve_parks_at_a_cliff_in_the_cut_and_settles() {
    use helio_pass_vg_cull::reference::tile_valve_step;
    use helio_pass_vg_cull::{TILE_STEP_COARSEN, TILE_STEP_HOLD};
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let limit = 16.0;
    let config = VgCullConfig {
        tile_density_limit: limit,
        initial_bin_capacity: 1 << 12,
        ..stability_config()
    };
    const TILE: u32 = 5;
    // Runs `frames` frames of `plant` (density from the scale the frame's cut
    // used), checking each step against the reference; returns the scales.
    let run =
        |core: &mut VgCullCore, prev: &mut TileValve, frames: usize, plant: &dyn Fn(f32) -> f32| {
            let mut scales = Vec::new();
            for _ in 0..frames {
                let d = plant(prev.scale);
                let got = valve_frame(&g, core, &r, TILE, d);
                let want = tile_valve_step(prev, d, limit);
                assert!(
                    (got.scale - want.scale).abs() <= want.scale * 1e-5
                        && (got.park - want.park).abs() <= want.park * 1e-4
                        && got.step == want.step,
                    "GPU {got:?} vs reference {want:?} after {prev:?} at density {d}"
                );
                *prev = got;
                scales.push(got.scale);
            }
            scales
        };
    let reversals = |scales: &[f32]| {
        let dirs: Vec<i32> = scales
            .windows(2)
            .filter(|w| w[0] != w[1])
            .map(|w| if w[1] > w[0] { 1 } else { -1 })
            .collect();
        dirs.windows(2).filter(|w| w[0] != w[1]).count()
    };

    // A cliff: finer than 25.5x the tile reads 20.5 per pixel (over the band's
    // upper edge, 20), coarser 8.6 (under its lower edge, 12.8).
    let cliff = |g: f32| if g < 25.5 { 20.5 } else { 8.6 };
    let mut core = VgCullCore::new(&g.device, config.clone());
    let mut prev = TileValve {
        scale: 1.0,
        ..Default::default()
    };
    let scales = run(&mut core, &mut prev, 120, &cliff);
    let tail = &scales[60..];
    assert_eq!(
        reversals(tail),
        0,
        "the valve cycles at the cliff: {tail:?}"
    );
    assert!(
        prev.park > 0.0 && prev.scale >= 25.5,
        "not parked on the coarse side: {prev:?}"
    );

    // The content changes (the camera moved, the tile got cheap): the park is
    // released and the tile relaxes.
    let cheap = |_: f32| 2.0;
    let scales = run(&mut core, &mut prev, 30, &cheap);
    assert_eq!(prev.park, 0.0, "a content change did not release the park");
    assert!(scales.windows(2).all(|w| w[1] <= w[0]) && scales[29] < scales[0] * 0.5);

    // A continuous density (here ~ g^-1.5) never parks: it settles in the band.
    let smooth = |g: f32| 400.0 * g.powf(-1.5);
    let mut core = VgCullCore::new(&g.device, config);
    let mut prev = TileValve {
        scale: 1.0,
        ..Default::default()
    };
    let scales = run(&mut core, &mut prev, 120, &smooth);
    assert_eq!(
        reversals(&scales),
        0,
        "a smooth density oscillated: {scales:?}"
    );
    let d = smooth(prev.scale);
    assert!(
        (limit / 1.25..=limit * 1.25).contains(&d) && prev.park == 0.0,
        "settled outside the band or parked: density {d} at {prev:?}"
    );
    assert!(prev.step == TILE_STEP_HOLD || prev.step == TILE_STEP_COARSEN);
}

// ── Viewport resizes and the tile estimate ─────────────────────────────────

fn tile_grid(w: u32, h: u32) -> [u32; 2] {
    [
        w.max(1).div_ceil(helio_pass_vg_cull::TILE_SIZE),
        h.max(1).div_ceil(helio_pass_vg_cull::TILE_SIZE),
    ]
}

/// One cull frame at screen size `w` x `h` with an explicit `inputs`.
fn sized_frame(
    g: &Gpu,
    core: &mut VgCullCore,
    r: &Resources,
    inputs: &VgCullInputs<'_>,
    (w, h): (u32, u32),
    eye: [f32; 3],
) -> (PhaseOut, Vec<u32>) {
    set_camera(g, r, eye);
    r.reset_feedback(g);
    core.begin_frame(
        &g.device,
        &g.queue,
        &VgCullFrame {
            width: w,
            height: h,
        },
        inputs,
    );
    let phases = if core.config.two_phase_occlusion {
        2
    } else {
        1
    };
    let mut merged: Option<(PhaseOut, Vec<u32>)> = None;
    for phase in 0..phases {
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut rec = CommandRecorder::from_encoder(&mut enc);
            core.record_phase(
                &mut rec, &g.device, &g.queue, &r.camera, inputs, None, phase,
            );
        }
        g.queue.submit([enc.finish()]);
        // The items of every phase of the frame.
        let (out, requests) = collect(g, core, r, phase as usize);
        match &mut merged {
            None => merged = Some((out, requests)),
            Some((all, _)) => all.items.extend(out.items),
        }
    }
    merged.expect("at least one phase")
}

/// The viewport is resized repeatedly, to tiny sizes and back, with a frame
/// rendered at each size (two-phase, so both phases' buffers are exercised). The
/// per-tile block lives in the `state` buffer, which `with_tiles` replaces on
/// every grid change; after each frame the buffers the passes publish must be the
/// ones for the new grid, sized for it, readable in full, and the estimate must be
/// in range (#1645). Any validation error panics through the uncaptured-error
/// handler.
#[test]
fn viewport_resizes_keep_the_tile_block_in_step_with_the_screen() {
    use helio_pass_vg_cull::TILE_SCALE_MAX;
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            initial_bin_capacity: 1 << 14,
            ..Default::default()
        },
    );
    assert!(core.config.two_phase_occlusion && core.config.tile_density_limit > 0.0);
    let sizes = [
        (1920, 1080),
        (640, 360),
        (1, 1),
        (16, 16),
        (17, 33),
        (3, 2000),
        (1920, 1080),
        (320, 180),
        (2561, 1441),
        (1920, 1080),
    ];
    let mut covered_frames = 0;
    for (i, &(w, h)) in sizes.iter().enumerate() {
        let eye = [-87.0, 0.0, 600.0 + 100.0 * i as f32];
        let (out, _) = sized_frame(&g, &mut core, &r, &r.inputs(), (w, h), eye);
        let grid = tile_grid(w, h);
        let b = core.buffers();
        assert_eq!(b.tiles, grid, "{w}x{h}: the buffers are for the old grid");
        let words = u64::from(b.tile_base()) + u64::from(TILE_WORDS) * u64::from(grid[0] * grid[1]);
        assert_eq!(
            b.state.size(),
            words * 4,
            "{w}x{h}: the state buffer is not sized for the grid"
        );
        let ro_words =
            u64::from(b.history_words) + u64::from(TILE_WORDS) * u64::from(grid[0] * grid[1]);
        assert_eq!(
            b.history_ro.size(),
            (ro_words * 4).max(16),
            "{w}x{h}: the read-only history copy is not sized for the grid"
        );
        let tiles = tile_block(&g, &core);
        assert_eq!(tiles.len() as u32, grid[0] * grid[1]);
        for t in &tiles {
            assert!(
                (1.0..=TILE_SCALE_MAX + 1e-3).contains(&t.scale),
                "{w}x{h}: tile scale {}",
                t.scale
            );
        }
        let estimated: f32 = tiles.iter().map(|t| t.triangles).sum();
        let emitted_tris: u32 = out
            .items
            .iter()
            .map(|&(_, slot, _)| s.dag.clusters[s.dag.index_of(slot)].tri_count())
            .sum();
        // A tile estimate can only be missing triangles (clusters wider than the
        // estimate's limit or off screen), never invent them.
        assert!(
            estimated <= emitted_tris as f32 * 1.01 + 1.0,
            "{w}x{h}: estimate {estimated} for {emitted_tris} emitted triangles"
        );
        if w >= 320 && h >= 180 && !out.items.is_empty() {
            covered_frames += 1;
        }
    }
    assert!(covered_frames >= 4, "the scene was never visible");
}

// ── The estimate's limit on cluster size ───────────────────────────────────

/// `TILE_MAX_PX` in the shader.
const TILE_MAX_PX: f32 = 64.0;

/// The longer side in pixels of the rectangle a cluster's box covers on screen
/// (`bound_rect` over its corners); infinite when it reaches the near plane.
fn projected_side_px(v: &RefView, inst: &RefInstance, c: &GpuCluster) -> f32 {
    let b = RefBox::new(inst, &bounds_of(c));
    let focal = v.proj_y * 0.5 * v.screen_height;
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for corner in 0..8 {
        let sign = |i: usize| if corner >> i & 1 == 0 { -1.0 } else { 1.0 };
        let p: [f32; 3] = std::array::from_fn(|k| {
            b.center[k] + (0..3).map(|i| sign(i) * b.axes[i][k]).sum::<f32>()
        });
        let d = v.view_depth(p);
        if d <= v.near {
            return f32::INFINITY;
        }
        for a in 0..2 {
            let side =
                v.view[a] * p[0] + v.view[4 + a] * p[1] + v.view[8 + a] * p[2] + v.view[12 + a];
            lo[a] = lo[a].min(side * focal / d);
            hi[a] = hi[a].max(side * focal / d);
        }
    }
    (hi[0] - lo[0]).max(hi[1] - lo[1])
}

/// A cluster whose box covers a rectangle wider than `TILE_MAX_PX` pixels is
/// left out of the tile estimate (it cannot make a tile hot: at most
/// `CLUSTER_MAX_TRIS` triangles along four tiles or more), and every smaller one
/// is counted. So the estimate is the triangles of the emitted clusters within
/// the limit, however many large clusters there are (#1646).
#[test]
fn the_tile_estimate_leaves_out_clusters_wider_than_the_limit() {
    let Some(g) = gpu() else {
        return;
    };
    // Two copies at different scales: at one distance their clusters straddle the
    // limit.
    let mut s = scene(false);
    s.instances.truncate(2);
    let r = upload(&g, &s);
    // How the emitted clusters at a view split by projected size.
    let split = |items: &BTreeSet<Item>, v: &RefView| -> (u32, u32, u32) {
        let (mut small, mut large, mut large_clusters) = (0, 0, 0);
        for &(i, slot, _) in items {
            let c = &s.dag.clusters[s.dag.index_of(slot)];
            if projected_side_px(v, &s.instances[i as usize], c) > TILE_MAX_PX {
                large += c.tri_count();
                large_clusters += 1;
            } else {
                small += c.tri_count();
            }
        }
        (small, large, large_clusters)
    };
    // Sweep the distance on one core: at every frame the estimate must be the
    // clusters within the limit and nothing more; across the sweep there must be
    // frames with clusters within the limit and frames with only large ones (the
    // synthetic DAG rarely mixes both in one cut; when it does the same bound holds).
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            initial_bin_capacity: 1 << 14,
            ..stability_config()
        },
    );
    let (mut mixed, mut all_large, mut counted) = (0, 0, 0);
    let mut z = 20.0f32;
    while z < 4000.0 {
        let eye = [-87.0, 0.0, z];
        let v = set_camera(&g, &r, eye);
        let (out, _) = frame_at(&g, &mut core, &r, eye);
        let (small, large, large_clusters) = split(&out.items, &v);
        let estimated: f32 = tile_block(&g, &core).iter().map(|t| t.triangles).sum();
        // Counted: the small ones (less what falls off screen). Not counted: the large.
        assert!(
            estimated <= small as f32 * 1.01 + 1.0,
            "z {z:.0}: the estimate {estimated} includes large clusters ({small} small, {large} large)"
        );
        if small > 0 {
            counted += 1;
            if large > 0 {
                mixed += 1;
            }
            println!(
                "mixed z {z:.0}: {small} triangles in clusters within {TILE_MAX_PX} px, {large} in {large_clusters} larger ones, estimated {estimated:.1}"
            );
            assert!(
                estimated >= small as f32 * 0.5,
                "z {z:.0}: lost the small clusters"
            );
        }
        if small == 0 && large > 0 {
            all_large += 1;
            assert!(
                estimated < 1.0,
                "z {z:.0}: all-large frame estimated {estimated}"
            );
        }
        z *= 1.07;
    }
    println!("frames with small clusters: {counted} (mixed with large: {mixed}), only large: {all_large}");
    assert!(counted > 0, "no frame had clusters within the limit");
    assert!(all_large > 0, "no frame had only large clusters");
}

#[test]
fn a_frame_that_names_its_demand_grows_ahead_of_it_and_loses_nothing() {
    let Some(g) = gpu() else {
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 16,
            initial_queue_capacity: 256,
            tau_px: 0.01,
            ..Default::default()
        },
    );
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 0.01, VgMode::Auto);
    assert!(want.len() > 16, "the starting bins cannot hold the view");
    // The first frame also sizes the tile block for the screen.
    begin(&g, &mut core, &r);
    let state = core.buffers().state.clone();
    let demand = VgCullDemand {
        clusters: want.len() as u64,
        jobs: 5000,
    };
    begin_with(&g, &mut core, &r, demand);
    assert!(core.buffers().bin_capacity as usize >= want.len());
    assert_eq!(core.buffers().queue_capacity, 8192);
    assert_eq!(core.buffers().state, state, "the history is kept");
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    assert_eq!(
        out.state[(state::STATS + stats::VISIBLE_OVERFLOW) as usize],
        0
    );
    assert_eq!(out.items, want, "the first frame already has all of it");

    // A smaller frame keeps what it has; a larger one stops at the ceiling.
    let grown = core.buffers().clone();
    begin_with(&g, &mut core, &r, VgCullDemand::default());
    assert_eq!(core.buffers().visible, grown.visible);
    begin_with(
        &g,
        &mut core,
        &r,
        VgCullDemand {
            clusters: u64::MAX,
            jobs: u64::MAX,
        },
    );
    assert_eq!(core.buffers().bin_capacity, MAX_BIN_CAPACITY);
    assert_eq!(core.buffers().queue_capacity, QUEUE_DEMAND_CEILING);
}

#[test]
fn demand_follows_the_instances_and_the_largest_asset() {
    let largest = helio_vg_format::GpuAssetHeader {
        cluster_count: 100,
        node_count: 10,
        group_count: 20,
        ..Default::default()
    };
    assert_eq!(
        VgCullDemand::for_instances(4, largest),
        VgCullDemand {
            clusters: 400,
            jobs: 4 * 133,
        }
    );
    assert_eq!(
        VgCullDemand::for_instances(4, Default::default()),
        VgCullDemand::default(),
        "no asset, nothing to draw"
    );
}

// ── Composed instances: the Clade frame report and the forced level ─────────

struct Composed {
    res: Resources,
    objs: wgpu::Buffer,
    parts: wgpu::Buffer,
}

/// The scene's instances as composed ones: their object rows in the composed table, and a part table
/// whose only part (row 0, which every synthetic cluster names) is cooked at `level`. `min_part_px`
/// 0 thins nothing; `forced` is the header's forced level word.
fn composed_scene(g: &Gpu, s: &Scene, level: u32, forced: u32, min_part_px: f32) -> Composed {
    // The plant's own pixel error 1 is the cull's tau (1), so the cut is the reference's.
    composed_scene_with(
        g,
        s,
        level << helio_vg_format::composed::KIND_LEVEL_SHIFT,
        forced,
        [1.0, 1.0, min_part_px, 1.0, 0.0, 0.0, 1.0, 0.0],
    )
}

/// [`composed_scene`] with the part's whole `kind` word and the header's tuning (`MpTuning`:
/// pixel error, solid error scale, min part px, max boost, min twig px, max twig length px, max
/// twig widen, pad).
fn composed_scene_with(g: &Gpu, s: &Scene, kind: u32, forced: u32, tuning: [f32; 8]) -> Composed {
    use helio_vg_format::composed::{ComposedHeader, ComposedPart};
    let mut res = upload(g, s);
    let inst: Vec<GpuVgInstance> = s
        .instances
        .iter()
        .map(|i| GpuVgInstance {
            flags: i.inst.flags | INST_COMPOSED | INST_PUBLISHED,
            ..i.inst
        })
        .collect();
    res.instances = buf(g, "composed instances", &inst);
    let mut rows = Vec::new();
    for r in &s.instances {
        let m = r.matrix;
        rows.extend_from_slice(&object_row(m, [m[12], m[13], m[14], 300.0 * r.scale()]));
    }
    let objs = buf(g, "composed objects", &rows);
    let header = ComposedHeader {
        tuning,
        frame: 0,
        flags: 0,
        forced_level: forced,
        highlight: 0,
    };
    let part = ComposedPart {
        centre: [0.0; 3],
        radius: 1.0,
        axis: [0.0; 3],
        tube_radius: 0.0,
        piece: 0,
        kind,
        level_widen: 1.0,
        exponents: 0,
    };
    let mut table: Vec<u8> = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::bytes_of(&part));
    let parts = buf(g, "composed parts", &table);
    Composed { res, objs, parts }
}

fn composed_inputs(c: &Composed) -> VgCullInputs<'_> {
    VgCullInputs {
        published_objects: Some(&c.objs),
        composed_parts: Some(&c.parts),
        ..c.res.inputs()
    }
}

fn composed_frame(g: &Gpu, core: &mut VgCullCore, c: &Composed, eye: [f32; 3]) -> PhaseOut {
    set_camera(g, &c.res, eye);
    c.res.reset_feedback(g);
    let inputs = composed_inputs(c);
    core.begin_frame(
        &g.device,
        &g.queue,
        &VgCullFrame {
            width: W,
            height: H,
        },
        &inputs,
    );
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut rec = CommandRecorder::from_encoder(&mut enc);
        core.record_phase(
            &mut rec,
            &g.device,
            &g.queue,
            &c.res.camera,
            &inputs,
            None,
            0,
        );
    }
    g.queue.submit([enc.finish()]);
    collect(g, core, &c.res, 0).0
}

fn composed_core(g: &Gpu, report: bool) -> VgCullCore {
    VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            tile_density_limit: 0.0,
            prefetch_factor: 1.0,
            report,
            ..Default::default()
        },
    )
}

fn report_of(out: &PhaseOut) -> helio_vg_format::report::CladeFrameReport {
    helio_pass_vg_cull::VgCullStats::report_from_state_words(&out.state).expect("report block")
}

#[test]
fn the_clade_report_is_zero_unless_asked_and_then_counts_the_cut_by_level() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let c = composed_scene(&g, &s, 3, 0, 0.0);
    let eye = [31.0, 0.0, 300.0];
    let v = set_camera(&g, &c.res, eye);
    let (want, _) = expected(&s, &v, 1.0, VgMode::Auto);
    assert!(!want.is_empty());
    let want_triangles = triangle_count(&s, &want);

    // Not asked for: the cut is drawn and the block stays zero.
    let mut off = composed_core(&g, false);
    composed_frame(&g, &mut off, &c, [1.0e7, 0.0, 300.0]);
    let out_off = composed_frame(&g, &mut off, &c, eye);
    let out = out_off;
    assert_eq!(
        out.state[stats_index(stats::EMITTED)] as usize,
        want.len(),
        "a composed instance draws the reference's cut"
    );
    assert_eq!(
        report_of(&out),
        Default::default(),
        "no report asked for: no counter written"
    );

    // Asked for: the same cut, counted at level 3 (the part's), equal to the CPU reference.
    let mut on = composed_core(&g, true);
    composed_frame(&g, &mut on, &c, [1.0e7, 0.0, 300.0]);
    let out_on = composed_frame(&g, &mut on, &c, eye);
    let (off_items, out) = (out.items, out_on);
    assert_eq!(
        out.state[stats_index(stats::EMITTED)] as usize,
        want.len(),
        "the report does not change the cut"
    );
    let r = report_of(&out);
    assert_eq!(r.level_clusters[3] as usize, want.len());
    assert_eq!(r.level_triangles[3], want_triangles);
    assert_eq!(
        r.totals(),
        (want.len() as u32, want_triangles),
        "no other level is counted"
    );
    assert_eq!(r.instances_walked, 1);
    assert_eq!((r.instances_not_ready, r.instances_impostor), (0, 0));
    assert_eq!(
        r.clusters_kept + r.clusters_thinned,
        want.len() as u32,
        "every cluster is judged once"
    );
    assert_eq!(
        (
            r.clusters_thinned,
            r.clusters_enlarged,
            r.clusters_enlarged_more
        ),
        (0, 0, 0),
        "min_part_px 0 thins and enlarges nothing"
    );
    // The drawn set itself is identical with and without the report.
    assert_eq!(out.items, off_items);
}

fn stats_index(i: u32) -> usize {
    (state::STATS + i) as usize
}

#[test]
fn a_forced_level_draws_that_level_of_every_piece_whatever_its_error() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let eye = [31.0, 0.0, 300.0];
    let emitted = |level: u32, forced: u32| -> u32 {
        let c = composed_scene(&g, &s, level, forced, 0.0);
        let mut core = composed_core(&g, false);
        composed_frame(&g, &mut core, &c, [1.0e7, 0.0, 300.0]);
        let out = composed_frame(&g, &mut core, &c, eye);
        out.state[stats_index(stats::EMITTED)]
    };
    let cut = emitted(3, 0);
    // The part is cooked at level 3: forcing level 4 (word 5) or any level above draws it only as the
    // coarsest of its chain, i.e. its root clusters; forcing level 3 (word 4) draws every cluster of it
    // the traversal reaches; forcing a finer one (words 1 to 3) draws none.
    let at_level = emitted(3, 4);
    let coarser_chain_end = emitted(3, 5);
    assert_eq!(emitted(3, 1), 0);
    assert_eq!(
        emitted(3, 3),
        0,
        "a level 3 part is not level 2, and its chain does not end before 2"
    );
    assert!(
        at_level > cut,
        "the forced level ignores the error test: {at_level} vs the cut's {cut}"
    );
    assert!(
        coarser_chain_end > 0 && coarser_chain_end < at_level,
        "only the chain's roots: {coarser_chain_end}"
    );
}

// ── The report and the forced level against the draw lists ──────────────────
// Ground truth is what the GPU wrote to the bins and the CPU twins of the part rules, never the
// report's own words.

/// `MP_KIND_FOLIAGE`: the part is thinned by its size.
const PART_FOLIAGE: u32 = 4;

/// [`scene`] with one part row a cluster (row = the cluster's index in the DAG), each at its
/// cluster's level and of one of three sizes: never thinned near, thinned a little, thinned hard.
fn one_part_per_cluster() -> (Scene, Vec<helio_vg_format::composed::ComposedPart>) {
    use helio_vg_format::composed::{ComposedPart, KIND_LEVEL_SHIFT};
    let mut s = scene(false);
    let parts = (0..s.dag.clusters.len())
        .map(|i| {
            s.dag.clusters[i].flags |= (i as u32) << GpuCluster::PART_SHIFT;
            ComposedPart {
                radius: [20.0, 1.2, 0.05][i % 3],
                piece: i as u32,
                kind: PART_FOLIAGE | s.dag.level[i] << KIND_LEVEL_SHIFT,
                level_widen: 1.0,
                ..Default::default()
            }
        })
        .collect();
    (s, parts)
}

fn composed_parts_scene(
    g: &Gpu,
    s: &Scene,
    parts: &[helio_vg_format::composed::ComposedPart],
    tuning: [f32; 8],
    forced: u32,
) -> Composed {
    use helio_vg_format::composed::ComposedHeader;
    let mut c = composed_scene_with(g, s, PART_FOLIAGE, forced, tuning);
    let header = ComposedHeader {
        tuning,
        forced_level: forced,
        ..Default::default()
    };
    let mut table: Vec<u8> = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::cast_slice(parts));
    c.parts = buf(g, "a row per cluster", &table);
    c
}

/// One frame at `eye` with no history of an earlier view.
fn composed_drawn(g: &Gpu, c: &Composed, report: bool, eye: [f32; 3]) -> PhaseOut {
    let mut core = composed_core(g, report);
    composed_frame(g, &mut core, c, [1.0e7, 0.0, 300.0]);
    composed_frame(g, &mut core, c, eye)
}

/// The drawn (instance, cluster slot) pairs, whatever their bin.
fn drawn_clusters(out: &PhaseOut) -> BTreeSet<(u32, u32)> {
    out.items.iter().map(|&(i, slot, _)| (i, slot)).collect()
}

/// The view-projection [`set_camera`] writes, as columns.
fn view_projection(eye: [f32; 3]) -> [[f32; 4]; 4] {
    let eye_v = glam::Vec3::from(eye);
    let view = glam::camera::rh::view::look_at_mat4(
        eye_v,
        glam::Vec3::new(eye[0], 0.0, 0.0),
        glam::Vec3::Y,
    );
    (helio_core::depth::perspective(FOV, W as f32 / H as f32, 0.1) * view).to_cols_array_2d()
}

#[test]
fn every_counter_of_the_clade_report_matches_what_was_drawn() {
    use helio_vg_format::composed::{part_placed, part_survives, ComposedHeader};
    use helio_vg_format::report::{CladeFrameReport, ENLARGED_MIN, ENLARGED_MORE, LEVELS};
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let (s, parts) = one_part_per_cluster();
    // Thinning off, then parts under 20 px thinned and enlarged up to 4 times.
    let whole = [1.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0];
    let thinning = [1.0, 1.0, 20.0, 4.0, 0.0, 0.0, 1.0, 0.0];
    let header = ComposedHeader {
        tuning: thinning,
        ..Default::default()
    };
    let (mut plain_seen, mut enlarged_seen, mut more_seen, mut thinned_seen) = (0, 0, 0, 0);
    let mut levels_seen = BTreeSet::new();
    for eye in [[31.0, 0.0, 300.0], [31.0, 0.0, 1500.0], [31.0, 0.0, 4000.0]] {
        // Every cluster of the cut: all of the scene's visible instances lie inside the frustum.
        let cut = drawn_clusters(&composed_drawn(
            &g,
            &composed_parts_scene(&g, &s, &parts, whole, 0),
            false,
            eye,
        ));
        let out = composed_drawn(
            &g,
            &composed_parts_scene(&g, &s, &parts, thinning, 0),
            true,
            eye,
        );
        let drawn = drawn_clusters(&out);
        assert!(!drawn.is_empty() && drawn.is_subset(&cut));

        let vp = view_projection(eye);
        let mut want = CladeFrameReport::default();
        let mut triangles = 0;
        for &(inst, slot) in &cut {
            let index = s.dag.index_of(slot);
            let matrix = s.instances[inst as usize].matrix;
            let m: [[f32; 4]; 4] =
                std::array::from_fn(|c| std::array::from_fn(|r| matrix[c * 4 + r]));
            let part = &parts[index];
            let survives = part_survives(&header, 0, part, &m, &vp, H as f32);
            assert_eq!(
                drawn.contains(&(inst, slot)),
                survives,
                "eye {eye:?}: cluster {index} of instance {inst}"
            );
            if !survives {
                want.clusters_thinned += 1;
                continue;
            }
            let level = (s.dag.level[index] as usize).min(LEVELS - 1);
            let tris = s.dag.clusters[index].counts_material & 0xff;
            levels_seen.insert(level);
            triangles += tris;
            want.level_clusters[level] += 1;
            want.level_triangles[level] += tris;
            want.clusters_kept += 1;
            // No axis: the enlargement is the same every way, the first diagonal term.
            let grow = part_placed(&header, 0, part, &m, &vp, H as f32).expect("survives")[0][0];
            if grow > ENLARGED_MORE {
                want.clusters_enlarged_more += 1;
            } else if grow > ENLARGED_MIN {
                want.clusters_enlarged += 1;
            }
        }
        want.instances_walked = cut
            .iter()
            .map(|&(inst, _)| inst)
            .collect::<BTreeSet<_>>()
            .len() as u32;
        assert_eq!(
            want.instances_walked, 2,
            "the third instance is outside the frustum"
        );
        assert_eq!(report_of(&out), want, "eye {eye:?}");
        assert_eq!(out.state[stats_index(stats::EMITTED)] as usize, drawn.len());
        assert_eq!(out.state[stats_index(stats::TRIANGLES)], triangles);

        thinned_seen += want.clusters_thinned;
        enlarged_seen += want.clusters_enlarged;
        more_seen += want.clusters_enlarged_more;
        plain_seen += want.clusters_kept - want.clusters_enlarged - want.clusters_enlarged_more;
    }
    // The scene exercises every bucket, or the comparisons above would prove less than they say.
    assert!(
        plain_seen > 0 && enlarged_seen > 0 && more_seen > 0 && thinned_seen > 0,
        "{plain_seen} {enlarged_seen} {more_seen} {thinned_seen}"
    );
    assert!(levels_seen.len() >= 2, "{levels_seen:?}");
}

#[test]
fn the_clade_report_counts_the_instances_it_does_not_walk() {
    use helio_vg_format::report::CladeFrameReport;
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let (mut s, parts) = one_part_per_cluster();
    let whole = [1.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0];

    // No asset is resident: every instance that reaches the cull is counted as not ready.
    let c = composed_parts_scene(&g, &s, &parts, whole, 0);
    g.queue
        .write_buffer(&c.res.bases, 12, bytemuck::bytes_of(&0u32));
    let out = composed_drawn(&g, &c, true, [31.0, 0.0, 300.0]);
    assert!(out.items.is_empty());
    assert_eq!(
        report_of(&out),
        CladeFrameReport {
            instances_not_ready: s.instances.len() as u32,
            ..Default::default()
        }
    );

    // Impostors take the instances narrower than the switch, before any frustum test.
    for i in &mut s.instances {
        i.inst.flags |= INST_IMPOSTOR;
    }
    let eye = [31.0, 0.0, 2000.0];
    let switch = helio_mesh_api::ImpostorSwitch {
        size: helio_core::DisplayPixels(512.0),
        dissolve_band: 0.0,
    };
    let c = composed_parts_scene(&g, &s, &parts, whole, 0);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            tile_density_limit: 0.0,
            prefetch_factor: 1.0,
            report: true,
            impostor_switch: switch,
            ..Default::default()
        },
    );
    composed_frame(&g, &mut core, &c, [1.0e7, 0.0, 300.0]);
    let out = composed_frame(&g, &mut core, &c, eye);
    let projection_y = set_camera(&g, &c.res, eye).proj_y;
    let taken = s
        .instances
        .iter()
        .filter(|i| {
            let centre = glam::Vec3::new(i.matrix[12], i.matrix[13], i.matrix[14]);
            let distance = centre.distance(glam::Vec3::from(eye));
            helio_mesh_api::impostor_takes(
                distance,
                300.0 * i.scale(),
                projection_y,
                H as f32,
                switch,
            )
        })
        .count() as u32;
    assert!(
        taken > 0 && (taken as usize) < s.instances.len(),
        "{taken} taken: the eye must split them"
    );
    let report = report_of(&out);
    let walked = out
        .items
        .iter()
        .map(|&(i, ..)| i)
        .collect::<BTreeSet<_>>()
        .len() as u32;
    assert_eq!(report.instances_impostor, taken);
    assert_eq!(report.instances_walked, walked);
    assert_eq!(report.instances_not_ready, 0);
}

#[test]
fn a_forced_level_draws_exactly_that_level_and_the_shorter_chains_ends() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let (s, parts) = one_part_per_cluster();
    let whole = [1.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0];
    let coarsest = *s.dag.level.iter().max().expect("levels");
    for forced in 0..=coarsest + 1 {
        let out = composed_drawn(
            &g,
            &composed_parts_scene(&g, &s, &parts, whole, forced + 1),
            false,
            [31.0, 0.0, 300.0],
        );
        // Instances 0 and 1 are wholly in the frustum, instance 2 wholly outside.
        let want: BTreeSet<(u32, u32)> = (0..2)
            .flat_map(|inst| (0..s.dag.clusters.len()).map(move |i| (inst, i)))
            .filter(|&(_, i)| {
                s.dag.level[i] == forced
                    || (s.dag.level[i] < forced && s.dag.clusters[i].parent_error == f32::INFINITY)
            })
            .map(|(inst, i)| (inst, s.dag.slot_of(i)))
            .collect();
        assert!(!want.is_empty());
        assert_eq!(drawn_clusters(&out), want, "forced level {forced}");
    }
}

/// The walk tests a subtree by its box, not by the much larger sphere its error is projected at:
/// with the boxes of a group's node outside the view, none of its clusters becomes a job.
#[test]
fn a_subtree_whose_box_is_outside_the_view_costs_no_cluster_test() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let run = |s: &Scene| {
        let r = upload(&g, s);
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                ..Default::default()
            },
        );
        core.config.root_shortcut = false;
        let (out, _) = frame_at(&g, &mut core, &r, [-87.0, 0.0, 60.0]);
        let stat = |i: u32| out.state[(state::STATS + i) as usize];
        (
            out.items.len(),
            stat(stats::CLUSTERS_TESTED),
            stat(stats::CULLED_FRUSTUM),
        )
    };
    let mut s = one_instance_scene(false);
    let (drawn, tested, _) = run(&s);
    assert!(
        drawn > 0 && tested as usize >= drawn,
        "the scene shows nothing: {drawn} of {tested}"
    );

    // The leaves' boxes behind the eye; the instance's own (its root node's) stay.
    let root = s.dag.root_node as usize;
    let mut moved = 0;
    for (_, node) in s
        .dag
        .nodes
        .iter_mut()
        .enumerate()
        .filter(|(n, _)| *n != root)
    {
        for k in 0..4 {
            if node.children[k] != helio_vg_format::NODE_INVALID
                && node.children[k] & helio_vg_format::NODE_LEAF_BIT != 0
            {
                node.boxes[k].center[2] += 1.0e4;
                moved += 1;
            }
        }
    }
    assert!(moved > 0);
    let (drawn, tested, outside) = run(&s);
    assert_eq!(
        (drawn, tested),
        (0, 0),
        "a group outside the view was opened"
    );
    assert!(outside > 0);
}

// ── The instance stage, counted seeding, bounded work and the two-pass run ──

fn statx(out: &PhaseOut, i: u32) -> u32 {
    out.state[(state::STATS_EXT + i) as usize]
}

/// A run whose instances are all seeded (no tree), as the portal run's are.
fn seeded_config() -> VgCullConfig {
    VgCullConfig {
        two_phase_occlusion: false,
        initial_bin_capacity: 4096,
        tau_px: 2.0,
        ..Default::default()
    }
}

fn seeded_inputs<'a>(r: &'a Resources, counts: Option<&'a wgpu::Buffer>) -> VgCullInputs<'a> {
    VgCullInputs {
        tree: None,
        first_seeded: 0,
        instance_count_words: counts,
        ..r.inputs()
    }
}

fn seeded_begin(g: &Gpu, core: &mut VgCullCore, inputs: &VgCullInputs<'_>) {
    core.begin_frame(
        &g.device,
        &g.queue,
        &VgCullFrame {
            width: W,
            height: H,
        },
        inputs,
    );
}

fn seeded_phase(
    g: &Gpu,
    core: &mut VgCullCore,
    r: &Resources,
    inputs: &VgCullInputs<'_>,
    hiz: Option<&wgpu::TextureView>,
    aux: Option<&wgpu::TextureView>,
    phase: u32,
) -> PhaseOut {
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut rec = CommandRecorder::from_encoder(&mut enc);
        core.record_phase_over(
            &mut rec, &g.device, &g.queue, &r.camera, inputs, hiz, aux, phase,
        );
    }
    g.queue.submit([enc.finish()]);
    collect(g, core, r, phase as usize).0
}

fn instances_of(items: &BTreeSet<Item>) -> BTreeSet<u32> {
    items.iter().map(|i| i.0).collect()
}

/// R1: the instance job writes one context row an instance it walks, with what its jobs and the
/// raster read, and no row for an instance it rejects whole.
#[test]
fn the_instance_job_writes_a_context_for_each_instance_it_walks_and_none_for_one_it_rejects() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            initial_bin_capacity: 4096,
            tau_px: 2.0,
            ..Default::default()
        },
    );
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    begin(&g, &mut core, &r);
    run_phase(&g, &mut core, &r, 0);
    let (out, _) = collect(&g, &core, &r, 0);
    assert_eq!(
        out.items, want,
        "the instance tests leave the cut of visible instances unchanged"
    );

    let rows = s.instances.len();
    assert!(core.buffers().context_rows as usize >= rows);
    let words = read_words(&g, &core.buffers().contexts, rows as u64 * 20);
    let contexts: &[GpuVgInstanceContext] = bytemuck::cast_slice(&words);
    for (i, inst) in s.instances.iter().enumerate().take(2) {
        let c = contexts[i];
        let m = inst.matrix;
        assert!(c.written(), "instance {i} is walked");
        for row in 0..3 {
            assert_eq!(
                c.model[row],
                [m[row], m[4 + row], m[8 + row], m[12 + row]],
                "instance {i}, model row {row}"
            );
        }
        assert_eq!(c.scale, inst.scale());
        assert_eq!(c.err_scale, inst.inst.lod_error_scale);
        assert_eq!(c.tau, 2.0, "the run's threshold, no budget scale");
        assert_eq!(c.flags, inst.inst.flags);
        assert_eq!(
            (c.asset_slot, c.object_row),
            (inst.inst.asset_slot, inst.inst.object_row)
        );
        assert_eq!((c.parts_base, c.rank_base), (0, 0), "not composed");
    }
    // The third instance is far outside the frustum: rejected whole, before a row is written or
    // a node of it loaded.
    assert!(!contexts[2].written(), "a rejected instance has no context");
    assert_eq!(statx(&out, stats_ext::INSTANCES_FRUSTUM), 1);
    assert_eq!(statx(&out, stats_ext::INSTANCES_WALKED), 2);
    assert_eq!(
        (
            statx(&out, stats_ext::INSTANCES_SMALL),
            statx(&out, stats_ext::INSTANCES_OCCLUDED)
        ),
        (0, 0)
    );
    assert_eq!(statx(&out, stats_ext::SPIN_CUT), 0, "no wait was cut");
}

/// R1: an instance narrower than a pixel draws nothing; with the test off it draws the cut.
#[test]
fn an_instance_narrower_than_a_pixel_draws_nothing() {
    use helio_pass_vg_cull::reference::{
        instance_bound, instance_width_px, select_visible_clusters,
    };
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let r = upload(&g, &s);
    let eye = [-87.0, 0.0, 1.0e6];
    let v = set_camera(&g, &r, eye);
    let slots = s.dag.slots(&s.resident);
    let (lookup, bounds) = (s.dag.lookup(), s.dag.bounds());
    let asset = s.dag.asset(&slots, &lookup, &bounds);
    let bound = instance_bound(&asset).expect("the root has children");
    let width = instance_width_px(&v, &s.instances[0], bound);
    assert!(
        width > 0.0 && width < 1.0,
        "the test needs a sub-pixel instance: {width} px"
    );
    assert!(select_visible_clusters(
        &asset,
        &v,
        1.0,
        &s.instances[0],
        helio_pass_vg_cull::INSTANCE_MIN_PX
    )
    .drawn
    .is_empty());

    let config = |min_instance_px: f32| VgCullConfig {
        two_phase_occlusion: false,
        initial_bin_capacity: 4096,
        min_instance_px,
        ..Default::default()
    };
    let mut on = VgCullCore::new(&g.device, config(helio_pass_vg_cull::INSTANCE_MIN_PX));
    let (out, _) = frame_at(&g, &mut on, &r, eye);
    assert!(out.items.is_empty(), "under a pixel: nothing drawn");
    assert_eq!(statx(&out, stats_ext::INSTANCES_SMALL), 1);
    assert_eq!(
        out.state[stats_index(stats::CLUSTERS_TESTED)],
        0,
        "no cluster of it was loaded"
    );

    let mut off = VgCullCore::new(&g.device, config(0.0));
    let (out, _) = frame_at(&g, &mut off, &r, eye);
    let (want, _) = expected(&s, &v, 1.0, VgMode::Auto);
    assert!(!want.is_empty());
    assert_eq!(out.items, want, "the test off: the coverage-complete cut");
    assert_eq!(statx(&out, stats_ext::INSTANCES_SMALL), 0);

    // Wide enough again: drawn with the test on.
    let near = [-87.0, 0.0, 400.0];
    let v = set_camera(&g, &r, near);
    let mut on = VgCullCore::new(&g.device, config(helio_pass_vg_cull::INSTANCE_MIN_PX));
    let (out, _) = frame_at(&g, &mut on, &r, near);
    assert_eq!(out.items, expected(&s, &v, 1.0, VgMode::Auto).0);
}

/// R1: a run that seeds its instances seeds the rows its producer counted, and reads none past
/// them; without a count it seeds every row.
#[test]
fn seeding_follows_the_producer_s_count_and_reads_no_row_past_it() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let rows = s.instances.len() as u32;
    // (count the producer wrote, instances that may then be drawn, rows the seeding covers).
    // Instances 0 and 1 are in view; 2 is outside the frustum.
    for (count, drawn, live) in [
        (Some(1u32), vec![0u32], 1u32),
        (Some(2), vec![0, 1], 2),
        (Some(rows), vec![0, 1], rows),
        // A count past the buffer is clamped to its rows.
        (Some(100), vec![0, 1], rows),
        (Some(0), vec![], 0),
        (None, vec![0, 1], rows),
    ] {
        let counts = count.map(|n| buf(&g, "instance count", &[n, 0, 0, 0]));
        let inputs = seeded_inputs(&r, counts.as_ref());
        let mut core = VgCullCore::new(&g.device, seeded_config());
        seeded_begin(&g, &mut core, &inputs);
        let out = seeded_phase(&g, &mut core, &r, &inputs, None, None, 0);
        assert_eq!(
            instances_of(&out.items),
            drawn.iter().copied().collect::<BTreeSet<u32>>(),
            "count {count:?}"
        );
        assert_eq!(
            read_words(&g, core.seed_block_buffer(), 1),
            [live],
            "count {count:?}: the seeding covers the live rows"
        );
        // Instances reaching their job: the live rows (2 is then rejected by the frustum).
        let reached =
            statx(&out, stats_ext::INSTANCES_WALKED) + statx(&out, stats_ext::INSTANCES_FRUSTUM);
        assert_eq!(reached, live, "count {count:?}");
        assert_eq!(out.state[stats_index(stats::JOB_OVERFLOW)], 0);
    }
}

/// A seeded run's instances take no room in the job queue: many more rows than it holds lose
/// nothing, disabled rows among them draw nothing, and the cut is the reference's for any
/// workgroup count, in one phase and split over two.
#[test]
fn a_seeded_run_loses_no_instance_to_a_queue_smaller_than_its_rows() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let mut s = scene(false);
    let template = s.instances[0];
    s.instances = (0..1500u32)
        .map(|i| {
            let mut instance = template;
            instance.matrix[12] = (i % 50) as f32 * 3.0 - 75.0;
            instance.matrix[13] = (i / 50) as f32 * 3.0 - 45.0;
            instance.inst.object_row = i;
            if i % 7 == 3 {
                instance.inst.flags = 0;
            }
            instance
        })
        .collect();
    let r = upload(&g, &s);
    let view = set_camera(&g, &r, [0.0, 0.0, 3000.0]);
    let (all, _) = expected(&s, &view, 2.0, VgMode::Auto);
    let want: BTreeSet<Item> = all.into_iter().filter(|i| i.0 % 7 != 3).collect();
    assert!(
        instances_of(&want).len() > 1000,
        "the test needs more drawn instances than queue slots"
    );
    let inputs = seeded_inputs(&r, None);
    for (max_groups, two_phase) in [(1, false), (256, false), (512, false), (512, true)] {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                max_groups,
                two_phase_occlusion: two_phase,
                initial_bin_capacity: 65536,
                initial_queue_capacity: 256,
                ..seeded_config()
            },
        );
        seeded_begin(&g, &mut core, &inputs);
        assert_eq!(
            core.buffers().queue_capacity,
            256,
            "the frame names no demand"
        );
        let early = seeded_phase(&g, &mut core, &r, &inputs, None, None, 0);
        let mut items = early.items.clone();
        let mut last = early;
        if two_phase {
            last = seeded_phase(&g, &mut core, &r, &inputs, None, None, 1);
            assert!(
                items.is_disjoint(&last.items),
                "a cluster drawn in both phases"
            );
            items.extend(last.items.iter().copied());
        }
        let what = format!("groups={max_groups}, two_phase={two_phase}");
        assert_eq!(items, want, "{what}");
        assert_eq!(last.state[stats_index(stats::JOB_OVERFLOW)], 0, "{what}");
        assert_eq!(last.state[state::OUTSTANDING as usize], 0, "{what}");
        assert_eq!(statx(&last, stats_ext::SPIN_CUT), 0, "{what}");
        for q in 0..2 {
            assert_eq!(
                last.state[(state::Q_AVAIL + q) as usize],
                0,
                "{what}: queue {q} still counts jobs"
            );
        }
        let words = read_words(&g, &core.buffers().queues, 2 * 2 * 256);
        assert!(
            words.iter().all(|w| *w == 0),
            "{what}: a slot was left written"
        );
    }
}

fn two_instances(swapped: bool) -> Scene {
    let dag = build(64, true);
    let resident = vec![true; dag.page_count()];
    let mk = |t: [f32; 3], s: f32, lod: f32, row: u32| {
        RefInstance::translated_scaled(
            t,
            s,
            GpuVgInstance {
                asset_slot: 0,
                flags: INST_ENABLED,
                lod_error_scale: lod,
                object_row: row,
            },
        )
    };
    let instances = if swapped {
        vec![
            mk([0.0, 0.0, 0.0], 2.0, 0.5, 0),
            mk([-150.0, 0.0, 0.0], 1.0, 1.0, 1),
        ]
    } else {
        vec![
            mk([-150.0, 0.0, 0.0], 1.0, 1.0, 0),
            mk([0.0, 0.0, 0.0], 2.0, 0.5, 1),
        ]
    };
    Scene {
        dag,
        resident,
        instances,
    }
}

/// The scene's rows walked through the tree and the published ones after them, seeded, are one
/// cut: the same clusters as either way alone, in one phase and in two, a row in only one of them.
#[test]
fn seeded_rows_after_the_tree_s_join_its_cut() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    // The tree holds the scene's three rows; two more follow, one of them past the count.
    let base = scene(false);
    let tree = upload(&g, &base);
    let mut s = scene(false);
    let first_seeded = s.instances.len() as u32;
    for x in [60.0, -60.0] {
        let mut more = s.instances[0];
        more.matrix[13] += x;
        more.inst.object_row = s.instances.len() as u32;
        s.instances.push(more);
    }
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (all, _) = expected(&s, &v, 2.0, VgMode::Auto);
    let want: BTreeSet<Item> = all.into_iter().filter(|i| i.0 <= first_seeded).collect();
    assert!(instances_of(&want).contains(&0) && instances_of(&want).contains(&first_seeded));
    let count = buf(&g, "published count", &[1u32, 0, 0, 0]);
    let inputs = VgCullInputs {
        tree: tree.inputs().tree,
        first_seeded,
        instance_count_words: Some(&count),
        ..r.inputs()
    };
    for two_phase in [false, true] {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: two_phase,
                ..seeded_config()
            },
        );
        seeded_begin(&g, &mut core, &inputs);
        let mut out = seeded_phase(&g, &mut core, &r, &inputs, None, None, 0);
        if two_phase {
            assert!(out.items.is_empty(), "a cold early phase defers everything");
            out = seeded_phase(&g, &mut core, &r, &inputs, None, None, 1);
        }
        assert_eq!(out.items, want, "two_phase={two_phase}");
        assert_eq!(out.state[stats_index(stats::JOB_OVERFLOW)], 0);
        assert_eq!(out.state[state::OUTSTANDING as usize], 0);
    }
}

/// A run drawn over other drawers: one exact phase against the depth they left.
#[test]
fn a_run_over_current_depth_drops_what_it_hides_in_one_phase() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = two_instances(false);
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    assert!(!want.is_empty());
    let inputs = seeded_inputs(&r, None);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: true,
            current_hiz: true,
            ..seeded_config()
        },
    );
    assert!(!core.two_phase());
    seeded_begin(&g, &mut core, &inputs);
    let out = seeded_phase(
        &g,
        &mut core,
        &r,
        &inputs,
        Some(&hiz_texture(&g, 0.0)),
        None,
        0,
    );
    assert_eq!(out.items, want, "everything not hidden is drawn at once");
    seeded_begin(&g, &mut core, &inputs);
    let out = seeded_phase(
        &g,
        &mut core,
        &r,
        &inputs,
        Some(&hiz_texture(&g, 1.0)),
        None,
        0,
    );
    assert!(out.items.is_empty());
    assert_eq!(
        statx(&out, stats_ext::INSTANCES_OCCLUDED),
        2,
        "whole instances at a time"
    );
}

/// A run over this frame's depth, two-pass.
fn two_pass_config() -> VgCullConfig {
    VgCullConfig {
        two_phase_occlusion: true,
        current_hiz: true,
        two_pass_over_current_hiz: true,
        ..seeded_config()
    }
}

/// The owner's rule for a run drawn over other drawers: last frame's visible set first, then
/// everything else retested against this frame's depth, so nothing this frame's depth leaves
/// visible is missing.
#[test]
fn a_two_pass_run_over_current_depth_defers_replays_and_drops_what_a_pyramid_hides() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = two_instances(false);
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    assert!(!want.is_empty());
    let inputs = seeded_inputs(&r, None);
    let mut core = VgCullCore::new(&g.device, two_pass_config());
    assert!(core.two_phase());
    let (hides_all, hides_nothing) = (hiz_texture(&g, 1.0), hiz_texture(&g, 0.0));
    let deferred = |out: &PhaseOut| out.state[stats_index(stats::DEFERRED)];

    // Frame 1: nothing was visible before. The early phase draws nothing and defers every
    // instance; the late phase draws them all (no pyramid hides them).
    seeded_begin(&g, &mut core, &inputs);
    let p0 = seeded_phase(&g, &mut core, &r, &inputs, Some(&hides_nothing), None, 0);
    assert!(p0.items.is_empty(), "a cold early phase draws nothing");
    assert_eq!(deferred(&p0), 2, "each instance is deferred whole");
    let p1 = seeded_phase(&g, &mut core, &r, &inputs, Some(&hides_nothing), None, 1);
    assert_eq!(
        p1.items, want,
        "the late phase draws what was deferred: nothing is missing"
    );

    // Frame 2: last frame's visible set is drawn early; the late phase has nothing left.
    seeded_begin(&g, &mut core, &inputs);
    let p0 = seeded_phase(
        &g,
        &mut core,
        &r,
        &inputs,
        Some(&hides_nothing),
        Some(&hides_nothing),
        0,
    );
    assert_eq!(
        p0.items, want,
        "the early phase replays last frame's visible set"
    );
    let p1 = seeded_phase(&g, &mut core, &r, &inputs, Some(&hides_nothing), None, 1);
    assert!(p1.items.is_empty());

    // Frame 3: last frame's pyramid hides everything (the early phase's second pyramid), this
    // frame's depth hides nothing: all deferred, then all drawn late. Nothing pops.
    seeded_begin(&g, &mut core, &inputs);
    let p0 = seeded_phase(
        &g,
        &mut core,
        &r,
        &inputs,
        Some(&hides_nothing),
        Some(&hides_all),
        0,
    );
    assert!(
        p0.items.is_empty(),
        "what last frame's pyramid hides waits for this frame's depth"
    );
    assert_eq!(
        p0.state[stats_index(stats::CULLED_OCCLUSION)],
        0,
        "the early phase drops nothing on last frame's depth"
    );
    let p1 = seeded_phase(&g, &mut core, &r, &inputs, Some(&hides_nothing), None, 1);
    assert_eq!(p1.items, want);

    // Frame 4: the depth the drawers before the run left hides everything: dropped early, whole
    // instances at a time, and nothing is left for the late phase.
    seeded_begin(&g, &mut core, &inputs);
    let p0 = seeded_phase(
        &g,
        &mut core,
        &r,
        &inputs,
        Some(&hides_all),
        Some(&hides_nothing),
        0,
    );
    assert!(p0.items.is_empty());
    assert_eq!(statx(&p0, stats_ext::INSTANCES_OCCLUDED), 2);
    let p1 = seeded_phase(&g, &mut core, &r, &inputs, Some(&hides_nothing), None, 1);
    assert!(p1.items.is_empty(), "nothing was deferred");

    // Frame 5: nothing was visible in frame 4, so all is deferred; the late phase drops what this
    // frame's depth hides.
    seeded_begin(&g, &mut core, &inputs);
    let p0 = seeded_phase(
        &g,
        &mut core,
        &r,
        &inputs,
        Some(&hides_nothing),
        Some(&hides_nothing),
        0,
    );
    assert!(p0.items.is_empty());
    let p1 = seeded_phase(&g, &mut core, &r, &inputs, Some(&hides_all), None, 1);
    assert!(p1.items.is_empty(), "hidden by this frame's depth");
    assert!(p1.state[stats_index(stats::CULLED_OCCLUSION)] > 0);

    // Without the second pass the same run is one exact phase, as before.
    let mut one = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_pass_over_current_hiz: false,
            ..two_pass_config()
        },
    );
    assert!(!one.two_phase());
    seeded_begin(&g, &mut one, &inputs);
    let p0 = seeded_phase(&g, &mut one, &r, &inputs, Some(&hides_nothing), None, 0);
    assert_eq!(
        p0.items, want,
        "one phase: everything not hidden is drawn at once"
    );
}

/// Takes the frame's depth pyramid out of the graph.
struct PyramidProbe {
    decls: Vec<PortDecl>,
    hiz: Port<Texture>,
    taken: Arc<Mutex<Option<wgpu::TextureView>>>,
}

impl PyramidProbe {
    fn new(taken: Arc<Mutex<Option<wgpu::TextureView>>>) -> Self {
        let mut io = Io::default();
        let hiz = io.read(HIZ.name, HIZ);
        Self {
            decls: io.into_ports(),
            hiz,
            taken,
        }
    }
}

impl RenderPass for PyramidProbe {
    fn name(&self) -> &'static str {
        "PyramidProbe"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        *self.taken.lock().unwrap() = ctx
            .texture(self.hiz)
            .map(|t| t.create_view(&Default::default()));
        Ok(())
    }
}

/// The same camera and the same scene rows every frame.
struct StillView {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera_buffer: wgpu::Buffer,
    camera: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for StillView {
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera_buffer
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera
    }
    fn camera_generation(&self) -> u64 {
        1
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
}

/// A wall in front of the scene is drawn once its pages arrive, while neither the camera nor the
/// scene's rows change: from the next frame on the early phase puts off what the wall covers. (A
/// pyramid kept from before drew all of it, for as long as the view stood still.)
#[test]
fn in_a_still_view_the_early_phase_hides_what_arrived_surfaces_cover() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = two_instances(false);
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    let (want, _) = expected(&s, &v, 2.0, VgMode::Auto);
    assert!(!want.is_empty());

    let target = |format, usage| {
        g.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("still view"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let color = target(
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::empty(),
    );
    let depth = target(
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::COPY_SRC,
    );
    let (color_view, depth_view) = (
        color.create_view(&Default::default()),
        depth.create_view(&Default::default()),
    );
    // What the frame's raster leaves in the depth: the sky, or the wall over all of it.
    let draw = |wall: bool| {
        let mut encoder = g.device.create_command_encoder(&Default::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("still view depth"),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if wall { 1.0 } else { 0.0 }),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        }));
        g.queue.submit([encoder.finish()]);
    };

    let (device, queue) = (Arc::new(g.device.clone()), Arc::new(g.queue.clone()));
    let taken = Arc::new(Mutex::new(None));
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(helio_pass_hiz::HiZBuildPass::new(
        &device, &queue, W, H,
    )));
    graph.add_pass(Box::new(PyramidProbe::new(Arc::clone(&taken))));
    graph.lock(W, H);
    let mut view = StillView {
        device,
        queue,
        camera_buffer: r.camera.clone(),
        camera: bytemuck::Zeroable::zeroed(),
        buffers: SceneBufferProjection::default(),
        frame: 0,
    };

    let inputs = seeded_inputs(&r, None);
    let mut core = VgCullCore::new(&g.device, two_pass_config());
    let (before_run, with_wall) = (hiz_texture(&g, 0.0), hiz_texture(&g, 1.0));
    draw(false);
    // The wall's pages arrive in frame 5: that frame draws it.
    for frame in 0..8u64 {
        let wall = frame >= 5;
        view.frame = frame;
        graph
            .execute(&view, &color_view, &depth_view)
            .expect("frame");
        let last = taken.lock().unwrap().clone().expect("the frame's pyramid");

        seeded_begin(&g, &mut core, &inputs);
        let early = seeded_phase(
            &g,
            &mut core,
            &r,
            &inputs,
            Some(&before_run),
            Some(&last),
            0,
        );
        let now = if wall { &with_wall } else { &before_run };
        seeded_phase(&g, &mut core, &r, &inputs, Some(now), None, 1);
        match frame {
            0 => {}
            1..=5 => assert_eq!(
                early.items, want,
                "frame {frame}: nothing in front in the last frame"
            ),
            _ => assert!(
                early.items.is_empty(),
                "frame {frame}: {} clusters behind the wall drawn early",
                early.items.len()
            ),
        }
        if frame == 6 {
            assert!(
                early.state[stats_index(stats::DEFERRED)] > 0,
                "put off, not dropped"
            );
        }
        draw(wall);
    }
}

/// The graph gives a texture's memory to the next one of its shape once its last declared reader
/// ran, and the pyramids all have one shape. So the cull declares every pyramid it takes: undeclared,
/// last frame's was overwritten with this frame's before the early phase read it, and it hid next to
/// nothing.
#[test]
fn no_other_pyramid_takes_the_memory_of_one_the_cull_still_reads() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let run = &VgRun::SETS;
    let (device, queue) = (Arc::new(g.device.clone()), Arc::new(g.queue.clone()));
    let mid_frame = |name, output| {
        Box::new(helio_pass_hiz::HiZBuildPass::mid_frame(
            &device, &queue, W, H, name, output,
        ))
    };
    let (early, late) = VgCullEarlyPass::pair_for(&device, two_pass_config(), run);
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(helio_pass_hiz::HiZBuildPass::new(
        &device, &queue, W, H,
    )));
    // Another drawer's, between the frame's pyramid and the run.
    let columns = run_columns(run);
    graph.add_pass(mid_frame("OtherHiZ", pyramid("other_hiz")));
    graph.add_pass(mid_frame(run.names.hiz_early, columns.hiz_early));
    graph.add_pass(Box::new(early));
    graph.add_pass(mid_frame(run.names.hiz_late, columns.hiz_late));
    graph.add_pass(Box::new(late));
    graph.lock(W, H);

    let data = graph.collect_frame_debug_data();
    let texture = |name: &str| {
        data.resources
            .iter()
            .find(|r| r.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    let last = texture(HIZ.name);
    let early = texture(run.hiz_early);
    let late = texture(run.hiz_late);
    for other in [texture("other_hiz"), early] {
        assert_ne!(
            other.alias, last.alias,
            "{} is written over last frame's pyramid",
            other.name
        );
    }
    // Their readers follow their writers: the early cull reads both, the late cull its own.
    assert!(last.last_read_pass > early.first_write_pass);
    assert!(early.last_read_pass > early.first_write_pass);
    assert!(late.last_read_pass > late.first_write_pass);
}

/// A seeded run's rows are a query's result, in another order every frame: its visibility and
/// hysteresis marks follow the instance (where it stands, what it draws), not the row.
#[test]
fn a_seeded_run_s_marks_follow_the_instance_when_its_rows_change_order() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let (a, b) = (two_instances(false), two_instances(true));
    let (ra, rb) = (upload(&g, &a), upload(&g, &b));
    let eye = [31.0, 0.0, 400.0];
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: true,
            ..seeded_config()
        },
    );
    // Two frames in the first order: cold, then everything visible early.
    for _ in 0..2 {
        set_camera(&g, &ra, eye);
        let inputs = seeded_inputs(&ra, None);
        seeded_begin(&g, &mut core, &inputs);
        seeded_phase(&g, &mut core, &ra, &inputs, None, None, 0);
        seeded_phase(&g, &mut core, &ra, &inputs, None, None, 1);
    }
    // The same instances, their rows swapped: still last frame's visible set.
    let v = set_camera(&g, &rb, eye);
    let (want, _) = expected(&b, &v, 2.0, VgMode::Auto);
    let inputs = seeded_inputs(&rb, None);
    seeded_begin(&g, &mut core, &inputs);
    let p0 = seeded_phase(&g, &mut core, &rb, &inputs, None, None, 0);
    assert_eq!(
        p0.state[stats_index(stats::DEFERRED)],
        0,
        "no instance is new for having moved rows"
    );
    assert_eq!(p0.items, want, "drawn early, under its new row");
}

/// R7: a cluster wider on screen than the software tiers' bound takes the hardware raster, even
/// when its instance is locked to the software tier; a small one stays software.
#[test]
fn a_cluster_wider_than_the_software_bound_takes_the_hardware_raster() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let mut s = scene(false);
    for i in &mut s.instances {
        i.inst = i.inst.with_tier_lock(TierLock::SwRaster);
    }
    let r = upload(&g, &s);
    let v = set_camera(&g, &r, [31.0, 0.0, 400.0]);
    // (tau, whether some of the cut's clusters are wide): the roots at a huge tau, the leaves at a tiny one.
    for (tau, wide) in [(1.0e5f32, true), (0.01, false)] {
        let mut core = VgCullCore::new(
            &g.device,
            VgCullConfig {
                two_phase_occlusion: false,
                initial_bin_capacity: 4096,
                tau_px: tau,
                ..Default::default()
            },
        );
        begin(&g, &mut core, &r);
        run_phase(&g, &mut core, &r, 0);
        let (out, _) = collect(&g, &core, &r, 0);
        let (want, _) = expected(&s, &v, tau, VgMode::Auto);
        assert_eq!(out.items, want, "tau {tau}: the reference's bins");
        let hardware = out.items.iter().filter(|i| i.2 < BIN_SW).count();
        assert_eq!(
            statx(&out, stats_ext::SW_TOO_LARGE) as usize,
            hardware,
            "tau {tau}: each one counted"
        );
        if wide {
            assert!(
                hardware > 0,
                "tau {tau}: the larger roots are over the bound"
            );
        } else {
            assert_eq!(hardware, 0, "tau {tau}: a leaf is a few pixels wide");
            assert!(out.items.iter().all(|i| i.2 == BIN_SW));
        }
    }
}

/// R6 (cull side): a composed cluster of one part whose part is thinned out this frame is not
/// emitted; with thinning off the same cluster is.
#[test]
fn a_composed_cluster_whose_one_part_is_thinned_out_is_not_emitted() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    // `MP_KIND_FOLIAGE` of the part rules: the part is thinned by its size.
    const FOLIAGE: u32 = 4;
    let s = one_instance_scene(false);
    let eye = [31.0, 0.0, 300.0];
    let run = |tuning: [f32; 8]| -> PhaseOut {
        let c = composed_scene_with(&g, &s, FOLIAGE, 0, tuning);
        let mut core = composed_core(&g, true);
        composed_frame(&g, &mut core, &c, eye)
    };
    let v = {
        let c = composed_scene_with(&g, &s, FOLIAGE, 0, [1.0; 8]);
        set_camera(&g, &c.res, eye)
    };
    let (want, _) = expected(&s, &v, 1.0, VgMode::Auto);
    assert!(!want.is_empty());

    // Thinning off (`min_part_px` 0): every cluster of the cut is emitted.
    let kept = run([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    assert_eq!(kept.state[stats_index(stats::EMITTED)] as usize, want.len());
    assert_eq!(statx(&kept, stats_ext::CLUSTERS_THINNED), 0);

    // A part a few pixels wide against a huge `min_part_px` with a large `max_boost`: the density
    // is one in a million and rank 0's survivor threshold is far under its rank, so the part is
    // thinned out. Every cluster of the cut names that one part: none is emitted, each is
    // counted, and the report (which judges the same clusters) agrees.
    let thinned = run([1.0, 1.0, 1.0e6, 1.0e3, 0.0, 0.0, 1.0, 0.0]);
    assert_eq!(
        thinned.state[stats_index(stats::EMITTED)],
        0,
        "nothing of a thinned part reaches a bin"
    );
    assert!(thinned.items.is_empty());
    let dropped = statx(&thinned, stats_ext::CLUSTERS_THINNED);
    assert_eq!(dropped as usize, want.len(), "every cluster of the cut");
    let report = report_of(&thinned);
    assert_eq!(
        report.clusters_thinned, dropped,
        "the report's thinned count is the clusters dropped"
    );
    assert_eq!(report.clusters_kept, 0);
    assert_eq!(thinned.state[stats_index(stats::TRIANGLES)], 0);
}

/// A cluster's own part row (`ComposedPart::cluster`) decides for all its parts: with the drawn
/// ranks somewhere else on the circle nothing is emitted, and with the span turned onto them (the
/// placement's rank offset) every cluster of the cut is, although the parts are as small.
#[test]
fn a_composed_cluster_is_emitted_only_when_its_span_of_ranks_meets_the_drawn_ones() {
    use helio_vg_format::composed::{ComposedHeader, ComposedPart, ROW_RANK_WORD};
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    const FOLIAGE: u32 = 4;
    let s = one_instance_scene(false);
    let eye = [31.0, 0.0, 300.0];
    // Parts a few pixels wide thinned to one in nine.
    let tuning = [1.0, 1.0, 1.0e6, 3.0, 0.0, 0.0, 1.0, 0.0];
    let member = |piece: u32| ComposedPart {
        radius: 1.0,
        piece,
        kind: FOLIAGE,
        level_widen: 1.0,
        ..Default::default()
    };
    let (rank, row) = (
        helio_vg_format::composed::part_rank(7, 0),
        ComposedPart::cluster(&[member(7)]),
    );
    let run = |offset: u32| -> PhaseOut {
        let mut c = composed_scene_with(&g, &s, FOLIAGE, 0, tuning);
        let header = ComposedHeader {
            tuning,
            ..Default::default()
        };
        let mut table: Vec<u8> = bytemuck::bytes_of(&header).to_vec();
        table.extend_from_slice(bytemuck::cast_slice(&[row, member(7)]));
        c.parts = buf(&g, "a cluster's rows", &table);
        g.queue.write_buffer(
            &c.objs,
            u64::from(ROW_RANK_WORD) * 4,
            bytemuck::bytes_of(&offset),
        );
        let mut core = composed_core(&g, true);
        composed_frame(&g, &mut core, &c, eye)
    };
    let v = {
        let c = composed_scene_with(&g, &s, FOLIAGE, 0, tuning);
        set_camera(&g, &c.res, eye)
    };
    let (want, _) = expected(&s, &v, 1.0, VgMode::Auto);
    assert!(!want.is_empty());
    // Rank 0 is drawn at any density; rank 2^31 at none under a half.
    let drawn = run(0u32.wrapping_sub(rank));
    assert_eq!(
        drawn.state[stats_index(stats::EMITTED)] as usize,
        want.len()
    );
    assert_eq!(statx(&drawn, stats_ext::CLUSTERS_THINNED), 0);
    let hidden = run((1u32 << 31).wrapping_sub(rank));
    assert_eq!(hidden.state[stats_index(stats::EMITTED)], 0);
    assert_eq!(
        statx(&hidden, stats_ext::CLUSTERS_THINNED) as usize,
        want.len()
    );
    let (kept, thinned) = (report_of(&drawn), report_of(&hidden));
    assert_eq!(
        (kept.clusters_kept as usize, kept.clusters_thinned),
        (want.len(), 0)
    );
    assert_eq!(
        (thinned.clusters_kept, thinned.clusters_thinned as usize),
        (0, want.len())
    );
    assert_eq!(thinned.totals(), (0, 0), "a level counts what is emitted");
}

// ── Cull scopes (`clade.cull`): the same picture, less tested ────────────────

/// A cull against this frame's depth, one phase, no valve, `scope` asked for.
fn scoped_core(g: &Gpu, scope: VgCullScope) -> VgCullCore {
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            current_hiz: true,
            scope,
            initial_bin_capacity: 4096,
            tile_density_limit: 0.0,
            prefetch_factor: 1.0,
            ..Default::default()
        },
    );
    core.wait_for_pipelines(&g.device);
    core
}

/// One frame of a composed scene at `eye`, occluded by `hiz` where the scope reads it.
fn scoped_frame(
    g: &Gpu,
    core: &mut VgCullCore,
    c: &Composed,
    eye: [f32; 3],
    hiz: Option<&wgpu::TextureView>,
) -> PhaseOut {
    occluded_frame(g, core, &c.res, &composed_inputs(c), eye, hiz)
}

/// The early phase of one frame of `inputs` (over `res`) at `eye`, occluded by `hiz`.
fn occluded_frame(
    g: &Gpu,
    core: &mut VgCullCore,
    res: &Resources,
    inputs: &VgCullInputs<'_>,
    eye: [f32; 3],
    hiz: Option<&wgpu::TextureView>,
) -> PhaseOut {
    set_camera(g, res, eye);
    res.reset_feedback(g);
    core.begin_frame(
        &g.device,
        &g.queue,
        &VgCullFrame {
            width: W,
            height: H,
        },
        inputs,
    );
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut rec = CommandRecorder::from_encoder(&mut enc);
        core.record_phase(&mut rec, &g.device, &g.queue, &res.camera, inputs, hiz, 0);
    }
    g.queue.submit([enc.finish()]);
    collect(g, core, res, 0).0
}

/// Across views from wholly in sight to well off the screen edge, a narrower scope draws every
/// cluster the full one does, at the same levels (nothing outside the reference's cut), and the
/// plant scope draws the whole cut of a plant that is partly in view.
#[test]
fn every_cull_scope_keeps_every_visible_piece_and_the_same_cut() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let c = composed_scene(&g, &s, 0, 0, 0.0);
    // One core a scope, kept across the views (they differ by a sideways move only, which changes no
    // projected error).
    let mut cores = [VgCullScope::Full, VgCullScope::Frustum, VgCullScope::Plant]
        .map(|scope| scoped_core(&g, scope));
    let mut less_somewhere = false;
    for step in 0..24 {
        // The eye slides sideways, so the plant leaves the screen on one side.
        let eye = [31.0 + step as f32 * 25.0, 0.0, 300.0];
        let v = set_camera(&g, &c.res, eye);
        let cut: BTreeSet<(u32, u32)> = expected(&s, &v, 1.0, VgMode::Auto)
            .0
            .iter()
            .map(|&(i, slot, _)| (i, slot))
            .collect();
        // From far off first, so no refined groups are remembered and the cut is the stateless one.
        let [full, frustum, plant] = cores.each_mut().map(|core| {
            scoped_frame(&g, core, &c, [1.0e7, 0.0, 300.0], None);
            drawn_clusters(&scoped_frame(&g, core, &c, eye, None))
        });
        assert!(
            full.is_subset(&frustum),
            "step {step}: the frustum scope lost a visible piece"
        );
        assert!(
            full.is_subset(&plant),
            "step {step}: the plant scope lost a visible piece"
        );
        assert!(
            frustum.is_subset(&cut) && plant.is_subset(&cut),
            "step {step}: another level was drawn"
        );
        // With no pyramid the frustum scope tests what the full one does.
        assert_eq!(full, frustum, "step {step}");
        if !full.is_empty() {
            assert_eq!(
                plant, cut,
                "step {step}: a plant in view draws its whole cut"
            );
        }
        less_somewhere |= !full.is_empty() && full.len() < plant.len();
    }
    assert!(
        less_somewhere,
        "no view tests the difference: the full scope never dropped a piece"
    );
}

/// Behind an occluder: the full and plant scopes drop the plant, the frustum scope draws it (it
/// reads no depth). Behind nothing all three draw the same.
#[test]
fn only_the_frustum_scope_ignores_the_depth_pyramid() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let c = composed_scene(&g, &s, 0, 0, 0.0);
    // Far enough that the plant's grown sphere does not reach the near plane.
    let eye = [31.0, 0.0, 4000.0];
    for (depth, hidden) in [(1.0f32, true), (0.0, false)] {
        let hiz = hiz_texture(&g, depth);
        let draw = |scope| {
            drawn_clusters(&scoped_frame(
                &g,
                &mut scoped_core(&g, scope),
                &c,
                eye,
                Some(&hiz),
            ))
        };
        let full = draw(VgCullScope::Full);
        let frustum = draw(VgCullScope::Frustum);
        let plant = draw(VgCullScope::Plant);
        assert_eq!(full.is_empty(), hidden, "full, depth {depth}");
        assert_eq!(plant.is_empty(), hidden, "plant, depth {depth}");
        assert!(!frustum.is_empty(), "frustum, depth {depth}");
        assert!(full.is_subset(&frustum) && full.is_subset(&plant));
        if !hidden {
            assert_eq!(full, frustum);
        }
    }
}

/// Meshes share the run with plants, and the scope is the plants': a hidden mesh is dropped under
/// every one of them.
#[test]
fn a_mesh_is_tested_for_depth_under_every_cull_scope() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let r = upload(&g, &s);
    let eye = [31.0, 0.0, 4000.0];
    for (depth, hidden) in [(1.0f32, true), (0.0, false)] {
        let hiz = hiz_texture(&g, depth);
        for scope in [VgCullScope::Full, VgCullScope::Frustum, VgCullScope::Plant] {
            let out = occluded_frame(
                &g,
                &mut scoped_core(&g, scope),
                &r,
                &r.inputs(),
                eye,
                Some(&hiz),
            );
            assert_eq!(
                drawn_clusters(&out).is_empty(),
                hidden,
                "{scope:?}, depth {depth}"
            );
        }
    }
}

/// In a two-phase cull a plant nobody saw last frame waits for the late phase, except under the
/// frustum scope: what is not tested for depth has nothing to wait for.
#[test]
fn the_frustum_scope_defers_no_plant() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let c = composed_scene(&g, &s, 0, 0, 0.0);
    let eye = [31.0, 0.0, 300.0];
    // Seeded, as a producer's plants are: no tree node above them waits either.
    let inputs = VgCullInputs {
        tree: None,
        first_seeded: 0,
        ..composed_inputs(&c)
    };
    let draw = |scope, two_phase: bool| {
        let mut core = scoped_core(&g, scope);
        core.config.current_hiz = false;
        core.config.two_phase_occlusion = two_phase;
        drawn_clusters(&occluded_frame(&g, &mut core, &c.res, &inputs, eye, None))
    };
    assert!(draw(VgCullScope::Full, true).is_empty());
    let all = draw(VgCullScope::Full, false);
    assert!(!all.is_empty());
    assert_eq!(draw(VgCullScope::Frustum, true), all);
}

/// A narrower scope that overflows a bin that cannot grow is replaced by the full one, and says so.
#[test]
fn a_cull_scope_that_overflows_falls_back_to_full() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = one_instance_scene(false);
    let c = composed_scene(&g, &s, 0, 0, 0.0);
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            current_hiz: true,
            scope: VgCullScope::Frustum,
            initial_bin_capacity: 16,
            max_bin_capacity: 16,
            tau_px: 0.01,
            tile_density_limit: 0.0,
            ..Default::default()
        },
    );
    let eye = [31.0, 0.0, 300.0];
    let v = set_camera(&g, &c.res, eye);
    let mut bins = [0usize; BIN_COUNT as usize];
    for (_, _, bin) in expected(&s, &v, 0.01, VgMode::Auto).0 {
        bins[bin as usize] += 1;
    }
    assert!(
        bins.iter().any(|&n| n > 16),
        "the cut must not fit a bin: {bins:?}"
    );
    for _ in 0..8 {
        scoped_frame(&g, &mut core, &c, eye, None);
        g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if core.fell_back() {
            break;
        }
    }
    assert!(core.fell_back(), "the overflow was not noticed");
    assert_eq!(core.active_scope(), VgCullScope::Full);
    // Asking for the full scope clears it.
    core.config.scope = VgCullScope::Full;
    scoped_frame(&g, &mut core, &c, eye, None);
    assert!(!core.fell_back());
}

/// With a level cross-fade, the intervals the cull writes for the clusters on any leaf-to-root
/// path partition the dither's range: every pixel is drawn by exactly one level.
#[test]
fn a_level_fade_gives_every_pixel_to_exactly_one_level() {
    let Some(g) = gpu() else {
        eprintln!("skipping vg-cull GPU test: no adapter");
        return;
    };
    let s = scene(false);
    let r = upload(&g, &s);
    let slots = s.dag.slots(&s.resident);
    let config = VgCullConfig {
        level_fade_band: 0.5,
        initial_bin_capacity: 4096,
        ..stability_config()
    };
    let mut core = VgCullCore::new(
        &g.device,
        VgCullConfig {
            two_phase_occlusion: false,
            ..config
        },
    );
    let mut faded = 0usize;
    for dist in [300.0f32, 700.0] {
        // In steps finer than the band, so every group is seen inside it, where one whose clusters
        // are all too coarse still draws some of their pixels.
        for tau in (0..30).map(|step| 0.5 * 1.2f32.powi(step)) {
            core.config.tau_px = tau;
            set_camera(&g, &r, [31.0, 0.0, dist]);
            r.reset_feedback(&g);
            begin(&g, &mut core, &r);
            run_phase(&g, &mut core, &r, 0);
            let b = core.buffers();
            let st = read_words(&g, &b.state, state::WORDS as u64);
            assert_ne!(b.fade_base(), 0);
            let entries = BIN_COUNT as u64 * b.bin_capacity as u64;
            let words = read_words(&g, &b.visible, u64::from(b.fade_base()) * 2 + entries);
            // (instance, cluster index) -> [lo, hi)
            let mut drawn = std::collections::BTreeMap::new();
            for bin in 0..BIN_COUNT as usize {
                let o = state::RANGES as usize + bin * 2;
                for at in st[o]..st[o] + st[o + 1] {
                    let (inst, slot) = (words[at as usize * 2], words[at as usize * 2 + 1]);
                    let fade = words[(b.fade_base() * 2 + at) as usize];
                    let (lo, hi) = (fade & 0xffff, fade >> 16);
                    assert!(lo < hi, "an empty interval is not emitted");
                    faded += usize::from((lo, hi) != (0, FADE_ONE));
                    drawn.insert((inst, s.dag.index_of(slot)), (lo, hi));
                }
            }
            assert!(!slots.is_empty());
            // The third instance is outside the frustum.
            for inst in 0..2u32 {
                for leaf in 0..s.dag.clusters.len() {
                    if s.dag.level[leaf] != 0 {
                        continue;
                    }
                    let (mut at, mut covered) = (leaf, 0u32);
                    loop {
                        if let Some(&(lo, hi)) = drawn.get(&(inst, at)) {
                            assert!(
                                lo.abs_diff(covered) <= 2,
                                "dist={dist} tau={tau} inst={inst} leaf={leaf}: [{lo}, {hi}) after {covered}"
                            );
                            covered = hi;
                        }
                        let Some(next) = s.dag.consumer_group[at]
                            .and_then(|group| s.dag.produced_by[group as usize].first())
                        else {
                            break;
                        };
                        at = *next as usize;
                    }
                    assert_eq!(
                        covered, FADE_ONE,
                        "dist={dist} tau={tau} inst={inst} leaf={leaf}"
                    );
                }
            }
        }
    }
    assert!(faded > 0, "no distance put a level change inside its fade");
}
