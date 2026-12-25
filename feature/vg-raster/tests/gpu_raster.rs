//! Headless GPU test of the whole raster: Tier 1 vis buffer, Tier 2 (64-bit
//! atomic kernel when the device has it, and the tiled fallback), tile
//! counters, against the CPU reference. Skips (passes)
//! when no adapter/device can be created.

use glam::{Mat4, Vec3};
use helio_core::GpuCameraUniforms;
use helio_pass_vg_raster::abi::*;
use helio_pass_vg_raster::reference::{self, RefTri};
use helio_pass_vg_raster::stream::{BuiltPool, PagePool};
use helio_pass_vg_raster::*;
use helio_vg_format::{GpuVgInstance, INST_ENABLED};
use wgpu::util::DeviceExt;

const W: u32 = 64;
const H: u32 = 64;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    int64: bool,
}

/// GPU tests share one adapter; two devices live at once misbehaved on the
/// development machine (a stale, uncleared attachment), so they run serially.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Rows ahead of the scene's in `visible`: every cluster's visible index (its
/// draw's base and its vis id) is offset by this, as the cull's bins are.
const PAD: u32 = 3;

fn gpu() -> Option<Gpu> {
    // The hosts' release flags (no indirect-call validation): on DX12 that path
    // drops an indirect draw's `first_instance` from `instance_index`.
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor {
            flags: wgpu::InstanceFlags::empty(),
            ..helio_core::wgpu_instance_descriptor()
        }
        .with_env(),
    );
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        // `HELIO_TEST_FALLBACK_ADAPTER` set: the software adapter.
        force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
        ..Default::default()
    }))
    .ok()?;
    let want = wgpu::Features::INDIRECT_FIRST_INSTANCE;
    if !adapter.features().contains(want) {
        eprintln!("skipping: INDIRECT_FIRST_INSTANCE unavailable");
        return None;
    }
    let opt = optional_features() & adapter.features();
    let features = want
        | if supports_int64_atomics(opt) {
            opt
        } else {
            wgpu::Features::empty()
        };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vg-raster test"),
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu error: {e:?}")));
    Some(Gpu {
        int64: supports_int64_atomics(device.features()),
        device,
        queue,
    })
}

/// A flat n x n grid of CCW (as seen from +Z) triangles on plane z, spanning
/// [x0, x0+size] x [y0, y0+size], in asset space.
fn grid(x0: f32, y0: f32, size: f32, z: f32, n: usize) -> (Vec<[f32; 3]>, Vec<[u8; 3]>) {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([
                x0 + size * i as f32 / n as f32,
                y0 + size * j as f32 / n as f32,
                z,
            ]);
        }
    }
    let at = |i: usize, j: usize| (j * (n + 1) + i) as u8;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
            tris.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    (pos, tris)
}

/// The mesh with its quads apart, as loose leaves are, until a cluster can name no more vertices.
fn loose(pos: &[[f32; 3]], tris: &[[u8; 3]]) -> (Vec<[f32; 3]>, Vec<[u8; 3]>) {
    let (mut out, mut loose) = (Vec::new(), Vec::new());
    for quad in tris.chunks(2) {
        let corners: std::collections::BTreeSet<u8> = quad.iter().flatten().copied().collect();
        let apart = out.len() + corners.len() <= helio_vg_format::CLUSTER_MAX_VERTS as usize;
        let of: std::collections::BTreeMap<u8, u8> = corners
            .into_iter()
            .map(|v| {
                let p = pos[v as usize];
                let known = if apart {
                    None
                } else {
                    out.iter().position(|q| *q == p)
                };
                let at = known.unwrap_or_else(|| {
                    out.push(p);
                    out.len() - 1
                });
                (v, at as u8)
            })
            .collect();
        loose.extend(quad.iter().map(|t| t.map(|v| of[&v])));
    }
    (out, loose)
}

fn buffer_init<T: bytemuck::Pod>(
    g: &Gpu,
    label: &str,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    g.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage,
        })
}

fn read_buffer(g: &Gpu, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let rb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &rb, 0, size);
    g.queue.submit([enc.finish()]);
    map(g, &rb)
}

fn map(g: &Gpu, rb: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let v = rb.slice(..).get_mapped_range().unwrap().to_vec();
    rb.unmap();
    v
}

fn read_texture(g: &Gpu, tex: &wgpu::Texture, aspect: wgpu::TextureAspect) -> Vec<u32> {
    let bpr = W * 4; // 256: already aligned
    let rb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tex readback"),
        size: (bpr * H) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    g.queue.submit([enc.finish()]);
    bytemuck::cast_slice(&map(g, &rb)).to_vec()
}

struct Scene {
    pool: PagePool,
    built: BuiltPool,
    camera: GpuCameraUniforms,
    /// Cluster index ranges: [0] HW, [1..] SW.
    sw_first: u32,
    sw_count: u32,
    hw_tris: u32,
    /// The surface family (0 one-sided, 1 two-sided) cluster A is drawn in.
    hw_family: usize,
}

fn scene() -> Scene {
    scene_of(0, false)
}

/// Cluster A in surface family `hw_family`, seen from behind when `behind`.
fn scene_of(hw_family: usize, behind: bool) -> Scene {
    let mut pool = PagePool::default();
    // A: HW cluster, 4x4 grid (32 tris) at z = -2, nonzero offsets keep pixel
    // centers off triangle edges. At z=-2 with a 90 deg fov, ndc = x / 2.
    let (p, mut t) = grid(-1.013, -0.987, 2.0, -2.0, 4);
    if behind {
        t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    pool.push(&p, &t, 0, 0);
    // B: SW cluster, 8x8 grid (128 tris) of ~1.5 px triangles at z = -1.
    let (p, t) = grid(-0.4017, -0.3983, 0.8, -1.0, 8);
    pool.push(&p, &t, 0, 0);
    // C: SW cluster overlapping B, farther (z = -1.5): loses where B covers. Its
    // quads are apart: twice as many vertices as the kernels have threads.
    let (p, t) = grid(-0.3011, -0.2989, 1.0, -1.5, 8);
    let (p, t) = loose(&p, &t);
    assert!(p.len() > 250);
    pool.push(&p, &t, 0, 0);

    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1);
    let camera = GpuCameraUniforms::new(
        view,
        proj,
        Vec3::ZERO,
        0.1,
        1000.0,
        0,
        [0.0, 0.0],
        proj * view,
    );
    let built = pool.build();
    Scene {
        pool,
        built,
        camera,
        sw_first: PAD + 1,
        sw_count: 2,
        hw_tris: 32,
        hw_family,
    }
}

struct Resources {
    camera: wgpu::Buffer,
    pages: wgpu::Buffer,
    quant: wgpu::Buffer,
    visible: wgpu::Buffer,
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
    hw_indirect: wgpu::Buffer,
    hw_ranges: wgpu::Buffer,
    sw_meta: wgpu::Buffer,
    sw_dispatch: wgpu::Buffer,
}

fn resources(g: &Gpu, s: &Scene) -> Resources {
    let st = wgpu::BufferUsages::STORAGE;
    let mut pages = s.built.bytes.clone();
    while pages.len() % 16 != 0 {
        pages.push(0);
    }
    pages.extend_from_slice(&[0u8; 16]);
    let inst = GpuVgInstance {
        asset_slot: 0,
        flags: INST_ENABLED,
        lod_error_scale: 1.0,
        object_row: 0,
    };
    let mut object = [0f32; 60];
    object[4..20].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
    let mut hw = [DrawIndirectArgs::default(); HW_DRAWS];
    let draw = s.hw_family * HW_BIN_CAPS.len() + hw_bin_for_tris(s.hw_tris);
    hw[draw] = DrawIndirectArgs {
        vertex_count: 3 * HW_BIN_CAPS[hw_bin_for_tris(s.hw_tris)],
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    };
    // The HW bins' `{first, count}`: the HW cluster's row is at `PAD`.
    let mut ranges = [[0u32; 2]; HW_DRAWS];
    ranges[draw] = [PAD, 1];
    // Pad rows repeat cluster A: a draw that loses its base draws A under a pad's id.
    let mut visible = vec![s.built.visible[0]; PAD as usize];
    visible.extend_from_slice(&s.built.visible);
    Resources {
        camera: buffer_init(g, "camera", &[s.camera], st),
        pages: buffer_init(g, "pages", &pages, st),
        quant: buffer_init(g, "quant", &[s.built.quant], st),
        visible: buffer_init(g, "visible", &visible, st),
        instances: buffer_init(g, "instances", &[inst], st),
        objects: buffer_init(g, "objects", &object, st),
        hw_indirect: buffer_init(g, "hw indirect", &hw, wgpu::BufferUsages::INDIRECT),
        hw_ranges: buffer_init(g, "hw ranges", &ranges, wgpu::BufferUsages::VERTEX),
        sw_meta: buffer_init(
            g,
            "sw meta",
            &[SwMeta {
                first: s.sw_first,
                count: s.sw_count,
                _pad: [0; 2],
            }],
            st,
        ),
        sw_dispatch: buffer_init(
            g,
            "sw dispatch",
            &sw_dispatch_args(s.sw_count),
            wgpu::BufferUsages::INDIRECT,
        ),
    }
}

/// Reference triangles for every cluster of the scene, built from the
/// *decoded* (quantized) positions so the GPU and CPU see the same inputs.
fn reference_tris(s: &Scene, range: std::ops::Range<usize>) -> Vec<RefTri> {
    let size = [W as f32, H as f32];
    let vp = Mat4::from_cols_array(&s.camera.view_proj);
    let mut out = Vec::new();
    for vi in range {
        let entry = &s.pool.entries[vi];
        let pos = &s.built.page.decoded[vi];
        let scr: Vec<_> = pos
            .iter()
            .map(|p| {
                let c = vp * glam::Vec4::new(p[0], p[1], p[2], 1.0);
                reference::to_screen([c.x, c.y, c.z, c.w], size)
            })
            .collect();
        for (t, tri) in entry.tris.iter().enumerate() {
            let i = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            out.push(RefTri {
                v: [scr[i[0]], scr[i[1]], scr[i[2]]],
                id: vis_pack(PAD + vi as u32, t as u32),
                mirrored: false,
            });
        }
    }
    out
}

fn vis_pack(c: u32, t: u32) -> u32 {
    helio_vg_format::vis_pack(c, t)
}

struct Output {
    vis: Vec<u32>,
    depth: Vec<f32>,
    keys: Vec<u64>,
    tile_counters: Vec<u32>,
    stats: Vec<u32>,
    fallback: bool,
    /// The late cull's pyramid over [`FRAME_DEPTH`]: its base and its one-texel top.
    hiz: Vec<f32>,
    hiz_top: f32,
}

/// The depth the frame's other drawers left everywhere: behind the clusters.
const FRAME_DEPTH: f32 = 0.04;

fn run(g: &Gpu, s: &Scene, force_fallback: bool) -> Output {
    run_counting(g, s, force_fallback, true)
}

fn run_counting(g: &Gpu, s: &Scene, force_fallback: bool, count_tiles: bool) -> Output {
    let cfg = VgRasterConfig {
        force_tile_fallback: force_fallback,
        count_tiles,
        ..Default::default()
    };
    let raster = VgRaster::new(&g.device, cfg);
    let mut targets = VgTargets::new(&g.device, W, H, &raster);
    let r = resources(g, s);
    let inputs = VgRasterInputs {
        fade_base: 0,
        frame: 0,
        render_scale: 1.0,
        camera: &r.camera,
        view_index: 0,
        pages: &r.pages,
        asset_quant: &r.quant,
        visible: &r.visible,
        vg_instances: &r.instances,
        objects: &r.objects,
        published: None,
        contexts: None,
        poses: None,
        hw_indirect: &r.hw_indirect,
        hw_indirect_offset: 0,
        hw_ranges: &r.hw_ranges,
        hw_ranges_offset: 0,
        sw_meta: &r.sw_meta,
        sw_meta_offset_words: 0,
        sw_dispatch: &r.sw_dispatch,
        sw_dispatch_offset: 0,
        masked: None,
        clip: None,
    };
    let mut enc = g.device.create_command_encoder(&Default::default());
    raster.encode(&g.device, &g.queue, &mut enc, &mut targets, &inputs);

    let texture = |format, mips, usage| {
        g.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let frame_depth = texture(
        wgpu::TextureFormat::Depth32Float,
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let frame_depth = frame_depth.create_view(&Default::default());
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &frame_depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(FRAME_DEPTH),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    let hiz = texture(
        wgpu::TextureFormat::R32Float,
        W.ilog2() + 1,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    VgHizPass::late(&g.device, &helio_vg_format::VgRun::DIRECT).record(
        &g.device,
        &mut helio_core::CommandRecorder::from_encoder(&mut enc),
        &hiz,
        &frame_depth,
        Some((&targets.depth_view, &targets.sw_keys)),
        W,
        H,
    );
    let top = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            mip_level: W.ilog2(),
            ..hiz.as_image_copy()
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &top,
            layout: Default::default(),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    g.queue.submit([enc.finish()]);

    let tiles = (targets.tiles_x * targets.tiles_y) as u64;
    let u32s = |b: &wgpu::Buffer, n: u64| -> Vec<u32> {
        bytemuck::cast_slice(&read_buffer(g, b, n * 4)).to_vec()
    };
    Output {
        vis: read_texture(g, &targets.vis, wgpu::TextureAspect::All),
        depth: read_texture(g, &targets.depth, wgpu::TextureAspect::DepthOnly)
            .into_iter()
            .map(f32::from_bits)
            .collect(),
        keys: bytemuck::cast_slice(&read_buffer(g, &targets.sw_keys, (W * H * 8) as u64)).to_vec(),
        tile_counters: u32s(&targets.tile_counters, tiles * 2),
        stats: u32s(&targets.stats, stat::COUNT as u64),
        fallback: raster.uses_tile_fallback(),
        hiz: read_texture(g, &hiz, wgpu::TextureAspect::All)
            .into_iter()
            .map(f32::from_bits)
            .collect(),
        hiz_top: f32::from_bits(u32s(&top, 1)[0]),
    }
}

/// The late cull hides what is behind anything drawn so far: the frame's other drawers, the
/// hardware raster and the compute raster, whichever is nearest at a pixel.
fn check_hiz(o: &Output) {
    let mut nearest_is = [0u32; 3];
    for i in 0..(W * H) as usize {
        let sw = f32::from_bits((o.keys[i] >> 32) as u32);
        let from = [FRAME_DEPTH, o.depth[i], sw];
        let nearest = from.into_iter().fold(0.0, f32::max);
        assert_eq!(o.hiz[i], nearest, "pixel {i}: {from:?}");
        nearest_is[from.iter().position(|d| *d == nearest).unwrap()] += 1;
    }
    assert!(nearest_is.iter().all(|n| *n > 0), "{nearest_is:?}");
    let farthest = o.hiz.iter().copied().fold(f32::INFINITY, f32::min);
    assert_eq!(
        o.hiz_top, farthest,
        "a level holds the farthest of the texels under it"
    );
}

fn check_tier1(s: &Scene, o: &Output) {
    let hw_ref = reference::raster(&reference_tris(s, 0..1), W, H, None, true);
    let mut covered = 0;
    let mut mismatch = 0;
    for i in 0..(W * H) as usize {
        let expect = hw_ref.keys[i] != 0;
        let got = o.vis[i] != VIS_EMPTY;
        covered += expect as u32;
        if expect != got || (expect && o.vis[i] != hw_ref.keys[i] as u32) {
            mismatch += 1;
        }
        if got {
            assert_eq!(
                helio_vg_format::vis_cluster(o.vis[i]),
                PAD,
                "Tier 1 drew a non-HW cluster: pixel ({},{}) vis {:#x} fallback {}",
                i % W as usize,
                i / W as usize,
                o.vis[i],
                o.fallback
            );
            assert!(
                o.depth[i] > 0.0,
                "pixel {} ({},{}) vis {:#x} depth {} fallback {}",
                i,
                i % 64,
                i / 64,
                o.vis[i],
                o.depth[i],
                o.fallback
            );
        } else {
            assert_eq!(
                o.depth[i], 0.0,
                "depth must stay cleared where nothing was drawn"
            );
        }
    }
    assert!(covered > 600, "HW footprint unexpectedly small: {covered}");
    assert!(
        mismatch * 100 <= covered,
        "Tier 1 differs from the reference at {mismatch}/{covered} pixels"
    );
}

fn check_tier2(s: &Scene, o: &Output) {
    let r = reference::raster(&reference_tris(s, 1..3), W, H, Some(&o.depth), true);
    let covered = r.keys.iter().filter(|&&k| k != 0).count();
    assert!(covered > 300, "SW footprint unexpectedly small: {covered}");
    let mut mismatch = 0;
    for i in 0..(W * H) as usize {
        let (a, b) = (r.keys[i], o.keys[i]);
        if (a == 0) != (b == 0) || (a != 0 && (a as u32 != b as u32)) {
            mismatch += 1;
        } else if a != 0 {
            let (da, db) = (
                f32::from_bits((a >> 32) as u32),
                f32::from_bits((b >> 32) as u32),
            );
            assert!((da - db).abs() <= 1e-5 * da.max(1e-3), "depth {da} vs {db}");
        }
    }
    assert!(
        mismatch * 100 <= covered as u32 * 1,
        "Tier 2 differs from the reference at {mismatch}/{covered} pixels"
    );
    assert_eq!(o.stats[stat::BIN_OVERFLOW], 0);
    assert_eq!(o.stats[stat::CLIPPED_TRIS], 0);
    // Where B (nearer) and C overlap, B wins: B has ids with cluster 1.
    let b_wins = o
        .keys
        .iter()
        .filter(|&&k| k != 0 && helio_vg_format::vis_cluster(k as u32) == PAD + 1)
        .count();
    let c_wins = o
        .keys
        .iter()
        .filter(|&&k| k != 0 && helio_vg_format::vis_cluster(k as u32) == PAD + 2)
        .count();
    assert!(b_wins > 200 && c_wins > 20, "B {b_wins} C {c_wins}");
    // Tile triangle counters match the reference exactly (hit counts may differ at edges).
    for t in 0..(o.tile_counters.len() / 2) {
        assert_eq!(
            o.tile_counters[t * 2],
            r.tile_counters[t * 2],
            "tile {t} triangle count"
        );
    }
    let (gh, rh): (u32, u32) = (
        o.tile_counters.iter().skip(1).step_by(2).sum(),
        r.tile_counters.iter().skip(1).step_by(2).sum(),
    );
    assert!(gh.abs_diff(rh) * 50 <= rh.max(1), "hits {gh} vs {rh}");
}

/// The two-sided family draws a surface from behind exactly where the one-sided one draws it from
/// the front; the one-sided one draws nothing of it from behind.
#[test]
fn the_two_sided_family_keeps_back_faces() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else {
        eprintln!("skipping: no GPU adapter");
        return;
    };
    let front = run(&g, &scene(), true);
    let covered = |o: &Output| -> Vec<bool> { o.vis.iter().map(|&v| v != VIS_EMPTY).collect() };
    let want = covered(&front);
    assert!(want.iter().any(|&c| c));
    for behind in [false, true] {
        let two = run(&g, &scene_of(1, behind), true);
        assert!(covered(&two) == want, "two-sided, behind {behind}");
        assert_eq!(two.depth, front.depth, "two-sided, behind {behind}");
    }
    assert!(covered(&run(&g, &scene_of(0, true), true))
        .iter()
        .all(|c| !c));
}

#[test]
fn raster_matches_reference() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else {
        eprintln!("skipping: no GPU adapter");
        return;
    };
    let s = scene();

    let fallback = run(&g, &s, true);
    assert!(fallback.fallback);
    check_tier1(&s, &fallback);
    check_tier2(&s, &fallback);
    check_hiz(&fallback);

    if g.int64 {
        let atomic = run(&g, &s, false);
        assert!(!atomic.fallback);
        check_tier1(&s, &atomic);
        check_tier2(&s, &atomic);
        check_hiz(&atomic);
        // Both kernels draw the same triangle at every pixel, its depth to a few roundings (an adapter
        // may fuse or reorder either kernel's sums).
        let diff = atomic
            .keys
            .iter()
            .zip(&fallback.keys)
            .filter(|(a, b)| **a as u32 != **b as u32 || (**a >> 32).abs_diff(**b >> 32) > 4)
            .count();
        assert_eq!(
            diff, 0,
            "atomic and tiled kernels disagree at {diff} pixels"
        );
    } else {
        eprintln!("64-bit atomics unavailable on this adapter: atomic kernel not exercised");
    }
}

/// Triangles of every shape up to the box the integer walk takes, slivers and level edges among
/// them: the kernel that walks each row's span draws the pixels of the one that tests each pixel.
#[test]
fn walking_spans_draws_what_testing_every_pixel_draws() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else {
        eprintln!("skipping: no GPU adapter");
        return;
    };
    if !g.int64 {
        eprintln!("64-bit atomics unavailable on this adapter: atomic kernel not exercised");
        return;
    }
    let mut seed = 0x2545_f491u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut s = scene();
    let mut pool = PagePool::default();
    let (p, t) = grid(-1.013, -0.987, 2.0, -2.0, 4);
    pool.push(&p, &t, 0, 0);
    // Two clusters of 85 loose triangles, 1 to 60 pixels across (z = -1: ndc = x).
    for _ in 0..2 {
        let (mut p, mut t) = (Vec::new(), Vec::new());
        for k in 0..85u8 {
            let size = (1.0 + 59.0 * rnd() * rnd()) * 2.0 / W as f32;
            let o = [
                rnd() * 2.0 - 1.0 - 0.5 * size,
                rnd() * 2.0 - 1.0 - 0.5 * size,
            ];
            let mut v: [[f32; 3]; 3] = std::array::from_fn(|_| {
                [o[0] + rnd() * size, o[1] + rnd() * size, -1.0 - 0.5 * rnd()]
            });
            match k % 5 {
                0 => v[1][1] = v[0][1],
                1 => v[2][0] = v[0][0],
                2 => v[2] = [v[0][0] + 0.03 * size, v[0][1] + 0.01 * size, v[0][2]],
                _ => {}
            }
            p.extend(v);
            t.push([3 * k, 3 * k + 1, 3 * k + 2]);
        }
        pool.push(&p, &t, 0, 0);
    }
    s.built = pool.build();
    s.pool = pool;
    let (spans, every) = (run(&g, &s, false), run(&g, &s, true));
    assert!(!spans.fallback && every.fallback);
    assert!(spans.keys.iter().filter(|k| **k != 0).count() > 500);
    for (i, (a, b)) in spans.keys.iter().zip(&every.keys).enumerate() {
        assert!(
            *a as u32 == *b as u32 && (*a >> 32).abs_diff(*b >> 32) <= 4,
            "pixel {i}: {a:#x} and {b:#x}"
        );
    }
}

/// The tile counters feed only the debug views and tools: turning them off leaves
/// every pixel of the visibility target, the depth and the software keys as they
/// were, and the software kernel then writes no counter at all.
#[test]
fn skipping_the_tile_counters_leaves_the_pixels_unchanged() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else {
        eprintln!("skipping: no GPU adapter");
        return;
    };
    if !g.int64 {
        eprintln!("64-bit atomics unavailable on this adapter: atomic kernel not exercised");
        return;
    }
    let s = scene();
    let counted = run_counting(&g, &s, false, true);
    let skipped = run_counting(&g, &s, false, false);
    assert!(!skipped.fallback);
    assert!(
        counted.tile_counters.iter().any(|&c| c != 0),
        "the counted run must have counted something"
    );
    assert!(
        skipped.tile_counters.iter().all(|&c| c == 0),
        "the software kernel wrote a tile counter with counting off"
    );
    assert_eq!(counted.vis, skipped.vis, "visibility target differs");
    assert_eq!(counted.keys, skipped.keys, "software keys differ");
    let depth_bits = |o: &Output| o.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    assert_eq!(depth_bits(&counted), depth_bits(&skipped), "depth differs");
    assert_eq!(counted.stats, skipped.stats);
}
