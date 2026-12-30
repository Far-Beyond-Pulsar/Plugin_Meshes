//! Headless GPU test of the software raster's work bound: a thread walks one triangle's pixel box,
//! capped at `abi::SW_MAX_EXTENT_PX` a side. A triangle over the cap is counted and not drawn, in
//! both software kernels, and every other triangle of the same cluster draws what the CPU
//! reference draws. Skips (passes) when no adapter/device can be created.

use glam::{Mat4, Vec3};
use helio_core::GpuCameraUniforms;
use helio_pass_vg_raster::abi::*;
use helio_pass_vg_raster::reference::{self, RefTri};
use helio_pass_vg_raster::stream::PagePool;
use helio_pass_vg_raster::*;
use helio_vg_format::{GpuVgInstance, INST_ENABLED};
use wgpu::util::DeviceExt;

/// A screen wider and taller than the cap, so a triangle can be over it on screen.
const W: u32 = 352;
const H: u32 = 352;
const _: () = assert!(W > SW_MAX_EXTENT_PX && H > SW_MAX_EXTENT_PX);

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    int64: bool,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor {
            flags: wgpu::InstanceFlags::empty(),
            ..helio_core::wgpu_instance_descriptor()
        }
        .with_env(),
    );
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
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
        label: Some("vg-raster bounds test"),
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
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let v = rb.slice(..).get_mapped_range().unwrap().to_vec();
    rb.unmap();
    v
}

/// One software cluster on plane z = -1 (90 degree view: x and y in -1..1 fill the screen), three
/// triangles wound counter-clockwise as the camera sees them:
/// 0: across the whole screen (its box is the screen: over the cap);
/// 1: about 120 px a side, in the upper left (the float path, under the cap);
/// 2: about 20 px a side, in the lower right (the integer path).
/// The big one is farthest, so it would lose nowhere the others draw; where they do not, it would
/// show if it were drawn.
fn cluster() -> (Vec<[f32; 3]>, Vec<[u8; 3]>) {
    let positions = vec![
        // 0: a little behind the others (z = -1.02).
        [-0.97, -0.97, -1.02],
        [0.97, -0.97, -1.02],
        [-0.97, 0.97, -1.02],
        // 1
        [-0.9, 0.2, -1.0],
        [-0.22, 0.2, -1.0],
        [-0.9, 0.88, -1.0],
        // 2
        [0.6, -0.7, -1.0],
        [0.713, -0.7, -1.0],
        [0.6, -0.587, -1.0],
    ];
    (positions, vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]])
}

struct Output {
    keys: Vec<u64>,
    stats: Vec<u32>,
    reference: reference::RefRaster,
}

fn run(g: &Gpu, force_fallback: bool) -> Output {
    let mut pool = PagePool::default();
    let (positions, tris) = cluster();
    pool.push(&positions, &tris, 0, 0);
    let built = pool.build();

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
    let st = wgpu::BufferUsages::STORAGE;
    let mut pages = built.bytes.clone();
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
    // No hardware cluster: every bin draws nothing.
    let hw = [DrawIndirectArgs::default(); HW_DRAWS];
    let buffers = (
        buffer_init(g, "camera", &[camera], st),
        buffer_init(g, "pages", &pages, st),
        buffer_init(g, "quant", &[built.quant], st),
        buffer_init(g, "visible", &built.visible, st),
        buffer_init(g, "instances", &[inst], st),
        buffer_init(g, "objects", &object, st),
        buffer_init(g, "hw indirect", &hw, wgpu::BufferUsages::INDIRECT),
        buffer_init(
            g,
            "sw meta",
            &[SwMeta {
                first: 0,
                count: 1,
                _pad: [0; 2],
            }],
            st,
        ),
        buffer_init(
            g,
            "sw dispatch",
            &sw_dispatch_args(1),
            wgpu::BufferUsages::INDIRECT,
        ),
    );
    let hw_ranges = buffer_init(
        g,
        "hw ranges",
        &[0u32; 2 * HW_DRAWS],
        wgpu::BufferUsages::VERTEX,
    );
    let raster = VgRaster::new(
        &g.device,
        VgRasterConfig {
            force_tile_fallback: force_fallback,
            ..Default::default()
        },
    );
    assert_eq!(raster.uses_tile_fallback(), force_fallback || !g.int64);
    let mut targets = VgTargets::new(&g.device, W, H, &raster);
    let inputs = VgRasterInputs {
        fade_base: 0,
        frame: 0,
        render_scale: 1.0,
        camera: &buffers.0,
        view_index: 0,
        pages: &buffers.1,
        asset_quant: &buffers.2,
        visible: &buffers.3,
        vg_instances: &buffers.4,
        objects: &buffers.5,
        published: None,
        contexts: None,
        poses: None,
        spaces: None,
        hw_indirect: &buffers.6,
        hw_indirect_offset: 0,
        hw_ranges: &hw_ranges,
        hw_ranges_offset: 0,
        sw_meta: &buffers.7,
        sw_meta_offset_words: 0,
        sw_dispatch: &buffers.8,
        sw_dispatch_offset: 0,
        masked: None,
        clip: None,
    };
    let mut enc = g.device.create_command_encoder(&Default::default());
    raster.encode(&g.device, &g.queue, &mut enc, &mut targets, &inputs);
    g.queue.submit([enc.finish()]);

    // The reference, from the decoded (quantised) positions the kernels see.
    let size = [W as f32, H as f32];
    let vp = Mat4::from_cols_array(&camera.view_proj);
    let screen: Vec<_> = built.page.decoded[0]
        .iter()
        .map(|p| {
            let c = vp * glam::Vec4::new(p[0], p[1], p[2], 1.0);
            reference::to_screen([c.x, c.y, c.z, c.w], size)
        })
        .collect();
    let ref_tris: Vec<RefTri> = tris
        .iter()
        .enumerate()
        .map(|(t, tri)| RefTri {
            v: [
                screen[tri[0] as usize],
                screen[tri[1] as usize],
                screen[tri[2] as usize],
            ],
            id: helio_vg_format::vis_pack(0, t as u32),
            mirrored: false,
        })
        .collect();
    Output {
        keys: bytemuck::cast_slice(&read_buffer(g, &targets.sw_keys, u64::from(W * H * 8)))
            .to_vec(),
        stats: bytemuck::cast_slice(&read_buffer(g, &targets.stats, stat::COUNT as u64 * 4))
            .to_vec(),
        reference: reference::raster(&ref_tris, W, H, None, true),
    }
}

fn check(o: &Output, kernel: &str) {
    // The reference agrees on what is over the cap.
    assert_eq!(
        o.reference.oversize_tris, 1,
        "{kernel}: the reference counts the screen-wide triangle"
    );
    assert_eq!(
        o.reference.float_tris, 1,
        "{kernel}: the 120 px triangle takes the float path"
    );
    assert_eq!(
        o.stats[stat::OVERSIZE_TRIS],
        1,
        "{kernel}: the kernel counts it once"
    );
    assert_eq!(o.stats[stat::CLIPPED_TRIS], 0, "{kernel}");
    assert_eq!(o.stats[stat::BIN_OVERFLOW], 0, "{kernel}");
    let of = |tri: u32| {
        o.keys
            .iter()
            .filter(|&&k| k != 0 && helio_vg_format::vis_tri(k as u32) == tri)
            .count()
    };
    assert_eq!(
        of(0),
        0,
        "{kernel}: the triangle over the cap draws nothing"
    );
    assert!(
        of(1) > 5000,
        "{kernel}: the 120 px triangle draws ({} px)",
        of(1)
    );
    assert!(
        of(2) > 100,
        "{kernel}: the 20 px triangle draws ({} px)",
        of(2)
    );
    // Every drawn pixel is the reference's.
    let covered = o.reference.keys.iter().filter(|&&k| k != 0).count();
    let differ = o
        .reference
        .keys
        .iter()
        .zip(&o.keys)
        .filter(|(a, b)| (**a == 0) != (**b == 0) || (**a as u32) != (**b as u32))
        .count();
    assert!(
        differ * 100 <= covered,
        "{kernel}: {differ} of {covered} pixels differ from the reference"
    );
}

/// The cap on the pixel loop: both software kernels count the triangle over it and draw the rest
/// of its cluster as the reference does, and they agree with each other on every pixel (depth to
/// a few roundings).
#[test]
fn a_triangle_over_the_cap_is_counted_and_the_rest_of_its_cluster_draws() {
    let Some(g) = gpu() else {
        eprintln!("skipping: no GPU adapter");
        return;
    };
    let tiled = run(&g, true);
    check(&tiled, "tiled");
    if !g.int64 {
        eprintln!("64-bit atomics unavailable on this adapter: atomic kernel not exercised");
        return;
    }
    let atomic = run(&g, false);
    check(&atomic, "atomic");
    // The same triangle at every pixel. Its depth may round differently: the large triangle takes the float path,
    // and an adapter may fuse or reorder either kernel's sums.
    for (i, (&a, &t)) in atomic.keys.iter().zip(&tiled.keys).enumerate() {
        assert_eq!(
            a as u32, t as u32,
            "pixel {i}: the two kernels draw the same triangle"
        );
        assert!(
            (a >> 32).abs_diff(t >> 32) <= 4,
            "pixel {i}: depths {:x} and {:x}",
            a >> 32,
            t >> 32
        );
    }
}
