//! Headless GPU tests of the alpha-masked raster tiers: a quad with a
//! checkerboard alpha texture. Discarded pixels must show the background
//! (the cleared depth / no SW key), kept pixels the cluster, for the hardware masked
//! pipeline and the 64-bit atomic software masked kernel, for two-sided and
//! single-sided materials. Skips (passes) when no adapter can be created.

use glam::{Mat4, Vec3};
use helio_core::GpuCameraUniforms;
use helio_mats::{MaterialBindingConfig, MaterialTextureBindings, BINDLESS_MATERIAL_FEATURES};
use helio_pass_vg_raster::abi::*;
use helio_pass_vg_raster::stream::PagePool;
use helio_pass_vg_raster::*;
use helio_vg_format::{GpuVgInstance, INST_ENABLED};
use wgpu::util::DeviceExt;

mod common;

const W: u32 = 2560;
const H: u32 = 1440;
const CHECKS: u32 = 8;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    int64: bool,
    info: wgpu::AdapterInfo,
}

fn gpu() -> Option<Gpu> {
    gpu_with(wgpu::Features::empty())
}

/// A device that has `more`, where the adapter does.
fn gpu_with(more: wgpu::Features) -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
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
    let mut features = want
        | (more & adapter.features())
        | if supports_int64_atomics(opt) {
            opt
        } else {
            wgpu::Features::empty()
        };
    if adapter.features().contains(BINDLESS_MATERIAL_FEATURES) {
        features |= BINDLESS_MATERIAL_FEATURES;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vg-raster masked test"),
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
        info: adapter.get_info(),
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

/// A flat n x n grid of triangles on plane z, spanning [x0, x0+size] x [y0, y0+size].
/// Counter-clockwise as seen from +Z unless `flip`. uv = (x - x0, y - y0) / size.
fn grid(
    x0: f32,
    y0: f32,
    size: f32,
    z: f32,
    n: usize,
    flip: bool,
) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<[u8; 3]>) {
    let mut pos = Vec::new();
    let mut uv = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (fx, fy) = (i as f32 / n as f32, j as f32 / n as f32);
            pos.push([x0 + size * fx, y0 + size * fy, z]);
            uv.push([fx, fy]);
        }
    }
    let at = |i: usize, j: usize| (j * (n + 1) + i) as u8;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            for t in [
                [at(i, j), at(i + 1, j), at(i, j + 1)],
                [at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)],
            ] {
                tris.push(if flip { [t[0], t[2], t[1]] } else { t });
            }
        }
    }
    (pos, uv, tris)
}

/// Material table with one alpha-tested material (row 0) whose base-color
/// texture is a checkerboard (opaque on even checks), plus the texture table.
struct Alpha {
    materials: wgpu::Buffer,
    material_textures: wgpu::Buffer,
    views: Vec<wgpu::TextureView>,
    sampler: wgpu::Sampler,
    entries: wgpu::Buffer,
    graph_textures: wgpu::Buffer,
    demand: wgpu::Buffer,
    feedback: wgpu::Buffer,
}

fn alpha_resources(g: &Gpu, double_sided: bool) -> Alpha {
    material_resources(g, true, double_sided)
}

fn material_resources(g: &Gpu, cut_out: bool, double_sided: bool) -> Alpha {
    let binding = MaterialBindingConfig::for_device(&g.device);
    let make_texture = |w: u32, h: u32, texels: &[u8]| {
        let t = g.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("alpha texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        g.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &t,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            texels,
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
        t
    };
    let mut checker = Vec::new();
    for y in 0..CHECKS {
        for x in 0..CHECKS {
            let a = if (x + y) % 2 == 0 { 255 } else { 0 };
            checker.extend_from_slice(&[200, 200, 200, a]);
        }
    }
    let checker_tex = make_texture(CHECKS, CHECKS, &checker);
    let white_tex = make_texture(1, 1, &[255, 255, 255, 255]);
    let views: Vec<wgpu::TextureView> = (0..binding.max_textures)
        .map(|i| {
            if i == 0 {
                checker_tex.create_view(&Default::default())
            } else {
                white_tex.create_view(&Default::default())
            }
        })
        .collect();
    let nearest = g.device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });

    // GpuMaterial row (24 words): base color white, tex_base_color = 0, flags.
    let mut material = [0u32; 24];
    for i in 0..4 {
        material[i] = 1.0f32.to_bits();
    }
    material[12] = 0;
    material[16] = u32::MAX;
    material[13] = u32::MAX;
    material[14] = u32::MAX;
    material[15] = u32::MAX;
    let flag = |on: bool, flag: u32| if on { flag } else { 0 };
    material[18] = flag(cut_out, helio_mats::FLAG_ALPHA_TEST)
        | flag(double_sided, helio_mats::FLAG_DOUBLE_SIDED);
    // MaterialTextureData single row with params.w = -1: texture ids come
    // straight from the GpuMaterial, cutoff 0.5.
    let mut tex_data = [0u32; 88];
    tex_data[87] = (-1.0f32).to_bits();
    let st = wgpu::BufferUsages::STORAGE;
    Alpha {
        materials: buffer_init(g, "materials", &material, st),
        material_textures: buffer_init(g, "material textures", &tex_data, st),
        views,
        sampler: nearest,
        entries: helio_mats::create_identity_entries(&g.device, 4),
        graph_textures: helio_mats::create_empty_graph_textures(&g.device),
        demand: helio_mats::create_demand_buffer(&g.device, 4),
        feedback: helio_mats::create_feedback_buffer(&g.device),
    }
}

fn camera_of(fov: f32) -> GpuCameraUniforms {
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(fov, W as f32 / H as f32, 0.1);
    GpuCameraUniforms::new(
        view,
        proj,
        Vec3::ZERO,
        0.1,
        1000.0,
        0,
        [0.0, 0.0],
        proj * view,
    )
}


// Scratch: GPU time of the masked software kernel, for kernels given as whole WGSL files.
// VG_BENCH = "name=file,name=file"; VG_BENCH_CLUSTERS, VG_BENCH_ROUNDS.
fn rnd(s: &mut u32) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    (*s >> 8) as f32 / (1u32 << 24) as f32
}

fn unit(s: &mut u32) -> Vec3 {
    loop {
        let v = Vec3::new(rnd(s), rnd(s), rnd(s)) * 2.0 - 1.0;
        if v.length_squared() > 0.01 && v.length_squared() < 1.0 {
            return v.normalize();
        }
    }
}

/// `what`: 0 shaped cells, 1 square cells, 2 triangles. `px` is a cell's or a triangle's size.
fn pool(what: u32, px: f32) -> PagePool {
    let mut s = 12345u32;
    let mut pool = PagePool::default();
    let edge = px / (H as f32 / 4.0);
    let radius = edge * 5.0;
    for _ in 0..16 {
        if what == 2 {
            let (mut p, mut uv, mut t) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..42u8 {
                let c = unit(&mut s) * radius * rnd(&mut s).cbrt();
                let (a, b) = (unit(&mut s) * edge, unit(&mut s) * edge);
                for q in [c, c + a * 1.4, c + b * 1.4] {
                    p.push(q.to_array());
                    uv.push([rnd(&mut s), rnd(&mut s)]);
                }
                t.push([i * 3, i * 3 + 1, i * 3 + 2]);
            }
            pool.push_with_uvs(&p, &t, 0, 0, &uv);
            continue;
        }
        let cells: Vec<_> = (0..128)
            .map(|_| {
                let axis = unit(&mut s);
                let look = helio_vg_format::VertexAttr {
                    normal: axis.any_orthonormal_vector().to_array(),
                    tangent: axis.to_array(),
                    bitangent_sign: 1.0,
                    uv0: [rnd(&mut s), rnd(&mut s)],
                    uv1: [0.0; 2],
                };
                let shape = if what != 1 {
                    helio_vg_format::CellShape { long: 0.6 + 0.8 * rnd(&mut s), wide: 0.15 + 0.5 * rnd(&mut s) }
                } else {
                    helio_vg_format::CellShape::FULL
                };
                let at = unit(&mut s) * radius * rnd(&mut s).cbrt();
                (at.to_array(), helio_vg_format::cell_record(&look, 0.05 + 0.5 * rnd(&mut s), shape))
            })
            .collect();
        pool.push_cells(&cells, edge, 0, 0);
    }
    pool
}

#[test]
fn bench() {
    let list = std::env::var("VG_BENCH").unwrap();
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (clusters, rounds) = (env("VG_BENCH_CLUSTERS", 12000), env("VG_BENCH_ROUNDS", 40));
    let g = gpu_with(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS).unwrap();
    assert!(g.int64);
    let info = &g.info;
    println!("{} {:?} {}", info.name, info.backend, info.driver_info);
    let rasters: Vec<(String, VgRaster)> = list
        .split(',')
        .map(|kv| {
            let (n, f) = kv.split_once('=').unwrap();
            unsafe { std::env::set_var("VG_SW_SOURCE", f) };
            let r = VgRaster::new(&g.device, VgRasterConfig::default());
            // The worker reads the source: wait for it before the next one is named.
            r.wait_for_pipelines();
            (n.to_string(), r)
        })
        .collect();
    let st = wgpu::BufferUsages::STORAGE;
    let camera = buffer_init(&g, "camera", &[camera_of(std::f32::consts::FRAC_PI_2)], st);
    println!("ms, median (least); {clusters} clusters");
    for (label, what, px) in [
        ("shaped cells 1.5px", 0, 1.5),
        ("shaped cells 3px", 0, 3.0),
        ("shaped cells 6px", 0, 6.0),
        ("cut-out cells 1.5px", 3, 1.5),
        ("cut-out cells 3px", 3, 3.0),
        ("square cells 1.5px", 1, 1.5),
        ("square cells 3px", 1, 3.0),
        ("cut-out triangles 3px", 2, 3.0),
        ("cut-out triangles 1.5px", 2, 1.5),
    ] {
        let built = pool(what, px).build();
        let mut pages = built.bytes.clone();
        pages.resize(pages.len().next_multiple_of(16) + 16, 0);
        let mut s = 777u32;
        let (mut inst, mut objects, mut visible) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..clusters as u32 {
            inst.push(GpuVgInstance { asset_slot: 0, flags: INST_ENABLED, lod_error_scale: 1.0, object_row: i });
            let mut o = [0f32; 60];
            // Crowns: 40 places, a few hundred pixels wide.
            let crown = i % 40;
            let c = Vec3::new((crown % 8) as f32 * 0.85 - 3.0, (crown / 8) as f32 * 0.7 - 1.4, -2.0);
            let at = c + unit(&mut s) * 0.3 * rnd(&mut s).cbrt();
            let m = Mat4::from_translation(at) * Mat4::from_quat(glam::Quat::from_axis_angle(unit(&mut s), 6.28 * rnd(&mut s)));
            o[4..20].copy_from_slice(&m.to_cols_array());
            objects.extend_from_slice(&o);
            let mut v = built.visible[i as usize % built.visible.len()];
            v.instance = i;
            visible.push(v);
        }
        let mut stats: Vec<Vec<f64>> = vec![Vec::new(); rasters.len()];
        let mut lit = vec![0usize; rasters.len()];
        let bufs = Bufs {
            camera: &camera,
            pages: buffer_init(&g, "pages", &pages, st),
            quant: buffer_init(&g, "quant", &[built.quant], st),
            visible: buffer_init(&g, "visible", &visible, st),
            instances: buffer_init(&g, "instances", &inst, st),
            objects: buffer_init(&g, "objects", &objects, st),
        };
        let alpha = material_resources(&g, what >= 2, true);
        let mut targets: Vec<VgTargets> = rasters.iter().map(|(_, r)| VgTargets::new(&g.device, W, H, r)).collect();
        for round in 0..rounds + 2 {
            let n = rasters.len();
            for k in 0..n {
                let k = if round % 2 == 0 { k } else { n - 1 - k };
                let ms = time(&g, &rasters[k].1, &mut targets[k], &bufs, &alpha, clusters as u32);
                if round >= 2 { stats[k].push(ms); }
                if round == 0 {
                    let keys = read_buffer(&g, &targets[k].sw_keys, (W * H * 8) as u64);
                    lit[k] = keys.chunks(8).filter(|c| c[4..].iter().any(|b| *b != 0)).count();
                }
            }
        }
        print!("{label:24}");
        for (k, (n, _)) in rasters.iter().enumerate() {
            stats[k].sort_by(f64::total_cmp);
            print!(" | {n} {:.3} ({:.3}) {}px", stats[k][stats[k].len() / 2], stats[k][0], lit[k]);
        }
        println!();
    }
}

struct Bufs<'a> {
    camera: &'a wgpu::Buffer,
    pages: wgpu::Buffer,
    quant: wgpu::Buffer,
    visible: wgpu::Buffer,
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
}

fn time(g: &Gpu, raster: &VgRaster, targets: &mut VgTargets, b: &Bufs, alpha: &Alpha, sw_count: u32) -> f64 {
    let st = wgpu::BufferUsages::STORAGE;
    let hw = [DrawIndirectArgs::default(); HW_DRAWS];
    let sw_meta = [0u32, 0, 0, sw_count];
    let mut sw_dispatch = [0u32; 8];
    sw_dispatch[0..3].copy_from_slice(&[0, 1, 1]);
    sw_dispatch[4..7].copy_from_slice(&sw_dispatch_args(sw_count));
    let hw_indirect = buffer_init(g, "hw indirect", &hw, wgpu::BufferUsages::INDIRECT);
    // Every hardware bin's base is row 0.
    let hw_ranges = buffer_init(
        g,
        "hw ranges",
        &[0u32; 2 * HW_DRAWS],
        wgpu::BufferUsages::VERTEX,
    );
    let sw_meta_buf = buffer_init(g, "sw meta", &sw_meta, st);
    let sw_dispatch_buf = buffer_init(g, "sw dispatch", &sw_dispatch, wgpu::BufferUsages::INDIRECT);
    let view_refs: Vec<&wgpu::TextureView> = alpha.views.iter().collect();

    let inputs = VgRasterInputs {
        fade_base: 0,
        frame: 0,
        render_scale: 1.0,
        camera: b.camera,
        view_index: 0,
        pages: &b.pages,
        asset_quant: &b.quant,
        visible: &b.visible,
        vg_instances: &b.instances,
        objects: &b.objects,
        published: None,
        contexts: None,
        poses: None,
        spaces: None,
        hw_indirect: &hw_indirect,
        hw_indirect_offset: 0,
        hw_ranges: &hw_ranges,
        hw_ranges_offset: 0,
        sw_meta: &sw_meta_buf,
        sw_meta_offset_words: 0,
        sw_dispatch: &sw_dispatch_buf,
        sw_dispatch_offset: 0,
        masked: Some(VgMaskedInputs {
            materials: &alpha.materials,
            material_textures: MaterialTextureBindings {
                material_textures: &alpha.material_textures,
                texture_views: &view_refs,
                sampler: &alpha.sampler,
                entries: &alpha.entries,
                graph_textures: &alpha.graph_textures,
                demand: &alpha.demand,
                feedback: &alpha.feedback,
                feedback_origin: [0, 0],
                version: 0,
            },
            sw_meta_offset_words: 2,
            sw_dispatch_offset: 16,
        }),
        clip: None,
    };

    let set = g.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 });
    let out = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 256, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut rec = helio_core::CommandRecorder::from_encoder(&mut enc);
        let mut timer = |rec: &mut helio_core::CommandRecorder<'_>, stage: VgRasterStage, begin: bool| {
            if stage == VgRasterStage::ComputeCutOut {
                rec.write_timestamp(&set, u32::from(!begin));
            }
        };
        raster.encode_phase(&g.device, &g.queue, &mut rec, targets, &inputs, 0, Some(&mut timer));
    }
    enc.resolve_query_set(&set, 0..2, &out, 0);
    g.queue.submit([enc.finish()]);
    let t: Vec<u64> = bytemuck::cast_slice(&read_buffer(g, &out, 16)).to_vec();
    (t[1] - t[0]) as f64 * g.queue.get_timestamp_period() as f64 / 1e6
}
