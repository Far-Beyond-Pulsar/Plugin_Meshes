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

const W: u32 = 64;
const H: u32 = 64;
const CHECKS: u32 = 8;
/// The texture the material names. Id 0 is the table's fallback, which nothing notes.
const LEAF: u32 = 1;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    int64: bool,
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
            if i == LEAF as usize {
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

    // GpuMaterial row (24 words): base color white, tex_base_color = LEAF, flags.
    let mut material = [0u32; 24];
    for i in 0..4 {
        material[i] = 1.0f32.to_bits();
    }
    material[12] = LEAF;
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

struct Scene {
    camera: GpuCameraUniforms,
    built: helio_pass_vg_raster::stream::BuiltPool,
}

fn scene(flip: bool) -> Scene {
    let mut pool = PagePool::default();
    let (p, uv, t) = grid(-1.013, -0.987, 2.0, -2.0, 4, flip);
    pool.push_with_uvs(&p, &t, 0, 0, &uv);
    scene_with(pool)
}

fn scene_with(pool: PagePool) -> Scene {
    Scene {
        camera: camera_of(std::f32::consts::FRAC_PI_2),
        built: pool.build(),
    }
}

fn camera_of(fov: f32) -> GpuCameraUniforms {
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(fov, 1.0, 0.1);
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

/// Expected alpha-kept mask per pixel (`Some`), or `None` for pixels too close
/// to a texel boundary (f16 uv rounding) or off the quad to judge.
fn expected(px: u32, py: u32) -> Option<bool> {
    let ndc_x = (px as f64 + 0.5) / (W as f64 / 2.0) - 1.0;
    let ndc_y = 1.0 - (py as f64 + 0.5) / (H as f64 / 2.0);
    // plane z = -2, fov 90: world = ndc * 2
    let (x, y) = (ndc_x * 2.0, ndc_y * 2.0);
    let (u, v) = ((x + 1.013) / 2.0, (y + 0.987) / 2.0);
    if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
        return None;
    }
    let (fu, fv) = (u * CHECKS as f64, v * CHECKS as f64);
    if (fu - fu.round()).abs() < 0.05 || (fv - fv.round()).abs() < 0.05 {
        return None;
    }
    Some((fu.floor() as u32 + fv.floor() as u32) % 2 == 0)
}

struct Run {
    vis: Vec<Option<u32>>,
    sw_keys: Vec<[u32; 2]>,
}

fn run(g: &Gpu, s: &Scene, alpha: &Alpha, software: bool) -> Run {
    let raster = VgRaster::new(&g.device, VgRasterConfig::default());
    let mut targets = VgTargets::new(&g.device, W, H, &raster);
    draw(g, &raster, &mut targets, s, alpha, software, 0, None);
    let keys: Vec<u32> =
        bytemuck::cast_slice(&read_buffer(g, &targets.sw_keys, (W * H * 8) as u64)).to_vec();
    Run {
        vis: common::tier1_ids(&g.device, &g.queue, &targets),
        sw_keys: keys.chunks(2).map(|c| [c[0], c[1]]).collect(),
    }
}

/// Draws every cluster of `s` as frame `frame` with one tier, between two times written to `times`.
#[allow(clippy::too_many_arguments, reason = "a test's one draw")]
fn draw(
    g: &Gpu,
    raster: &VgRaster,
    targets: &mut VgTargets,
    s: &Scene,
    alpha: &Alpha,
    software: bool,
    frame: u32,
    times: Option<&wgpu::QuerySet>,
) {
    let clusters = s.built.visible.len() as u32;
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
    // static_objects row 0: transform identity; word 2 = material slot 0.
    let mut object = [0f32; 60];
    object[4..20].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
    // Every hardware draw empty but the last class of the cut-outs.
    let mut hw = [DrawIndirectArgs::default(); HW_DRAWS];
    if !software {
        hw[HW_DRAWS - 1] = DrawIndirectArgs {
            vertex_count: 384,
            instance_count: clusters,
            first_vertex: 0,
            first_instance: 0,
        };
    }
    let sw_count = if software { clusters } else { 0 };
    // sw_meta words: [0,1] opaque software bin (empty), [2,3] masked.
    let sw_meta = [0u32, 0, 0, sw_count];
    let mut sw_dispatch = [0u32; 8];
    sw_dispatch[0..3].copy_from_slice(&[0, 1, 1]);
    sw_dispatch[4..7].copy_from_slice(&sw_dispatch_args(sw_count));

    let camera = buffer_init(g, "camera", &[s.camera], st);
    let pages = buffer_init(g, "pages", &pages, st);
    let quant = buffer_init(g, "quant", &[s.built.quant], st);
    let visible = buffer_init(g, "visible", &s.built.visible, st);
    let instances = buffer_init(g, "instances", &[inst], st);
    let objects = buffer_init(g, "objects", &object, st);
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
        frame,
        render_scale: 1.0,
        camera: &camera,
        view_index: 0,
        pages: &pages,
        asset_quant: &quant,
        visible: &visible,
        vg_instances: &instances,
        objects: &objects,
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
    let mut enc = g.device.create_command_encoder(&Default::default());
    if let Some(times) = times {
        enc.write_timestamp(times, 0);
    }
    raster.encode(&g.device, &g.queue, &mut enc, targets, &inputs);
    if let Some(times) = times {
        enc.write_timestamp(times, 1);
    }
    g.queue.submit([enc.finish()]);
}

fn check(label: &str, covered: impl Fn(u32, u32) -> bool, keep_all: bool, none_kept: bool) {
    let mut kept = 0;
    let mut dropped = 0;
    let mut judged = 0;
    for py in 0..H {
        for px in 0..W {
            let Some(want) = expected(px, py) else {
                continue;
            };
            judged += 1;
            let got = covered(px, py);
            let want = if none_kept {
                false
            } else if keep_all {
                true
            } else {
                want
            };
            assert_eq!(
                got,
                want,
                "{label}: pixel ({px},{py}) expected {}",
                if want { "kept" } else { "background" }
            );
            if got {
                kept += 1;
            } else {
                dropped += 1;
            }
        }
    }
    eprintln!("{label}: judged {judged}, kept {kept}, discarded {dropped}");
    if !none_kept && !keep_all {
        assert!(
            kept > 200 && dropped > 200,
            "{label}: the checkerboard must keep and discard many pixels"
        );
    }
}

/// Runs of one renderer build the cut-out pipelines once: a run whose own copy waits behind the
/// scene's material programs has its instances drawn the ordinary way for seconds.
#[test]
fn rasters_alike_share_the_masked_pipelines() {
    let Some(g) = gpu() else { return };
    let share = VgMaskedShare::default();
    let raster = |row_dissolve| {
        let mut raster = VgRaster::new(
            &g.device,
            VgRasterConfig {
                row_dissolve,
                ..Default::default()
            },
        );
        raster.share_masked(&share);
        raster
    };
    let (first, second, other) = (raster(false), raster(false), raster(true));
    first.start_masked_compile();
    let landed = first.masked_probe();
    while !landed() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(second.masked_probe()(), "the same pipelines");
    assert!(!other.masked_probe()(), "built with other constants");
}

#[test]
fn hardware_masked_discards_checker_holes() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    let s = scene(false);
    let alpha = alpha_resources(&g, true);
    let r = run(&g, &s, &alpha, false);
    check(
        "hw masked",
        |x, y| r.vis[(y * W + x) as usize].is_some(),
        false,
        false,
    );
    // The software output stays empty.
    assert!(r.sw_keys.iter().all(|k| k[1] == 0));
}

#[test]
fn hardware_masked_two_sided_keeps_back_faces_and_single_sided_drops_them() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    let back = scene(true);
    // Two-sided: the back face is shaded, with the same checker holes.
    let two = alpha_resources(&g, true);
    let r = run(&g, &back, &two, false);
    check(
        "hw masked back, two-sided",
        |x, y| r.vis[(y * W + x) as usize].is_some(),
        false,
        false,
    );
    // Single-sided: the back face of the same quad is discarded entirely.
    let one = alpha_resources(&g, false);
    let r = run(&g, &back, &one, false);
    check(
        "hw masked back, single-sided",
        |x, y| r.vis[(y * W + x) as usize].is_some(),
        false,
        true,
    );
    // Single-sided front face behaves like two-sided.
    let front = scene(false);
    let r = run(&g, &front, &one, false);
    check(
        "hw masked front, single-sided",
        |x, y| r.vis[(y * W + x) as usize].is_some(),
        false,
        false,
    );
}

/// What a depth map holds of `s`: 1 where nothing is. Where one draw serves several views, `s` is
/// seen by the second of them, whose tile is the whole map.
fn depth_map(
    g: &Gpu,
    raster: &helio_pass_vg_raster::depth::VgDepthRaster,
    s: &Scene,
    alpha: &Alpha,
) -> Vec<f32> {
    use helio_pass_vg_raster::depth::{
        VgDepthInputs, VgDepthTile, SHADOW_DEPTH_FORMAT, TILES_BYTES,
    };
    let depth = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth map"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = depth.create_view(&Default::default());
    let st = wgpu::BufferUsages::STORAGE;
    let mut pages = s.built.bytes.clone();
    pages.resize(pages.len().next_multiple_of(16) + 16, 0);
    let seen_by = usize::from(raster.views() > 1);
    let mut cameras = [camera_of(0.3), s.camera];
    cameras[seen_by] = s.camera;
    let mut tiles =
        [VgDepthTile::default(); TILES_BYTES as usize / std::mem::size_of::<VgDepthTile>()];
    tiles[seen_by] = VgDepthTile::new([0, 0, W], [W, H]);
    let inst = GpuVgInstance {
        asset_slot: 0,
        flags: INST_ENABLED | (seen_by as u32) << helio_vg_format::INST_VIEW_SHIFT,
        lod_error_scale: 1.0,
        object_row: 0,
    };
    let mut object = [0f32; 60];
    object[4..20].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
    // The cull's state with every hardware draw empty but the last class of the cut-outs.
    let bin = HW_DRAWS as u32 - 1;
    let at = helio_pass_vg_cull::hw_draw_args_offset(0, bin) as usize / 4;
    let mut state = vec![0u32; at + 4 + 64];
    state[at..at + 4].copy_from_slice(&[384, 1, 0, 0]);
    let camera = buffer_init(g, "camera", &cameras, st);
    let pages = buffer_init(g, "pages", &pages, st);
    let quant = buffer_init(g, "quant", &[s.built.quant], st);
    let visible = buffer_init(g, "visible", &s.built.visible, st);
    let instances = buffer_init(g, "instances", &[inst], st);
    let objects = buffer_init(g, "objects", &object, st);
    let contexts = buffer_init(
        g,
        "contexts",
        &helio_vg_format::instance_context_stand_in(),
        st,
    );
    let state = buffer_init(
        g,
        "state",
        &state,
        wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::VERTEX,
    );
    let tiles = buffer_init(g, "tiles", &tiles, wgpu::BufferUsages::UNIFORM);
    let spaces = buffer_init(
        g,
        "spaces",
        &helio_vg_format::COORDINATE_SPACES_STAND_IN,
        st,
    );
    let view_refs: Vec<&wgpu::TextureView> = alpha.views.iter().collect();
    let groups = raster.groups(
        &g.device,
        &VgDepthInputs {
            camera: &camera,
            tiles: &tiles,
            pages: &pages,
            asset_quant: &quant,
            visible: &visible,
            vg_instances: &instances,
            objects: &objects,
            contexts: &contexts,
            poses: None,
            spaces: &spaces,
            materials: &alpha.materials,
            textures: MaterialTextureBindings {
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
        },
    );
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut commands = helio_core::CommandRecorder::from_encoder(&mut enc);
        let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("depth map"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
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
        raster.draw(&mut pass, &groups, &state, 0);
    }
    g.queue.submit([enc.finish()]);
    common::texels(&g.device, &g.queue, &depth)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

/// A shadow face: the holes of a leaf let light through, and the leaf shades whichever side of it
/// the light is on, its material two-sided or not.
#[test]
fn a_depth_map_holds_the_cut_out_from_both_sides() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    for more in [wgpu::Features::empty(), wgpu::Features::CLIP_DISTANCES] {
        let Some(g) = gpu_with(more) else { return };
        let raster = helio_pass_vg_raster::depth::VgDepthRaster::new(&g.device);
        for (flip, double_sided) in [(false, true), (false, false), (true, true), (true, false)] {
            let depths = depth_map(
                &g,
                &raster,
                &scene(flip),
                &alpha_resources(&g, double_sided),
            );
            check(
                &format!("depth map, flipped {flip}, two-sided {double_sided}"),
                |x, y| depths[(y * W + x) as usize] != 1.0,
                false,
                false,
            );
        }
    }
}

/// A cell shades what it is drawn on in a still view, from behind too. No side of a cell runs
/// through the centres of pixels: which of those it holds is each raster's rounding.
#[test]
fn a_depth_map_holds_the_pixels_a_cell_keeps() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    for more in [wgpu::Features::empty(), wgpu::Features::CLIP_DISTANCES] {
        let Some(g) = gpu_with(more) else { return };
        let raster = helio_pass_vg_raster::depth::VgDepthRaster::new(&g.device);
        let cells = |normal_z| {
            [
                cell(12.4, 20.3, 0.6, normal_z, [0.0; 2]),
                cell(40.2, 22.7, 1.0, normal_z, [0.0; 2]),
            ]
        };
        let material = material_resources(&g, false, false);
        let drawn = cells_drawn(&g, &material, &cells(1.0), 7.0);
        for normal_z in [1.0, -1.0] {
            let mut pool = PagePool::default();
            pool.push_cells(&cells(normal_z), 7.0 / 16.0, 0, 0);
            let depths = depth_map(&g, &raster, &scene_with(pool), &material);
            for i in 0..depths.len() {
                assert_eq!(
                    depths[i] != 1.0,
                    drawn[i].is_some(),
                    "pixel ({}, {}), facing {normal_z}",
                    i as u32 % W,
                    i as u32 / W
                );
            }
        }
    }
}

#[test]
fn software_masked_discards_checker_holes() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    if !g.int64 {
        eprintln!(
            "skipping: no 64-bit atomics (the cull routes masked clusters to the hardware bin)"
        );
        return;
    }
    let alpha = alpha_resources(&g, true);
    let s = scene(false);
    let r = run(&g, &s, &alpha, true);
    check(
        "sw masked",
        |x, y| r.sw_keys[(y * W + x) as usize][1] != 0,
        false,
        false,
    );
    // Nothing from Tier 1.
    assert!(r.vis.iter().all(Option::is_none));
    // The surviving key carries the masked cluster's id (visible index 0).
    let some = r.sw_keys.iter().find(|k| k[1] != 0).unwrap();
    assert_eq!(some[0] >> 7, 0);

    // Back face: single-sided drops it, two-sided keeps it.
    let back = scene(true);
    let one = alpha_resources(&g, false);
    let r = run(&g, &back, &one, true);
    check(
        "sw masked back, single-sided",
        |x, y| r.sw_keys[(y * W + x) as usize][1] != 0,
        false,
        true,
    );
    let r = run(&g, &back, &alpha, true);
    check(
        "sw masked back, two-sided",
        |x, y| r.sw_keys[(y * W + x) as usize][1] != 0,
        false,
        false,
    );
}

/// A volume cell at pixel (x, y) from the picture's upper left corner, two units ahead, where a
/// unit is 16 pixels.
fn cell(x: f32, y: f32, cover: f32, normal_z: f32, uv: [f32; 2]) -> ([f32; 3], [u8; 16]) {
    (
        [(x - 32.0) / 16.0, (32.0 - y) / 16.0, -2.0],
        cell_look(Vec3::Z * normal_z, Vec3::X, cover, uv),
    )
}

/// A full cell whose sides are along `side`.
fn cell_look(normal: Vec3, side: Vec3, cover: f32, uv: [f32; 2]) -> [u8; 16] {
    let look = helio_vg_format::VertexAttr {
        normal: normal.to_array(),
        tangent: side.to_array(),
        bitangent_sign: 1.0,
        uv0: uv,
        uv1: [0.0; 2],
    };
    helio_vg_format::cell_record(&look, cover, helio_vg_format::CellShape::FULL)
}

/// What each pixel shows of cells `pixels` large in both rasters, which must agree: the cell of
/// the cluster, or nothing.
fn cells_drawn(
    g: &Gpu,
    material: &Alpha,
    cells: &[([f32; 3], [u8; 16])],
    pixels: f32,
) -> Vec<Option<u32>> {
    let mut pool = PagePool::default();
    pool.push_cells(cells, pixels / 16.0, 0, 0);
    let s = scene_with(pool);
    let hardware: Vec<Option<u32>> = run(g, &s, material, false)
        .vis
        .iter()
        .map(|v| v.map(|v| v & 127))
        .collect();
    if g.int64 {
        let software: Vec<Option<u32>> = run(g, &s, material, true)
            .sw_keys
            .iter()
            .map(|k| (k[1] != 0).then_some(k[0] & 127))
            .collect();
        let differ: Vec<usize> = (0..hardware.len())
            .filter(|&i| hardware[i] != software[i])
            .collect();
        assert!(
            differ.is_empty(),
            "{} pixels differ, the first {:?}",
            differ.len(),
            differ
                .first()
                .map(|&i| (i as u32 % W, i as u32 / W, hardware[i], software[i]))
        );
    }
    hardware
}

/// A cell that covers its square is the square, to the pixel, whatever its material is; squares
/// side by side share no pixel and leave none out.
#[test]
fn a_full_cell_is_the_square_around_it() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    // 5 x 4 cells of 4.5 pixels, off the grid of pixels, from (7.3, 9.1) on.
    let size = 4.5;
    let cells: Vec<_> = (0..20)
        .map(|i| {
            cell(
                7.3 + size * ((i % 5) as f32 + 0.5),
                9.1 + size * ((i / 5) as f32 + 0.5),
                1.0,
                1.0,
                [0.06; 2],
            )
        })
        .collect();
    for cut_out in [false, true] {
        let drawn = cells_drawn(&g, &material_resources(&g, cut_out, false), &cells, size);
        for y in 0..H {
            for x in 0..W {
                let at = [(x as f32 + 0.5 - 7.3) / size, (y as f32 + 0.5 - 9.1) / size];
                let inside = at[0] >= 0.0 && at[0] < 5.0 && at[1] >= 0.0 && at[1] < 4.0;
                let want = inside.then(|| at[1] as u32 * 5 + at[0] as u32);
                assert_eq!(
                    drawn[(y * W + x) as usize],
                    want,
                    "cut-out {cut_out}, pixel ({x}, {y})"
                );
            }
        }
    }
}

/// A cell keeps as many of its pixels as its cover says, and more or fewer as its leaf is turned:
/// a leaf at 60 degrees shows half of itself, as leaves do on average, so its cell shows its
/// cover. One facing the eye shows twice that, and one seen on edge nothing, as far as the square
/// has room for the first: what a cell more than half full cannot gain it does not lose either.
///
/// Of 16 by 16 pixels the dither has every one of its 256 steps once, so the count is the share of
/// them: one off at most by the cover, which is stored in 255 steps, and by the normal, in steps of
/// 1/127 each way, as much as that changes the cosine.
#[test]
fn a_cell_keeps_the_share_its_leaf_shows() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    let material = material_resources(&g, false, true);
    for cover in [0.02f32, 0.25, 0.5, 0.73, 0.98, 1.0] {
        let room = cover.min(1.0 - cover);
        for (cosine, want) in [(1.0f32, cover + room), (0.5, cover), (0.0, cover - room)] {
            for front in [1.0, -1.0] {
                let mut leaf = cell(24.0, 24.0, cover, 1.0, [0.0; 2]);
                let to_eye = -Vec3::from(leaf.0).normalize();
                let edge = to_eye.cross(Vec3::Y).normalize();
                let normal = front * (cosine * to_eye + (1.0 - cosine * cosine).sqrt() * edge);
                // Across the normal and the view, so the square stays on the grid of pixels.
                let up = edge.cross(to_eye);
                leaf.1 = cell_look(normal, up, cover, [0.0; 2]);
                let kept = cells_drawn(&g, &material, &[leaf], 16.0)
                    .iter()
                    .flatten()
                    .count();
                let off = 1.5 + 256.0 * room * 2.0 * 3.0f32.sqrt() / 127.0;
                assert!(
                    (kept as f32 - want * 256.0).abs() <= off,
                    "cover {cover}, cosine {cosine}, {front}: {kept} of 256, not {}",
                    want * 256.0
                );
            }
        }
    }
}

/// A leaf's hole is none of its cells': the material is asked where the cell's leaf was picked.
#[test]
fn a_cell_in_a_hole_of_its_leaf_is_not_drawn() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    let check = 1.0 / CHECKS as f32;
    let on = |x: u32, y: u32| [(x as f32 + 0.5) * check, (y as f32 + 0.5) * check];
    // Checks are opaque where x + y is even.
    let cells: Vec<_> = (0..6)
        .map(|i| cell(6.0 + 8.0 * i as f32, 20.0, 1.0, 1.0, on(i, 1)))
        .collect();
    let drawn = cells_drawn(&g, &alpha_resources(&g, true), &cells, 4.0);
    for i in 0..6 {
        assert_eq!(
            drawn.iter().filter(|d| **d == Some(i)).count(),
            if i % 2 == 1 { 16 } else { 0 },
            "cell {i}"
        );
    }
}

/// A cell is seen from all sides, whichever way its leaf faces and also of a one-sided surface: the
/// leaf was picked from all sides of what is in the cube, and one of them faces the view.
#[test]
fn a_cell_has_no_back() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    for double_sided in [false, true] {
        let cells = [
            cell(16.0, 16.0, 1.0, 1.0, [0.0; 2]),
            cell(40.0, 16.0, 1.0, -1.0, [0.0; 2]),
        ];
        let drawn = cells_drawn(
            &g,
            &material_resources(&g, false, double_sided),
            &cells,
            4.0,
        );
        let of = |i: u32| drawn.iter().filter(|d| **d == Some(i)).count();
        assert_eq!([of(0), of(1)], [16, 16], "two-sided {double_sided}");
    }
}

/// A cell is drawn in the shape of what is in it: a twig as a strip along itself, shorter as it
/// points at the eye, as wide as it is or as it takes to hide its cover. Both rasters draw the
/// rectangle the format says ([`helio_vg_format::cell_footprint`]), and as many of its pixels.
#[test]
fn a_cell_has_the_shape_of_what_is_in_it() {
    use helio_vg_format::{cell_cover, cell_footprint, cell_record, cell_shape, CellShape};
    const EDGE: f32 = 20.0;
    // The cell's pixel: no edge of a rectangle runs through a pixel's centre there. A graphics card
    // places corners on a grid of 1/256 pixel, so whose a centre nearer to an edge is, it decides.
    const AT: [f32; 2] = [37.0, 28.0];
    const CLEAR: f32 = 2.0 / 256.0;
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    let material = material_resources(&g, false, true);
    let twig = CellShape {
        long: 1.3,
        wide: 0.29,
    };
    for axis in [
        Vec3::X,
        Vec3::Y,
        Vec3::new(0.6, 0.7, 0.2),
        Vec3::new(-0.3, 0.5, 0.8),
        Vec3::new(0.1, 0.0, 1.0),
    ] {
        for cover in [0.1f32, 0.3, 0.8] {
            let (mut leaf, axis) = (cell(AT[0], AT[1], cover, 1.0, [0.0; 2]), axis.normalize());
            let look = helio_vg_format::VertexAttr {
                normal: axis.any_orthonormal_vector().to_array(),
                tangent: axis.to_array(),
                bitangent_sign: -1.0,
                uv0: [0.0; 2],
                uv1: [0.0; 2],
            };
            leaf.1 = cell_record(&look, cover, twig);

            let at = Vec3::from(leaf.0);
            let stored = helio_vg_format::VertexAttr::decode(&leaf.1).unwrap();
            let (axis, cover) = (Vec3::from(stored.tangent), cell_cover(&leaf.1));
            let turned = Vec3::from(stored.normal)
                .normalize()
                .dot(at.normalize())
                .abs();
            let seen = cover + cover.min(1.0 - cover) * (2.0 * turned - 1.0);
            // Something that goes away from the eye moves towards the picture's middle.
            let on = [
                axis.x + at.x * axis.z / -at.z,
                axis.y + at.y * axis.z / -at.z,
            ];
            let shown = cell_footprint(on, cell_shape(&leaf.1), seen);
            let half = shown.size.map(|s| 0.5 * EDGE * s);
            let beyond = |i: usize| {
                let (x, y) = ((i as u32 % W) as f32 + 0.5, (i as u32 / W) as f32 + 0.5);
                let (x, y, [c, s]) = (x - AT[0], AT[1] - y, shown.along);
                ((x * c + y * s).abs() - half[0]).max((y * c - x * s).abs() - half[1])
            };

            assert!(
                (0..(W * H) as usize).all(|i| beyond(i).abs() > CLEAR),
                "{axis}, {cover}: an edge runs through a pixel's centre"
            );

            let drawn = cells_drawn(&g, &material, &[leaf], EDGE);
            for i in (0..drawn.len()).filter(|&i| drawn[i].is_some()) {
                assert!(beyond(i) < 0.0, "{axis}, {cover}: {i} is out of {shown:?}");
            }
            let inside = (0..drawn.len()).filter(|&i| beyond(i) < 0.0).count() as f32;
            let count = drawn.iter().flatten().count() as f32;
            let area = 4.0 * half[0] * half[1];
            assert!((inside / area - 1.0).abs() < 0.15, "{inside} for {area}");
            let off = if shown.keep > 0.999 {
                1.0
            } else {
                2.0 + 0.12 * inside
            };
            assert!(
                (count - shown.keep * inside).abs() <= off,
                "{axis}, {cover}: {count} of {inside}, {shown:?}"
            );
        }
    }
}

/// The word of the demand buffer that says at which mip the leaf's texture was read.
fn noted(g: &Gpu, alpha: &Alpha) -> u32 {
    let words = read_buffer(g, &alpha.demand, u64::from(LEAF + 1) * 4);
    bytemuck::pod_read_unaligned(&words[LEAF as usize * 4..])
}

/// The hardware tier writes no memory: a fragment stage that does is run for hidden leaves too. The
/// compute tier has no early depth test to lose and notes what it reads, a pixel in its turn.
#[test]
fn only_the_compute_tier_notes_what_it_reads() {
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) = gpu() else { return };
    for (_, source) in shaders::all_sources()
        .iter()
        .filter(|(label, _)| label.contains("hw_raster_masked") || label.contains("depth_masked"))
    {
        assert!(!source.contains("read_write"), "a drawing pass writes");
    }
    let s = scene(false);
    let alpha = alpha_resources(&g, true);
    let raster = VgRaster::new(&g.device, VgRasterConfig::default());
    let mut targets = VgTargets::new(&g.device, W, H, &raster);
    draw(&g, &raster, &mut targets, &s, &alpha, false, 0, None);
    assert_eq!(noted(&g, &alpha), helio_mats::TEXTURE_DEMAND_UNSEEN);
    if g.int64 {
        draw(&g, &raster, &mut targets, &s, &alpha, true, 0, None);
        assert_ne!(noted(&g, &alpha), helio_mats::TEXTURE_DEMAND_UNSEEN);
    }
}

/// What a canopy costs each tier: three layers of leaves over the whole of a 1024 by 1024 picture,
/// the farthest first, and ten times over, so most of it is hidden. Printed as `LEAVES`; run it on one device with `WGPU_BACKEND` `vulkan` and
/// `dx12` to compare them.
#[test]
#[ignore = "a measurement"]
fn what_layers_of_leaves_cost() {
    const SIDE: u32 = 1024;
    const LAYERS: usize = 3;
    const ACROSS: usize = 4;
    const TIMES: usize = 10;
    const ROUNDS: usize = 60;
    let _lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(g) =
        gpu_with(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
    else {
        return;
    };
    let mut pool = PagePool::default();
    for layer in 0..LAYERS {
        let z = -3.0 + layer as f32 / LAYERS as f32;
        let size = -2.0 * z / ACROSS as f32;
        for i in 0..ACROSS * ACROSS {
            let at = |n: usize| z + size * n as f32;
            let (p, uv, t) = grid(at(i % ACROSS), at(i / ACROSS), size, z, 7, false);
            pool.push_with_uvs(&p, &t, 0, 0, &uv);
        }
    }
    let mut s = scene_with(pool);
    s.built.visible = s.built.visible.repeat(TIMES);
    let alpha = alpha_resources(&g, true);
    let raster = VgRaster::new(&g.device, VgRasterConfig::default());
    let mut targets = VgTargets::new(&g.device, SIDE, SIDE, &raster);
    let times = g.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("times"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolved = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("times"),
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let backend = g.device.adapter_info().backend;
    for (tier, software) in [("hardware", false), ("compute", true)] {
        if software && !g.int64 {
            continue;
        }
        let mut took: Vec<f64> = (0..ROUNDS as u32)
            .map(|frame| {
                draw(
                    &g,
                    &raster,
                    &mut targets,
                    &s,
                    &alpha,
                    software,
                    frame,
                    Some(&times),
                );
                let mut enc = g.device.create_command_encoder(&Default::default());
                enc.resolve_query_set(&times, 0..2, &resolved, 0);
                g.queue.submit([enc.finish()]);
                let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&read_buffer(&g, &resolved, 16));
                (ticks[1] - ticks[0]) as f64 * f64::from(g.queue.get_timestamp_period()) / 1.0e6
            })
            .collect();
        took.sort_by(f64::total_cmp);
        eprintln!(
            "LEAVES {backend:?} {tier}: {:.3} ms at the median, {:.3} at the least",
            took[ROUNDS / 2],
            took[0]
        );
    }
}
