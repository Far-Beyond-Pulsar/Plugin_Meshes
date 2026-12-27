//! Headless GPU test of the masked hardware raster on a composed instance (a plant's two-sided
//! leaves): the cull sends a two-sided material's clusters to the masked bin, and they must reach
//! the visibility target whether the instance is composed or not, with the row's textures read
//! through the material texture data or not. Sidedness is checked through every raster tier:
//! hardware, the 64-bit atomic software kernels and the tiled fallback.
//! Skips (passes) when no adapter can be created.

use glam::{Mat4, Vec3};
use helio_core::GpuCameraUniforms;
use helio_mats::{MaterialBindingConfig, MaterialTextureBindings, BINDLESS_MATERIAL_FEATURES};
use helio_pass_vg_raster::abi::*;
use helio_pass_vg_raster::depth::{VgDepthInputs, VgDepthRaster, SHADOW_DEPTH_FORMAT};
use helio_pass_vg_raster::stream::PagePool;
use helio_pass_vg_raster::*;
use helio_vg_format::composed::{ComposedHeader, ComposedPart, ROW_PARTS_WORD, ROW_RANK_WORD};
use helio_vg_format::{GpuVgInstance, INST_COMPOSED, INST_ENABLED, INST_PUBLISHED};
use wgpu::util::DeviceExt;

const W: u32 = 64;
const H: u32 = 64;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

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
        force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    eprintln!("adapter: {} through {:?}", info.name, info.backend);
    let want = wgpu::Features::INDIRECT_FIRST_INSTANCE;
    if !adapter.features().contains(want) {
        eprintln!("skipping: INDIRECT_FIRST_INSTANCE unavailable");
        return None;
    }
    let opt = optional_features() & adapter.features();
    let mut features = want
        | if supports_int64_atomics(opt) {
            opt
        } else {
            wgpu::Features::empty()
        };
    if adapter.features().contains(BINDLESS_MATERIAL_FEATURES) {
        features |= BINDLESS_MATERIAL_FEATURES;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vg-raster composed masked test"),
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu error: {e:?}")));
    Some(Gpu { device, queue })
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

fn read_vis(g: &Gpu, tex: &wgpu::Texture) -> Vec<u32> {
    let bpr = W * 4;
    let rb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vis readback"),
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
            aspect: wgpu::TextureAspect::All,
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
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let v = rb.slice(..).get_mapped_range().unwrap().to_vec();
    rb.unmap();
    bytemuck::cast_slice(&v).to_vec()
}

/// A 4 x 4 grid across the view on plane z = -2, counter-clockwise from the camera, with uv.
/// 128 triangles: a full cluster, of the last class (384 vertices).
fn quad() -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<[u8; 3]>) {
    let n = 8;
    let (mut pos, mut uv, mut tris) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..=n {
        for i in 0..=n {
            let (fx, fy) = (i as f32 / n as f32, j as f32 / n as f32);
            pos.push([-2.2 + 4.4 * fx, -2.2 + 4.4 * fy, -2.0]);
            uv.push([fx, fy]);
        }
    }
    let at = |i: usize, j: usize| (j * (n + 1) + i) as u8;
    for j in 0..n {
        for i in 0..n {
            tris.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
            tris.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    (pos, uv, tris)
}

/// How the quad's material and triangles face.
#[derive(Clone, Copy, Debug)]
struct Sides {
    two_sided: bool,
    /// The triangles wind clockwise from the camera: their back faces.
    back: bool,
    /// The object's transform mirrors x, so the raster turns the winding round again.
    mirrored: bool,
}

const TWO_SIDED: Sides = Sides {
    two_sided: true,
    back: false,
    mirrored: false,
};

/// The raster the quad's cluster is put in.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tier {
    Hardware,
    /// The 64-bit atomic software kernels.
    Atomic,
    /// The tiled software fallback (one-sided opaque surfaces only).
    Tiled,
    /// The depth-only hardware raster of a shadow face.
    Depth,
}

/// Covered pixels of the quad drawn through the hardware raster.
fn covered(
    g: &Gpu,
    composed: bool,
    texture_data: bool,
    masked: bool,
    first: u32,
    sides: Sides,
) -> usize {
    covered_by(
        g,
        Tier::Hardware,
        composed,
        texture_data,
        masked,
        first,
        sides,
    )
    .unwrap()
}

/// Covered pixels of the quad drawn through `tier`: a not alpha-tested material (a leaf), its
/// base colour an opaque white texture, read through the texture data (`texture_data`) or the
/// row's own slot. `masked` picks the bin of cut-out and two-sided surfaces. `None`: the tier
/// needs 64-bit atomics and the adapter has none.
fn covered_by(
    g: &Gpu,
    tier: Tier,
    composed: bool,
    texture_data: bool,
    masked: bool,
    first: u32,
    sides: Sides,
) -> Option<usize> {
    // Never row 0: DX12 clears the visibility target to 0 (the float clear cannot hold
    // `VIS_EMPTY`), which names row 0, so an untouched pixel would count as covered.
    let first = first.max(1);
    let binding = MaterialBindingConfig::for_device(&g.device);
    let white = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("white"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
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
            texture: &white,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[255, 255, 255, 255],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let views: Vec<wgpu::TextureView> = (0..binding.max_textures)
        .map(|_| white.create_view(&Default::default()))
        .collect();
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    let sampler = g.device.create_sampler(&Default::default());

    // The material row (24 words): white, two-sided, base colour texture 0.
    let mut material = [0u32; 24];
    for w in material.iter_mut().take(4) {
        *w = 1.0f32.to_bits();
    }
    material[12] = 0;
    material[13..17].copy_from_slice(&[u32::MAX; 4]);
    material[18] = if sides.two_sided {
        helio_mats::FLAG_DOUBLE_SIDED
    } else {
        0
    } | if texture_data {
        helio_mats::FLAG_TEXTURE_DATA
    } else {
        0
    };
    // The texture data row: base colour slot 0, identity transform, the derived cutoff.
    let mut tex_data = [0u32; 88];
    tex_data[4..8].copy_from_slice(&[
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ]);
    tex_data[8..10].copy_from_slice(&[0.0f32.to_bits(), 1.0f32.to_bits()]);
    tex_data[86] = 0.5f32.to_bits();
    if !texture_data {
        tex_data[87] = (-1.0f32).to_bits();
    }

    let mut pool = PagePool::default();
    let (p, uv, mut t) = quad();
    if sides.back {
        for tri in &mut t {
            tri.swap(1, 2);
        }
    }
    let index = if composed {
        pool.push_with_parts(&p, &t, 0, 0, 0, &vec![0u8; p.len()])
    } else {
        pool.push(&p, &t, 0, 0)
    };
    pool.set_uvs(index, &uv);
    let built = pool.build();
    let mut pages = built.bytes.clone();
    while pages.len() % 16 != 0 {
        pages.push(0);
    }
    pages.extend_from_slice(&[0u8; 16]);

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
    let flags = if composed {
        INST_ENABLED | INST_COMPOSED | INST_PUBLISHED
    } else {
        INST_ENABLED
    };
    let inst = GpuVgInstance {
        asset_slot: 0,
        flags,
        lod_error_scale: 1.0,
        object_row: 0,
    };
    // The object row: identity transform, material slot 0 (word 2); a composed one also names its
    // part rows and ranks.
    let mut row = [0u32; 60];
    let mirror = glam::Vec3::new(if sides.mirrored { -1.0 } else { 1.0 }, 1.0, 1.0);
    for (k, v) in Mat4::from_scale(mirror).to_cols_array().iter().enumerate() {
        row[4 + k] = v.to_bits();
    }
    row[ROW_PARTS_WORD as usize] = 0;
    row[ROW_RANK_WORD as usize] = 0;
    // One part that never thins.
    let header = ComposedHeader {
        tuning: [1.0, 1.0, 4.0, 1000.0, 0.0, 0.0, 1.0, 0.0],
        frame: 0,
        flags: 0,
        forced_level: 0,
        highlight: 0,
    };
    let part = ComposedPart {
        centre: [0.0, 0.0, -2.0],
        radius: 3.0,
        axis: [0.0; 3],
        tube_radius: 0.0,
        piece: 0,
        kind: 0,
        level_widen: 1.0,
        exponents: 0,
    };
    let mut table: Vec<u8> = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::bytes_of(&part));

    // The last class of the cut-out family, or of the one-sided one.
    let mut hw = [DrawIndirectArgs::default(); HW_DRAWS];
    let bin = if masked { 11 } else { 3 };
    if tier == Tier::Hardware {
        hw[bin] = DrawIndirectArgs {
            vertex_count: 384,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        };
    }
    // The draws' bases (the cull's range words).
    let mut ranges = [[0u32; 2]; HW_DRAWS];
    ranges[bin][0] = first;
    let st = wgpu::BufferUsages::STORAGE;
    let camera = buffer_init(g, "camera", &[camera], st);
    let pages = buffer_init(g, "pages", &pages, st);
    let quant = buffer_init(g, "quant", &[built.quant], st);
    // The cluster's row at `first` (a bin's first row in a run: bin times the bin capacity).
    let mut rows = vec![bytemuck::Zeroable::zeroed(); first as usize];
    rows.extend_from_slice(&built.visible);
    let visible = buffer_init(g, "visible", &rows, st);
    let instances = buffer_init(g, "instances", &[inst], st);
    let objects = buffer_init(g, "objects", &row, st);
    let published_objects = buffer_init(g, "composed objects", &row, st);
    let composed_parts = buffer_init(g, "composed parts", &table, st);
    let hw_indirect = buffer_init(g, "hw indirect", &hw, wgpu::BufferUsages::INDIRECT);
    let hw_ranges = buffer_init(g, "hw ranges", &ranges, wgpu::BufferUsages::VERTEX);
    // The software bins' `{first, count}` and dispatches: one-sided at 0, masked after it.
    let mut meta = [0u32; 4];
    let mut sw_dispatch = [0u32; 8];
    sw_dispatch[0..3].copy_from_slice(&[0, 1, 1]);
    sw_dispatch[4..7].copy_from_slice(&[0, 1, 1]);
    if tier != Tier::Hardware {
        let at = usize::from(masked);
        meta[at * 2..at * 2 + 2].copy_from_slice(&[first, 1]);
        sw_dispatch[at * 4] = 1;
    }
    let sw_meta = buffer_init(g, "sw meta", &meta, st);
    let sw_dispatch = buffer_init(g, "sw dispatch", &sw_dispatch, wgpu::BufferUsages::INDIRECT);
    let materials = buffer_init(g, "materials", &material, st);
    let material_textures = buffer_init(g, "material textures", &tex_data, st);
    let entries = helio_mats::create_identity_entries(&g.device, 4);
    let graph_textures = helio_mats::create_empty_graph_textures(&g.device);
    let demand = helio_mats::create_demand_buffer(&g.device, 4);
    let feedback = helio_mats::create_feedback_buffer(&g.device);

    if tier == Tier::Depth {
        let textures = MaterialTextureBindings {
            material_textures: &material_textures,
            texture_views: &view_refs,
            sampler: &sampler,
            entries: &entries,
            graph_textures: &graph_textures,
            demand: &demand,
            feedback: &feedback,
            feedback_origin: [0, 0],
            version: 0,
        };
        let contexts = buffer_init(
            g,
            "contexts",
            &helio_vg_format::instance_context_stand_in(),
            st,
        );
        let inputs = VgDepthInputs {
            camera: &camera,
            pages: &pages,
            asset_quant: &quant,
            visible: &visible,
            vg_instances: &instances,
            objects: &objects,
            published: composed.then_some((&published_objects, &composed_parts)),
            contexts: &contexts,
            poses: None,
            materials: &materials,
            textures,
        };
        // The quad is flat and faces the eye: one depth everywhere.
        let at_quad = proj * glam::Vec4::new(0.0, 0.0, -2.0, 1.0);
        return Some(depth_covered(
            g,
            &inputs,
            bin as u32,
            first,
            at_quad.z / at_quad.w,
        ));
    }

    let raster = VgRaster::new(
        &g.device,
        VgRasterConfig {
            force_tile_fallback: tier == Tier::Tiled,
            ..Default::default()
        },
    );
    if tier == Tier::Atomic && raster.uses_tile_fallback() {
        return None;
    }
    let mut targets = VgTargets::new(&g.device, W, H, &raster);
    let inputs = VgRasterInputs {
        fade_base: 0,
        frame: 0,
        render_scale: 1.0,
        camera: &camera,
        view_index: 0,
        pages: &pages,
        asset_quant: &quant,
        visible: &visible,
        vg_instances: &instances,
        objects: &objects,
        published: composed.then_some((&published_objects, &composed_parts)),
        contexts: None,
        poses: None,
        hw_indirect: &hw_indirect,
        hw_indirect_offset: 0,
        hw_ranges: &hw_ranges,
        hw_ranges_offset: 0,
        sw_meta: &sw_meta,
        sw_meta_offset_words: 0,
        sw_dispatch: &sw_dispatch,
        sw_dispatch_offset: 0,
        masked: Some(VgMaskedInputs {
            materials: &materials,
            material_textures: MaterialTextureBindings {
                material_textures: &material_textures,
                texture_views: &view_refs,
                sampler: &sampler,
                entries: &entries,
                graph_textures: &graph_textures,
                demand: &demand,
                feedback: &feedback,
                feedback_origin: [0, 0],
                version: 0,
            },
            sw_meta_offset_words: 2,
            sw_dispatch_offset: 16,
        }),
        clip: None,
    };
    let mut enc = g.device.create_command_encoder(&Default::default());
    raster.encode(&g.device, &g.queue, &mut enc, &mut targets, &inputs);
    g.queue.submit([enc.finish()]);
    // Pixels whose id names the row at `first` (the zeroed rows before it hold the same cluster:
    // a draw that loses its base covers the same pixels under another row's id).
    Some(if tier == Tier::Hardware {
        read_vis(g, &targets.vis)
            .iter()
            .filter(|v| **v != VIS_EMPTY && helio_vg_format::vis_cluster(**v) == first)
            .count()
    } else {
        // A software key is `[id, depth bits]`; depth 0 is an untouched pixel.
        read_keys(g, &targets.sw_keys)
            .iter()
            .filter(|k| k[1] != 0 && helio_vg_format::vis_cluster(k[0]) == first)
            .count()
    })
}

/// Texels of a shadow face the hardware bin `bin` wrote, its rows from `first`; each holds `depth`.
fn depth_covered(g: &Gpu, inputs: &VgDepthInputs<'_>, bin: u32, first: u32, depth: f32) -> usize {
    let raster = VgDepthRaster::new(&g.device);
    let map = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow face"),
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
    let view = map.create_view(&Default::default());
    // The cull's state: every hardware draw empty but `bin`'s, and its range word.
    let args = helio_pass_vg_cull::hw_draw_args_offset(0, HW_DRAWS as u32 - 1) + 16;
    let ranges = helio_pass_vg_cull::range_offset(0, HW_DRAWS as u32 - 1) + 8;
    let mut state = vec![0u32; args.max(ranges) as usize / 4];
    let at = helio_pass_vg_cull::hw_draw_args_offset(0, bin) as usize / 4;
    state[at..at + 4].copy_from_slice(&[384, 1, 0, 0]);
    state[helio_pass_vg_cull::range_offset(0, bin) as usize / 4] = first;
    let state = buffer_init(
        g,
        "state",
        &state,
        wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::VERTEX,
    );
    let groups = raster.groups(&g.device, inputs);
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut commands = helio_core::CommandRecorder::from_encoder(&mut enc);
        let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow face"),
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
        raster.draw(&mut pass, &groups, &state);
    }
    g.queue.submit([enc.finish()]);
    let written: Vec<f32> = read_vis(g, &map)
        .into_iter()
        .map(f32::from_bits)
        .filter(|d| *d != 1.0)
        .collect();
    for d in &written {
        assert!(
            (d - depth).abs() < 1e-5,
            "depth {d}, the quad is at {depth}"
        );
    }
    written.len()
}

fn read_keys(g: &Gpu, keys: &wgpu::Buffer) -> Vec<[u32; 2]> {
    let size = u64::from(W * H) * 8;
    let rb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sw keys readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(keys, 0, &rb, 0, size);
    g.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let v = rb.slice(..).get_mapped_range().unwrap().to_vec();
    rb.unmap();
    bytemuck::cast_slice(&v).to_vec()
}

/// A full cluster of a composed plant reaches the visibility target through the masked raster
/// (a two-sided leaf) and the opaque one (bin 3: a trunk's), as on a plain instance, with its
/// textures read through the texture data or the row.
#[test]
fn a_full_cluster_of_a_composed_instance_draws_through_the_masked_and_opaque_rasters() {
    let Some(g) = gpu() else { return };
    let full = (W * H) as usize;
    for masked in [true, false] {
        for composed in [false, true] {
            for (texture_data, first) in [(false, 0), (true, 0), (true, 3 << 20), (true, 6 << 20)] {
                let n = covered(&g, composed, texture_data, masked, first, TWO_SIDED);
                let case = format!("masked {masked}, composed {composed}, texture data {texture_data}, first row {first}");
                eprintln!("{case}: {n} of {full} pixels");
                assert!(n > full * 9 / 10, "{case}: only {n} of {full} pixels drawn");
            }
        }
    }
}

/// Sidedness is the material's, plain and composed, through both hardware rasters: one-sided draws
/// its front faces and none of its back faces (a mirrored object's front is still its front),
/// two-sided draws both. The opaque pipelines take one-sided surfaces only (the cull sends
/// two-sided ones to the masked bins).
#[test]
fn a_one_sided_leaf_is_drawn_from_its_front_only_plain_and_composed() {
    let Some(g) = gpu() else { return };
    let full = (W * H) as usize;
    for composed in [false, true] {
        for masked in [true, false] {
            for two_sided in [false, true] {
                if two_sided && !masked {
                    continue;
                }
                for mirrored in [false, true] {
                    for back in [false, true] {
                        let sides = Sides {
                            two_sided,
                            back,
                            mirrored,
                        };
                        let n = covered(&g, composed, false, masked, 0, sides);
                        let case = format!("masked {masked}, composed {composed}, {sides:?}");
                        if back && !two_sided {
                            assert_eq!(n, 0, "{case}: a back face is drawn");
                        } else {
                            assert!(n > full * 9 / 10, "{case}: only {n} of {full} pixels drawn");
                        }
                    }
                }
            }
        }
    }
}

/// The same sidedness through the software rasters. The masked atomic kernel reads it from the
/// material, so it draws both kinds. The opaque atomic kernel and the tiled fallback only cull
/// back faces: the cull never sends them a two-sided surface (`surface_bin` in `vg_cull.wgsl`),
/// and without 64-bit atomics a two-sided surface stays in the hardware raster.
#[test]
fn a_one_sided_leaf_is_drawn_from_its_front_only_through_the_software_rasters() {
    let Some(g) = gpu() else { return };
    let full = (W * H) as usize;
    for (tier, masked, two_sided) in [
        (Tier::Atomic, true, true),
        (Tier::Atomic, true, false),
        (Tier::Atomic, false, false),
        (Tier::Tiled, false, false),
    ] {
        for composed in [false, true] {
            for mirrored in [false, true] {
                for back in [false, true] {
                    let sides = Sides {
                        two_sided,
                        back,
                        mirrored,
                    };
                    let case = format!("{tier:?}, masked {masked}, composed {composed}, {sides:?}");
                    let Some(n) = covered_by(&g, tier, composed, false, masked, 0, sides) else {
                        eprintln!("skipping {case}: no 64-bit atomics");
                        continue;
                    };
                    if back && !two_sided {
                        assert_eq!(n, 0, "{case}: a back face is drawn");
                    } else {
                        assert!(n > full * 9 / 10, "{case}: only {n} of {full} pixels drawn");
                    }
                }
            }
        }
    }
}

/// A shadow face holds a composed instance's clusters where it holds a plain one's, in the opaque
/// and the masked bin, from either side of the leaf (Plugin_Meshes#46). With the release flags, so
/// on DX12 a bin whose rows do not start at 0 must keep its base.
#[test]
fn a_composed_instance_is_drawn_into_a_shadow_face_as_a_plain_one() {
    let Some(g) = gpu() else { return };
    let full = (W * H) as usize;
    for masked in [true, false] {
        for first in [0, 3 << 20] {
            for back in [false, true] {
                let sides = Sides { back, ..TWO_SIDED };
                let [plain, composed] = [false, true].map(|composed| {
                    covered_by(&g, Tier::Depth, composed, false, masked, first, sides).unwrap()
                });
                let case = format!("masked {masked}, first row {first}, back {back}");
                assert!(
                    plain > full * 9 / 10,
                    "{case}: only {plain} of {full} texels"
                );
                assert_eq!(composed, plain, "{case}");
            }
        }
    }
}
