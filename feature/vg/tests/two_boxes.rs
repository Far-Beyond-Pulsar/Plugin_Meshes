//! Two boxes side by side under a light from above, one the mirror image of the other by its scale
//! alone, drawn by each of the programs that draw meshes:
//!
//! - the picture is its own mirror image, normal maps too;
//! - in the editor, a selected one has its outline, the same whether its triangles or its clusters
//!   are drawn.
mod common;

use std::sync::{Arc, RwLock};

use common::{Selection, Virtualised};
use glam::{Mat4, Vec3};
use helio::{Camera, RendererBuilder, RendererConfig};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mesh_api::PackedVertex;
use helio_mesh_host::{MeshComponent, StaticObjectComponent};
use helio_presets::Preset;
use helio_vg_build::{build_vgeo_observed, BuildOptions, MeshInput};
use helio_vg_format::{GpuVgInstance, VertexAttr, ATTR_STRIDE, INST_CONE_CULL, INST_ENABLED};
use helio_vg_stream::{VgRuntime, VgRuntimeSettings, VgeoBytes};
use pulsar_scenedb::gpu::{
    EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore, TextureStore,
};
use wgpu::util::DeviceExt;

/// Rows the scene's columns hold.
const ROWS: u32 = 16;

/// What draws the boxes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum By {
    Classic,
    Clusters,
    Transparent,
    Forward,
}

struct Corner {
    position: Vec3,
    normal: Vec3,
    tangent: Vec3,
    uv: [f32; 2],
}

/// A box of half extent 1, each face with UV 0 to 1.
fn cube() -> (Vec<Corner>, Vec<u32>) {
    let (mut corners, mut indices) = (Vec::new(), Vec::new());
    for axis in 0..3 {
        let along = |at: usize| Vec3::from_array(std::array::from_fn(|k| f32::from(k == at % 3)));
        for sign in [-1.0, 1.0] {
            let normal = along(axis) * sign;
            let (mut u, mut v) = (along(axis + 1), along(axis + 2));
            if sign < 0.0 {
                (u, v) = (v, u);
            }
            let base = corners.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                corners.push(Corner {
                    position: normal + u * a + v * b,
                    normal,
                    tangent: u,
                    uv: [(a + 1.0) / 2.0, (b + 1.0) / 2.0],
                });
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    (corners, indices)
}

fn cooked(corners: &[Corner], indices: &[u32]) -> Vec<u8> {
    let positions: Vec<[f32; 3]> = corners.iter().map(|c| c.position.to_array()).collect();
    let attributes = corners.iter().flat_map(|corner| {
        VertexAttr {
            normal: corner.normal.to_array(),
            tangent: corner.tangent.to_array(),
            bitangent_sign: 1.0,
            uv0: corner.uv,
            uv1: [0.0; 2],
            color: [1.0; 4],
            facet: 0,
        }
        .encode()
    });
    build_vgeo_observed(
        &MeshInput {
            positions: &positions,
            attributes: &attributes.collect::<Vec<u8>>(),
            attribute_stride: ATTR_STRIDE as usize,
            indices,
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

/// The settled picture of the boxes, whose normal map is `texel` all over, in the editor with the
/// left one selected or not.
fn picture(
    (device, queue): &(Arc<wgpu::Device>, Arc<wgpu::Queue>),
    by: By,
    texel: [u8; 4],
    selected: bool,
) -> Vec<u8> {
    let mut scene = pulsar_scenedb::SceneDb::new();
    let store = SceneGpuStore::new(
        &EngineGpuContext::new(device.clone(), queue.clone()),
        SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    MeshComponent::register_gpu_columns_growable(&store, ROWS, device);
    MaterialComponent::register_gpu_columns_growable(&store, ROWS, device);
    StaticObjectComponent::register_gpu_columns_growable(&store, ROWS, device);
    LightComponent::register_gpu_columns_growable(&store, ROWS, device);
    let textures = Arc::new(RwLock::new(TextureStore::with_reserved_slots(
        16,
        helio_core::TEXTURE_TABLE_RESERVED_SLOTS,
    )));
    let normal_map = textures
        .write()
        .unwrap()
        .register_mips(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("test normal map"),
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            &[&texel],
        )
        .unwrap();
    scene.world.attach_gpu_mirror(
        GpuMirrorHandle::new(Arc::new(store), queue.clone())
            .with_texture_store(textures)
            .unwrap(),
    );
    let world = &mut scene.world;

    let mut row = helio_mats::MaterialRow::new([0.7, 0.7, 0.7, 1.0], 0.8, 0.0, [0.0; 3], 0.0);
    row.tex_normal = normal_map;
    row.flags |= helio_mats::FLAG_HAS_NORMAL_MAP;
    if by == By::Transparent {
        row.flags |= helio_mats::FLAG_ALPHA_BLEND | helio_mats::FLAG_TRANSPARENT_ONLY;
    }
    let material_class = row.material_class;
    let material = world.spawn();
    world.insert(material, MaterialComponent::from(row));

    let (corners, indices) = cube();
    let file = cooked(&corners, &indices);
    let vertices = corners.iter().map(|corner| {
        PackedVertex::from_components(
            corner.position.to_array(),
            corner.normal.to_array(),
            corner.uv,
            corner.tangent.to_array(),
            1.0,
        )
    });
    let mesh = world.spawn();
    let component = MeshComponent {
        vertices: vertices.collect(),
        indices,
    };
    world.insert(mesh, component);
    let mirror = world.gpu_mirror().cloned().unwrap();
    let vertex_range = MeshComponent::vertices_gpu_handle(mirror.store(), mesh.index()).unwrap();
    let index_range = MeshComponent::indices_gpu_handle(mirror.store(), mesh.index()).unwrap();
    let objects = [(-1.5, 1.0), (1.5, -1.0)].map(|(x, side)| {
        let at = Mat4::from_translation(Vec3::X * x) * Mat4::from_scale(Vec3::new(side, 1.0, 1.0));
        let object = helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material.index(),
            material.generation().wrapping_add(1),
            at,
            [x, 0.0, 0.0, 3f32.sqrt()],
            index_range.count,
            index_range.offset,
            vertex_range.offset as i32,
            material_class,
            0,
            0,
        );
        let entity = world.spawn();
        world.insert(entity, StaticObjectComponent::from(object));
        entity.index()
    });
    let light = world.spawn();
    let sun = Vec3::new(0.0, -1.0, -1.0).normalize();
    let row = helio_light_api::GpuLight {
        direction_outer: [sun.x, sun.y, sun.z, 0.0],
        color_intensity: [1.0, 1.0, 1.0, 1.5],
        light_type: helio_light_api::LightType::Directional as u32,
        ..Default::default()
    };
    world.insert(
        light,
        LightComponent::from(helio_light_api::LightRow::from(row)),
    );
    world.flush_gpu_mirror(queue);

    let mut config = RendererConfig::new(320, 180, wgpu::TextureFormat::Rgba8Unorm);
    let runtime = (by == By::Clusters).then(|| {
        let runtime = VgRuntime::new(VgRuntimeSettings::default());
        runtime.request_asset(7, Arc::new(VgeoBytes::new(file).unwrap()));
        runtime
    });
    if let Some(runtime) = &runtime {
        config = helio_pass_vg::with_virtual_geometry(config, runtime);
    }
    let mut builder = RendererBuilder::new(config.clone(), mirror);
    let init = |label, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    if selected {
        let mut rows = [0u32; ROWS as usize];
        rows[objects[0] as usize] = 1;
        builder = builder.with_scene_derivation(Box::new(Selection {
            owners: init(
                "test owners",
                bytemuck::cast_slice(&(1..=ROWS).collect::<Vec<_>>()),
            ),
            selected: init("test selection", bytemuck::cast_slice(&rows)),
        }));
    }
    if runtime.is_some() {
        let instances = objects.map(|object_row| GpuVgInstance {
            asset_slot: 0,
            flags: INST_ENABLED | INST_CONE_CULL,
            lod_error_scale: 1.0,
            object_row,
        });
        let mut suppressed = [0u32; ROWS as usize];
        for row in objects {
            suppressed[row as usize] = helio_mesh_api::REPRESENTATION_SUPPRESSED;
        }
        builder = builder.with_scene_derivation(Box::new(Virtualised {
            instances: init("test instances", bytemuck::cast_slice(&instances)),
            suppressed: init("test suppressed", bytemuck::cast_slice(&suppressed)),
        }));
    }
    let preset = match by {
        By::Forward => Preset::Forward,
        _ => Preset::Deferred,
    };
    let mut renderer = builder
        .with_external_device()
        .with_pass_build_context(Box::new(move |ctx: helio::PassBuildContext<'_>| {
            helio_mesh_host::presets::with(preset, &helio_feature_api::FeatureSet::new()).build(ctx)
        }))
        .build(
            device.clone(),
            queue.clone(),
            320,
            180,
            config.surface_format,
        );

    renderer.set_editor_mode(true);

    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, 6.0),
        Vec3::ZERO,
        Vec3::Y,
        0.7,
        320.0 / 180.0,
        0.1,
        100.0,
    );
    let texture = common::target_texture(device);
    let view = texture.create_view(&Default::default());
    // The programs compile beside the frames, and the clusters stream: until both boxes are
    // there, and then until the picture has settled.
    let start = std::time::Instant::now();
    let mut settled = 0;
    loop {
        renderer.render(&camera, &view).expect("frame");
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let image = common::read_image(device, queue, &texture);
        let fronts = fronts(&image);
        if fronts.iter().flatten().all(|value| *value > 1.0) {
            settled += 1;
        }
        if settled == 8 {
            return image;
        }
        assert!(
            start.elapsed().as_secs() < 60,
            "{by:?} never drew both: {fronts:?}"
        );
    }
}

/// The mean colour in the middle of the left box's front and of the right one's.
fn fronts(image: &[u8]) -> [[f32; 3]; 2] {
    // They are 5 m away, at z = 1: 49 pixels a metre.
    [160 - 74, 160 + 74].map(|x: usize| {
        let mut sum = [0.0; 3];
        for (dx, y) in (0..20).flat_map(|dx| (80..100).map(move |y| (dx, y))) {
            let at = (y * 320 + x - 10 + dx) * 4;
            for (sum, value) in sum.iter_mut().zip(&image[at..at + 3]) {
                *sum += f32::from(*value) / 400.0;
            }
        }
        sum
    })
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    let apart = a.into_iter().zip(b).map(|(a, b)| (a - b).abs());
    apart.fold(0.0, f32::max)
}

#[test]
fn a_mirrored_object_has_the_same_bumps() {
    let Some(gpu) = common::device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: mirrored normal maps");
        return;
    };
    let mut wrong = Vec::new();
    for by in [By::Classic, By::Clusters, By::Transparent, By::Forward] {
        if by == By::Clusters && !helio_pass_vg::virtual_geometry_supported(&gpu.0) {
            continue;
        }
        // Everything leans up the picture, toward the light, or down.
        let [up, up_mirrored] = fronts(&picture(&gpu, by, [128, 210, 225, 255], false));
        let [down, down_mirrored] = fronts(&picture(&gpu, by, [128, 46, 225, 255], false));
        eprintln!("{by:?}: up {up:?} {up_mirrored:?}, down {down:?} {down_mirrored:?}");
        assert!(apart(up, down) > 20.0, "{by:?} shows its normal map");
        if apart(up, up_mirrored) > 3.0 || apart(down, down_mirrored) > 3.0 {
            wrong.push(by);
        }
    }
    assert!(wrong.is_empty(), "lit from the wrong side by {wrong:?}");
}

/// The pixels of the outline: yellow, which nothing else here is.
fn outline(image: &[u8]) -> Vec<bool> {
    let yellow = |pixel: &[u8; 4]| pixel[0] > 90 && pixel[1] > 70 && pixel[2] < pixel[1] / 2;
    image.as_chunks::<4>().0.iter().map(yellow).collect()
}

#[test]
fn a_selected_object_drawn_as_clusters_has_its_outline() {
    let Some(gpu) = common::device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: selection outline");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&gpu.0) {
        return;
    }
    let [classic, clusters] = [By::Classic, By::Clusters]
        .map(|by| outline(&picture(&gpu, by, [128, 128, 255, 255], true)));
    let count = |outline: &[bool]| outline.iter().filter(|pixel| **pixel).count();
    let differ = classic
        .iter()
        .zip(&clusters)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "{} pixels of outline, {} of clusters', {differ} differ",
        count(&classic),
        count(&clusters)
    );
    assert!(count(&classic) > 300, "the box of triangles has an outline");
    assert!(differ * 50 < count(&classic), "{differ} pixels differ");
}
