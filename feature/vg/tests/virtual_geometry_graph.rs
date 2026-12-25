//! The virtual-geometry chain inside the default deferred graph: the pass set
//! is added in order when asked for, builds against a real device (pipelines,
//! storage-capable G-buffer targets, the late pyramid), and an idle chain
//! (nothing registered, so nothing VG-active) records nothing and produces no
//! validation errors. Also checks the classic graph is untouched without it.
use std::sync::Arc;

use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports};
use helio_frame_api::FrameNode;
use helio_vg_format::{GpuVgInstance, INST_ENABLED, INST_PUBLISHED, PAGE_BYTES};
use helio_vg_stream::{pool_size, CardMemory, VgRuntime, VgRuntimeSettings};
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};

/// `VG_DEBUG_VIEW` is process-wide: tests that build a VG config hold this.
static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: required_wgpu_features(adapter.features()),
                required_limits: required_wgpu_limits(adapter.limits()),
                experimental_features: required_experimental_features(adapter.features()),
                ..Default::default()
            })
            .await
            .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    })
}

fn mirror(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> GpuMirrorHandle {
    let gpu_context = EngineGpuContext::new(Arc::clone(device), Arc::clone(queue));
    let mut gpu_store = SceneGpuStore::new(
        &gpu_context,
        SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    helio_mesh_host::MeshComponent::register_gpu_columns_growable(&mut gpu_store, 16, device);
    helio_mats::host_rows::MaterialComponent::register_gpu_columns_growable(
        &mut gpu_store,
        16,
        device,
    );
    helio_mesh_host::StaticObjectComponent::register_gpu_columns_growable(
        &mut gpu_store,
        16,
        device,
    );
    helio_light_host::LightComponent::register_gpu_columns_growable(&mut gpu_store, 16, device);
    GpuMirrorHandle::new(Arc::new(gpu_store), Arc::clone(queue))
}

fn build(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    runtime: Option<&VgRuntime>,
) -> helio::Renderer {
    build_with(
        device,
        queue,
        runtime,
        helio_feature_api::FeatureSet::new(),
        None,
    )
}

/// [`build`] with another plugin's `features`, over the scene rows `derived` publishes.
fn build_with(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    runtime: Option<&VgRuntime>,
    features: helio_feature_api::FeatureSet,
    derived: Option<Box<dyn helio_core::SceneDerivation>>,
) -> helio::Renderer {
    let mut config = RendererConfig::new(320, 180, wgpu::TextureFormat::Rgba8Unorm);
    if let Some(runtime) = runtime {
        config = helio_pass_vg::with_virtual_geometry(config, runtime);
    }
    let mut builder = RendererBuilder::new(config.clone(), mirror(device, queue));
    if let Some(derived) = derived {
        builder = builder.with_scene_derivation(derived);
    }
    builder
        .with_feature(helio::AmbientLight {
            color: [0.5, 0.5, 0.6],
            intensity: 1.0,
        })
        .with_external_device()
        .with_pass_build_context(Box::new(move |ctx: helio::PassBuildContext<'_>| {
            helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &features).build(ctx)
        }))
        .build(
            Arc::clone(device),
            Arc::clone(queue),
            320,
            180,
            config.surface_format,
        )
}

fn target(device: &wgpu::Device) -> wgpu::TextureView {
    target_texture(device).create_view(&Default::default())
}

fn target_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vg graph smoke target"),
        size: wgpu::Extent3d {
            width: 320,
            height: 180,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

#[test]
fn the_chain_is_absent_by_default_and_idle_without_assets() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: virtual geometry graph");
        return;
    };
    let camera = Camera::perspective_look_at(
        glam::Vec3::new(0.0, 1.0, 4.0),
        -glam::Vec3::Z,
        glam::Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        320.0 / 180.0,
        0.1,
        100.0,
    );
    let view = target(&device);

    // Classic graph: no VG pass at all.
    let classic = build(&device, &queue, None);
    assert!(!classic.graph_members().contains(&"VgCullEarly"));
    assert!(!classic.graph_members().contains(&"VgShade"));

    // Requested: present when the device supports it, absent otherwise.
    let runtime = VgRuntime::new(VgRuntimeSettings::default());
    let renderer = build(&device, &queue, Some(&runtime));
    let supported = helio_pass_vg::virtual_geometry_supported(&device);
    assert_eq!(renderer.graph_members().contains(&"VgCullEarly"), supported);
    assert_eq!(renderer.graph_members().contains(&"VgShade"), supported);

    for mut renderer in [classic, renderer] {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for _ in 0..4 {
            renderer.render(&camera, &view).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "idle chain GPU validation: {error:?}");
    }
    // Nothing was registered, so the store was created lazily at most and no
    // asset is ready.
    assert!(!runtime.any_ready());
}

/// The renderer's own streaming pass applies the pool's limit: the card's free memory while the
/// setting is 0, then a size set while it runs.
#[test]
fn a_frame_applies_the_pool_limit_the_card_and_the_settings_give() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: virtual geometry pool limit");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&device) {
        eprintln!("GPU_VALIDATION_SKIPPED_UNSUPPORTED: virtual geometry pool limit");
        return;
    }
    let camera = Camera::perspective_look_at(
        glam::Vec3::new(0.0, 1.0, 4.0),
        -glam::Vec3::Z,
        glam::Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        320.0 / 180.0,
        0.1,
        100.0,
    );
    let view = target(&device);
    let runtime = VgRuntime::new(VgRuntimeSettings::default());
    let mut renderer = build(&device, &queue, Some(&runtime));
    let mut limit_after_a_frame = || {
        renderer.render(&camera, &view).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let stats = runtime
            .with_store(|s| s.stats())
            .expect("the pass made the store");
        let bytes = |pages: u32| u64::from(pages) * u64::from(PAGE_BYTES);
        (bytes(stats.slot_limit), bytes(stats.slot_ceiling))
    };
    let (limit, ceiling) = limit_after_a_frame();
    assert_eq!(
        limit,
        pool_size::FLOOR.min(ceiling),
        "the card has not been read"
    );
    runtime.set_card_memory(Some(CardMemory {
        budget: 64 << 30,
        used: 1 << 30,
    }));
    assert_eq!(
        limit_after_a_frame().0,
        ceiling.min(61 << 30),
        "a card with room"
    );
    runtime.set_settings(VgRuntimeSettings {
        page_budget_mb: 64,
        ..Default::default()
    });
    assert_eq!(
        limit_after_a_frame().0,
        64 << 20,
        "a size set while it runs"
    );
}

#[test]
fn vg_debug_view_env_var_selects_the_initial_debug_mode() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    use helio_vg_format::debug_view::{VgDebugView, ENV_VAR};
    // Env vars are process-wide: this is the only test of this binary that
    // touches it, and it restores the previous value.
    let previous = std::env::var_os(ENV_VAR);
    let runtime = VgRuntime::new(VgRuntimeSettings::default());
    let config = || RendererConfig::new(64, 64, wgpu::TextureFormat::Rgba8Unorm);

    std::env::set_var(ENV_VAR, "lod");
    assert_eq!(
        helio_pass_vg::with_virtual_geometry(config(), &runtime).debug_mode,
        VgDebugView::LodLevel.id()
    );
    std::env::set_var(ENV_VAR, "21");
    assert_eq!(
        helio_pass_vg::with_virtual_geometry(config(), &runtime).debug_mode,
        VgDebugView::ClusterId.id()
    );
    std::env::set_var(ENV_VAR, "not a view");
    assert_eq!(
        helio_pass_vg::with_virtual_geometry(config(), &runtime).debug_mode,
        0
    );
    // An explicit mode wins over the environment.
    std::env::set_var(ENV_VAR, "lod");
    let mut explicit = config();
    explicit.debug_mode = 5;
    assert_eq!(
        helio_pass_vg::with_virtual_geometry(explicit, &runtime).debug_mode,
        5
    );
    std::env::remove_var(ENV_VAR);
    assert_eq!(
        helio_pass_vg::with_virtual_geometry(config(), &runtime).debug_mode,
        0
    );

    if let Some(previous) = previous {
        std::env::set_var(ENV_VAR, previous);
    }
}

#[test]
fn the_chain_registers_every_vg_debug_view_with_its_category() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: virtual geometry debug views");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&device) {
        return;
    }
    let runtime = VgRuntime::new(VgRuntimeSettings::default());
    let renderer = build(&device, &queue, Some(&runtime));
    let views = renderer.available_debug_views();
    let categories = renderer.available_debug_view_categories();
    for view in helio_vg_format::debug_view::ALL {
        let found = views.iter().find(|v| v.debug_mode == view.id());
        let found = found.unwrap_or_else(|| panic!("{view:?} is not registered"));
        assert_eq!(found.name, view.name());
        assert!(
            categories
                .iter()
                .any(|(mode, category)| *mode == view.id() && *category == "Virtual Geometry"),
            "{view:?} has no Virtual Geometry category"
        );
    }
    // No other pass reuses one of our ids.
    for view in helio_vg_format::debug_view::ALL {
        let count = views.iter().filter(|v| v.debug_mode == view.id()).count();
        assert_eq!(count, 1, "{view:?} is registered {count} times");
    }
}

/// Instance and object rows of one quad each, placed at `x`.
struct Rows {
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
}

fn rows(device: &wgpu::Device, asset_slot: u32, flags: u32, at: &[f32]) -> Rows {
    use wgpu::util::DeviceExt;
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let init = |label, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let instances: Vec<GpuVgInstance> = (0..at.len() as u32)
        .map(|object_row| GpuVgInstance {
            asset_slot,
            flags,
            lod_error_scale: 1.0,
            object_row,
        })
        .collect();
    let objects: Vec<helio_mesh_api::StaticObjectRow> = at
        .iter()
        .map(|&x| {
            let mut row: helio_mesh_api::StaticObjectRow = bytemuck::Zeroable::zeroed();
            // A generation of 0 is a row of no mesh, which the tree leaves out.
            row.mesh_generation = 1;
            row.transform =
                glam::Mat4::from_translation(glam::vec3(x, 0.0, 0.0)).to_cols_array_2d();
            row.prev_transform = row.transform;
            row.normal_mat = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ];
            row.bounds = [x, 0.0, 0.0, 1.0];
            row
        })
        .collect();
    Rows {
        instances: init("test instances", bytemuck::cast_slice(&instances)),
        objects: init("test objects", bytemuck::cast_slice(&objects)),
    }
}

/// The scene's rows, as the meshes' host derives them.
struct SceneRows(Rows);

impl helio_core::SceneDerivation for SceneRows {
    fn name(&self) -> &'static str {
        "TestSceneRows"
    }

    fn derive(
        &mut self,
        _ctx: &helio_core::SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> helio_core::SceneDerivationOutput {
        let handle = |buffer: &wgpu::Buffer, row_bytes| helio_core::BufferHandle {
            buffer: buffer.clone(),
            epoch: 1,
            row_bytes,
            content_generation: 1,
        };
        helio_core::SceneDerivationOutput {
            buffers: vec![
                (
                    helio_mesh_api::VG_INSTANCE_ROWS.key(),
                    handle(&self.0.instances, 16),
                ),
                (
                    helio_mesh_api::STATIC_OBJECTS.key(),
                    handle(&self.0.objects, 240),
                ),
            ],
            ..Default::default()
        }
    }
}

/// An owner of instances without level objects: publishes `rows`, `count` of them live, and offers
/// `gate`.
#[derive(Clone)]
struct Owner {
    rows: Arc<Rows>,
    count: u32,
    gate: helio_vg_format::VgRunGate,
}

struct OwnerPass {
    decls: Vec<PortDecl>,
    ports: OwnerPorts,
    owner: Owner,
    count: wgpu::Buffer,
    parts: wgpu::Buffer,
}

const COLUMNS: helio_mesh_api::VgPublishedInstances =
    match helio_mesh_api::vg_published_instances(&helio_vg_format::VgRun::DIRECT) {
        Some(columns) => columns,
        None => panic!("the frame's run draws published rows"),
    };

/// Instances, objects, composed parts and count.
#[derive(Clone, Copy)]
struct OwnerPorts([Port<Buffer>; 4]);

impl Ports for OwnerPorts {
    fn declare(io: &mut Io) -> Self {
        Self([
            io.publish("instances", COLUMNS.instances),
            io.publish("objects", COLUMNS.objects),
            io.publish("composed_parts", COLUMNS.composed_parts),
            io.publish("count", COLUMNS.count),
        ])
    }
}

impl helio_core::RenderPass for OwnerPass {
    fn name(&self) -> &'static str {
        "TestOwner"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, io: &mut helio_core::PassIo) {
        let rows = &self.owner.rows;
        for (port, buffer) in
            self.ports
                .0
                .into_iter()
                .zip([&rows.instances, &rows.objects, &self.parts, &self.count])
        {
            io.publish_buffer(port, buffer);
        }
    }

    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

impl helio_feature_api::Feature for Owner {
    fn id(&self) -> &'static str {
        "test.owner"
    }

    fn register(&self, registrar: &mut helio_feature_api::FeatureRegistrar<'_>) {
        let owner = self.clone();
        registrar.node(
            helio_feature_api::pass_node(
                "test_owner",
                "Test Owner",
                "Test",
                "Publishes instances.",
                move |build| {
                    use wgpu::util::DeviceExt;
                    let init = |label, contents: &[u8]| {
                        build
                            .env
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some(label),
                                contents,
                                usage: wgpu::BufferUsages::STORAGE,
                            })
                    };
                    let count = init("test count", bytemuck::cast_slice(&[owner.count, 0, 0, 0]));
                    let parts = init("test parts", &helio_vg_format::composed::stand_in());
                    build
                        .env
                        .shared(helio_mesh_api::VgRunOffers::default)
                        .offer("test", owner.gate.clone());
                    let mut io = Io::default();
                    let ports = OwnerPorts::declare(&mut io);
                    build.graph.add_pass(Box::new(OwnerPass {
                        decls: io.into_ports(),
                        ports,
                        owner: owner.clone(),
                        count,
                        parts,
                    }));
                    Ok(())
                },
            )
            .with_ports::<OwnerPorts>()
            .before_phase(helio_frame_api::Phase::GBuffer, 3),
        );
    }
}

/// How many pixels of the left and of the right half `image` differ from `empty` in.
fn covered(image: &[u8], empty: &[u8]) -> [usize; 2] {
    let mut halves = [0; 2];
    for (i, (a, b)) in image.chunks_exact(4).zip(empty.chunks_exact(4)).enumerate() {
        if a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 8) {
            halves[usize::from(i % 320 >= 160)] += 1;
        }
    }
    halves
}

fn read_image(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1280 * 180,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1280),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging
        .slice(..)
        .get_mapped_range()
        .expect("range")
        .to_vec();
    bytes
}

/// The frame's one run draws the scene's instances and an owner's published ones: each alone where
/// it stands, both in one frame, and none of the owner's rows past its count. A frame that holds only
/// the owner's never waits for the run's long pipelines: the owner's gate says when they landed.
#[test]
fn one_run_draws_the_scene_s_rows_and_an_owner_s() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: published rows");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&device) {
        return;
    }
    // A unit quad in the xy plane, facing the camera.
    let positions = [
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0f32],
    ];
    let attributes = [0u8; 4 * helio_vg_format::ATTR_STRIDE as usize];
    let file = helio_vg_build::build_vgeo(
        &helio_vg_build::MeshInput {
            positions: &positions,
            attributes: &attributes,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            indices: &[0, 1, 2, 0, 2, 3],
            tri_material: &[],
        },
        &helio_vg_build::BuildOptions {
            content_id: [7, 0],
            ..Default::default()
        },
    )
    .unwrap();
    let camera = Camera::perspective_look_at(
        glam::Vec3::new(0.0, 0.0, 4.0),
        glam::Vec3::ZERO,
        glam::Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        320.0 / 180.0,
        0.1,
        100.0,
    );

    let draw = |scene: bool, owner: Option<u32>| -> Vec<u8> {
        let runtime = VgRuntime::new(VgRuntimeSettings::default());
        runtime.request_asset(
            7,
            Arc::new(helio_vg_stream::VgeoBytes::new(file.clone()).unwrap()),
        );
        // The asset is the runtime's only one: slot 0. The owner's second row is past its count.
        let derived = scene.then(|| {
            Box::new(SceneRows(rows(&device, 0, INST_ENABLED, &[-1.0])))
                as Box<dyn helio_core::SceneDerivation>
        });
        let gate = helio_vg_format::VgRunGate::default();
        let mut features = helio_feature_api::FeatureSet::new();
        if let Some(count) = owner {
            features = features.with(Owner {
                rows: Arc::new(rows(
                    &device,
                    0,
                    INST_ENABLED | INST_PUBLISHED,
                    &[1.0, -1.0],
                )),
                count,
                gate: gate.clone(),
            });
        }
        let mut renderer = build_with(&device, &queue, Some(&runtime), features, derived);
        renderer.set_debug_mode(helio_vg_format::debug_view::VgDebugView::ClusterId.id());
        let texture = target_texture(&device);
        let view = texture.create_view(&Default::default());
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let start = std::time::Instant::now();
        let mut drawn = 0;
        // Frames after everything landed: the asset streams, the pipelines compile, last frame's
        // depth settles.
        while drawn < 4 {
            renderer.render(&camera, &view).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            assert!(
                start.elapsed().as_secs() < 300,
                "the run's pipelines never landed"
            );
            if runtime.any_ready() && gate.pipelines_ready() {
                drawn += 1;
            } else {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "GPU validation: {error:?}");
        read_image(&device, &queue, &texture)
    };

    let empty = draw(false, None);
    let scene = covered(&draw(true, None), &empty);
    let owner = covered(&draw(false, Some(1)), &empty);
    let both = covered(&draw(true, Some(1)), &empty);
    eprintln!("covered pixels, left and right: scene {scene:?}, owner {owner:?}, both {both:?}");
    // The quad is 1 m at 4 m under a 45 degree view of 180 rows: about 54 pixels a side.
    let quad = 54 * 54;
    assert!(
        scene[0] > quad * 3 / 4 && scene[1] < quad / 8,
        "the scene's alone: {scene:?}"
    );
    assert!(
        owner[1] > quad * 3 / 4 && owner[0] < quad / 8,
        "the owner's one live row alone: {owner:?}"
    );
    assert!(
        both[0] > quad * 3 / 4 && both[1] > quad * 3 / 4,
        "both in one frame: {both:?}"
    );
}
