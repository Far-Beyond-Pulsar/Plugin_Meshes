use super::*;
use helio_core::StandalonePorts;

#[test]
fn graph_routed_coverage_is_attached_and_cleared_without_draws() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
        let pass =
            TransparentPass::new(&device, wgpu::TextureFormat::Rgba16Float).with_reactive_mask();
        for width in [32, 64] {
            let extent = wgpu::Extent3d {
                width,
                height: 8,
                depth_or_array_layers: 1,
            };
            let texture = |format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let accumulation = texture(
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let revealage = texture(
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let depth = texture(
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let coverage = texture(
                wgpu::TextureFormat::R8Unorm,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
            );
            let refraction = texture(
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let refraction_view = refraction.create_view(&Default::default());
            let accumulation_view = accumulation.create_view(&Default::default());
            let revealage_view = revealage.create_view(&Default::default());
            let depth_view = depth.create_view(&Default::default());
            let coverage_view = coverage.create_view(&Default::default());
            queue.write_texture(
                coverage.as_image_copy(),
                &vec![255; (width * 8) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width),
                    rows_per_image: Some(8),
                },
                extent,
            );
            // The pass opens its layers itself (`execute`), cleared even in a
            // frame with nothing to draw; the graph opens no pass for it.
            let ports = StandalonePorts::new(pass.ports());
            let descriptor_context = DescriptorContext {
                target: &accumulation_view,
                ports: ports.read(),
            };
            let mut storage = helio_core::RenderFrameStorage::new();
            assert!(pass
                .render_pass_descriptor(&descriptor_context, &mut storage)
                .is_none());
            let targets = LayerTargets {
                accumulation: accumulation_view.clone(),
                transmittance: revealage_view.clone(),
                refraction: refraction_view.clone(),
                reactive: pass.reactive_mask.then(|| {
                    (
                        coverage_view.clone(),
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    )
                }),
            };
            let attachments = targets.attachments();
            let descriptor = TransparentPass::layers_descriptor(&attachments, &depth_view, None);
            // Accumulation, transmittance, refraction, then the coverage.
            assert_eq!(descriptor.color_attachments.len(), 4);
            assert_eq!(
                descriptor.color_attachments[3].as_ref().unwrap().view,
                &coverage_view
            );
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256 * 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let _clear = encoder.begin_render_pass(&descriptor);
            }
            encoder.copy_texture_to_buffer(
                coverage.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &read,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(8),
                    },
                },
                extent,
            );
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..)
                .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let data = read.slice(..).get_mapped_range().unwrap();
            for row in data.chunks_exact(256) {
                assert!(row[..width as usize].iter().all(|v| *v == 0));
            }
        }
    });
}

#[test]
fn production_pipelines_accept_coverage_and_legacy_templates() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, _) = adapter.request_device(&Default::default()).await.unwrap();
        for coverage in [false, true] {
            for legacy in [false, true] {
                let mut pass = TransparentPass::new(&device, wgpu::TextureFormat::Rgba16Float);
                pass.reactive_mask = coverage;
                if legacy {
                    // A program without coverage support writes the
                    // accumulation, transmittance and refraction only (no
                    // location 3) and must remain usable with either graph.
                    let source = pass
                        .program
                        .replace("HELIO_TRANSPARENT_REACTIVITY", "LEGACY_TEMPLATE")
                        .lines()
                        .filter(|line| {
                            let line = line.trim();
                            line != "@location(3) reactivity: vec4<f32>,"
                                && line != "vec4<f32>(coverage),"
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    assert!(
                        !source.contains("reactivity: vec4<f32>")
                            && !source.contains("vec4<f32>(coverage),"),
                        "the legacy program still writes coverage: the transparent \
                         program's output changed, update this test's edit"
                    );
                    pass.program = source.into();
                }
                let key = RadiantShaderKey {
                    template_id: 0,
                    graph_hash: 0,
                    feature_flags: 0,
                };
                pass.request_pipeline(&device, key);
                if let Err(reason) = pass.pipelines.wait(&key).expect("asked for") {
                    panic!("the pipeline does not build: {reason}");
                }
            }
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    });
}

/// The pass keeps the sun's shadow maps alive by whether its last frame drew a
/// transparent layer (`helio_light_api::SUN_SHADOW_MAPS`, Plugin_Lights#18): a level
/// without glass must not pay for them where rays shadow the sun.
#[test]
fn the_suns_shadow_maps_are_asked_for_only_after_a_frame_that_drew() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                // Room for the maps: a device without has no use for them.
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .unwrap();
        let mut pass = TransparentPass::new(&device, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(pass.surface_shadows(), SurfaceShadows::Maps);
        assert!(!pass.drew_layers, "nothing was drawn yet");
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let camera_data: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
        let ports = StandalonePorts::new(pass.ports());
        let context = helio_core::PrepareContext {
            device: &device,
            queue: &queue,
            frame_num: 0,
            camera: &camera,
            camera_data: &camera_data,
            camera_generation: 0,
            scene_signature: 0,
            ports: ports.read(),
            resize: false,
            width: 8,
            height: 8,
            display: [8, 8],
            delta_time: 0.0,
            time: 0.0,
            time_delta: 0.0,
            world_origin: Default::default(),
            owns_device: true,
            uploads: None,
        };
        for drew in [false, true, false] {
            pass.drew_layers = drew;
            let demanded = ports.demands(|demands| pass.declare_frame_demands(&context, demands));
            assert_eq!(demanded.contains(&"sun_shadow_maps"), drew);
        }
    });
}

/// The back-face passes write each glass back face's depth and interpolated
/// normal into a colour target: both layers, both windings, build on a device
/// (the entry points' outputs, the targets and the bindings agree).
#[test]
fn the_back_face_pipelines_build_with_their_normal_targets() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, _) = adapter.request_device(&Default::default()).await.unwrap();
        let mut pass = TransparentPass::new(&device, wgpu::TextureFormat::Rgba16Float)
            .with_settings(TransparencySettings {
                concave_glass: true,
                ..Default::default()
            });
        pass.request_back_face_pipelines(&device);
        for reversed in [false, true] {
            for second in [false, true] {
                let key = (reversed, second);
                if let Err(reason) = pass.back_pipelines.wait(&key).expect("asked for") {
                    panic!("back faces {key:?} do not build: {reason}");
                }
            }
        }
    });
}

/// Back faces are drawn for glass that has a volume. A pane, a bulb and a wine
/// glass modelled as a thin wall have none to find.
#[test]
fn only_a_glass_with_a_volume_is_a_body() {
    let glass = |weight, thickness| {
        let row = helio_mats::MaterialRow::zeroed().with_glass(helio_mats::MaterialGlass {
            weight,
            ior: 1.5,
            thickness,
            absorption: [0.0; 3],
        });
        let bytes = bytemuck::bytes_of(&row);
        (row_is_glass(bytes), row_is_glass_body(bytes))
    };
    assert_eq!(glass(0.9, 0.0), (true, false));
    assert_eq!(glass(0.9, 0.05), (true, true));
    assert_eq!(glass(0.0, 0.05), (false, false));
}

/// A scene without glass has no glass back faces: the graph declares none, the
/// pass makes none, and drops them when the glass goes.
#[test]
fn the_glass_back_faces_exist_only_while_asked_for() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, _) = adapter.request_device(&Default::default()).await.unwrap();
        for (concave_glass, layers) in [(false, 1), (true, 2)] {
            let mut pass = TransparentPass::new(&device, wgpu::TextureFormat::Rgba16Float)
                .with_settings(TransparencySettings {
                    concave_glass,
                    ..Default::default()
                });
            assert!(pass.glass_back.is_none(), "nothing before glass is seen");
            assert!(
                !pass.ports().iter().any(|p| p.column.contains("glass_back")),
                "the graph allocates no back faces"
            );
            pass.glass_back_for(&device, [64, 32]);
            let back = pass.glass_back.as_ref().expect("made");
            assert_eq!(back.size, [64, 32]);
            assert_eq!(back.layers.len(), layers);
            assert_eq!(back.depth.texture().depth_or_array_layers(), layers as u32);
            assert_eq!(back.normals.texture().format(), GLASS_NORMAL_FORMAT);
            pass.release_glass_back();
            assert!(pass.glass_back.is_none());
        }
    });
}
