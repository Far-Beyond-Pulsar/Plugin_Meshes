//! What this crate's tests over the whole graph share: a device, a renderer of the deferred
//! preset over scene rows a test makes, and its image.
#![allow(
    dead_code,
    reason = "each test binary uses a part of the shared helpers"
)]
use std::sync::Arc;

use helio::{
    required_experimental_features_with, required_wgpu_features_with, required_wgpu_limits,
    RendererBuilder, RendererConfig,
};
use helio_vg_stream::VgRuntime;
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};

pub fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    device_with(true)
}

/// [`device`], with the ray queries lights are shadowed by where it has them, or without: then
/// they are shadowed from the atlas.
pub fn device_with(rays: bool) -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: required_wgpu_features_with(adapter.features(), rays),
                required_limits: required_wgpu_limits(adapter.limits()),
                experimental_features: required_experimental_features_with(
                    adapter.features(),
                    rays,
                ),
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

pub fn build(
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
pub fn build_with(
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

pub fn target(device: &wgpu::Device) -> wgpu::TextureView {
    target_texture(device).create_view(&Default::default())
}

pub fn target_texture(device: &wgpu::Device) -> wgpu::Texture {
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

/// Virtual-geometry instances and their object rows.
pub struct Rows {
    pub instances: wgpu::Buffer,
    pub objects: wgpu::Buffer,
    /// The pose table, where some are skinned.
    pub poses: Option<wgpu::Buffer>,
}

/// The scene's rows, as the meshes' host derives them.
pub struct SceneRows(pub Rows);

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
        let mut buffers = vec![
            (
                helio_mesh_api::VG_INSTANCE_ROWS.key(),
                handle(&self.0.instances, 16),
            ),
            (
                helio_mesh_api::STATIC_OBJECTS.key(),
                handle(&self.0.objects, 240),
            ),
        ];
        buffers.extend(
            self.0
                .poses
                .as_ref()
                .map(|poses| (helio_mesh_api::SKIN_POSES.key(), handle(poses, 16))),
        );
        helio_core::SceneDerivationOutput {
            buffers,
            ..Default::default()
        }
    }
}

/// The rows that virtualise objects, as the meshes' host derives them.
pub struct Virtualised {
    pub instances: wgpu::Buffer,
    /// By object row: [`helio_mesh_api::REPRESENTATION_SUPPRESSED`] where clusters draw it.
    pub suppressed: wgpu::Buffer,
}

/// Which objects the editor has selected: each row is its own object's.
pub struct Selection {
    pub owners: wgpu::Buffer,
    pub selected: wgpu::Buffer,
}

impl helio_core::SceneDerivation for Selection {
    fn name(&self) -> &'static str {
        "TestSelection"
    }

    fn derive(
        &mut self,
        _ctx: &helio_core::SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> helio_core::SceneDerivationOutput {
        let handle = |buffer: &wgpu::Buffer| helio_core::BufferHandle {
            buffer: buffer.clone(),
            epoch: 1,
            row_bytes: 4,
            content_generation: 1,
        };
        helio_core::SceneDerivationOutput {
            buffers: vec![
                (
                    helio_mesh_api::STATIC_OBJECT_OWNERS.key(),
                    handle(&self.owners),
                ),
                (
                    helio_frame_api::selection::OBJECT_SELECTED.key(),
                    handle(&self.selected),
                ),
            ],
            ..Default::default()
        }
    }
}

impl helio_core::SceneDerivation for Virtualised {
    fn name(&self) -> &'static str {
        "TestVirtualised"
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
                    handle(&self.instances, 16),
                ),
                (
                    helio_mesh_api::CLASSIC_SUPPRESSED.key(),
                    handle(&self.suppressed, 4),
                ),
            ],
            ..Default::default()
        }
    }
}

pub fn read_image(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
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
