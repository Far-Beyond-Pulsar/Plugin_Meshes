//! The meshes' per-renderer state (a `RenderHostPartRegistration` the root
//! submits): the
//! virtual-geometry host (builds, caches and streams the cluster assets of
//! static meshes with `virtual_geometry` set, and swaps their error-bounded
//! fallbacks in for their full classic geometry; its runtime feeds the VG
//! passes), the authored LOD selection, the skin cache
//! ([`crate::skin_cache`]: every drawer's and the ray-traced scene's skinned
//! vertices) and the ray-traced scene ([`crate::ray_scene`]).
//!
//! Each frame, after the scene's GPU mirror is flushed, the skin cache's
//! pass and the ray-traced scene's BLAS and TLAS builds are recorded into
//! one encoder, in that order (the deforming BLASes refit from the vertices
//! the pass wrote), and submitted before the frame renders.
//!
//! Its derivations run after the object joins and before the row joins, in
//! this order: which VG assets are ready, which instances are VG-active,
//! then the authored LOD selection (VG-active instances suppress it).

use std::sync::Arc;

use engine_backend::scene::SharedScene;
use engine_backend::subsystems::render::helio_renderer::RenderHostPart;
use helio_core::SceneDerivation;
use pulsar_scenedb::gpu::{BufferKey, GpuMirrorHandle};

use crate::authored_lod::{AuthoredLodKeys, AuthoredLodSelection};
use crate::vg_settings::{VirtualGeometryMode, VirtualGeometrySettings};
use crate::virtual_geometry_host::VirtualGeometryHost;

/// One renderer's meshes part.
pub struct MeshesHostPart {
    virtual_geometry: VirtualGeometryHost,
    /// Replaces the project's virtual-geometry settings (tests, tools).
    settings_override: Option<VirtualGeometrySettings>,
    /// The ray-traced scene, made on the first frame (the renderer's
    /// device says whether it has ray queries).
    ray_scene: RayScene,
    /// The skin cache, made with the renderer (its pipeline compiles then).
    skin_cache: Option<crate::skin_cache::SkinCache>,
}

enum RayScene {
    Pending,
    /// No hardware ray queries on the renderer's device.
    Unsupported,
    Ready(Box<crate::ray_scene::WorldRayScene>),
}

impl MeshesHostPart {
    pub fn new() -> Self {
        Self {
            virtual_geometry: VirtualGeometryHost::new(),
            settings_override: None,
            ray_scene: RayScene::Pending,
            skin_cache: None,
        }
    }

    /// The skin cache (after the renderer is built).
    pub fn skin_cache(&self) -> Option<&crate::skin_cache::SkinCache> {
        self.skin_cache.as_ref()
    }

    /// The ray-traced scene (after the first frame, with hardware ray
    /// queries).
    pub fn ray_scene(&self) -> Option<&crate::ray_scene::WorldRayScene> {
        match &self.ray_scene {
            RayScene::Ready(rays) => Some(rays),
            _ => None,
        }
    }

    /// How many mesh sections the ray-traced scene holds (`None` before the
    /// first frame or without hardware ray queries).
    pub fn ray_traced_sections(&self) -> Option<usize> {
        match &self.ray_scene {
            RayScene::Ready(rays) => Some(rays.instance_count()),
            _ => None,
        }
    }

    /// The virtual-geometry streaming runtime (readiness, settings).
    pub fn virtual_geometry_runtime(&self) -> &helio_vg_stream::VgRuntime {
        self.virtual_geometry.runtime()
    }

    /// Use `settings` instead of the project's `project.virtual_geometry`
    /// ones (`None` restores them); takes effect next frame.
    pub fn set_virtual_geometry_settings(&mut self, settings: Option<VirtualGeometrySettings>) {
        self.settings_override = settings;
    }
}

/// Use `settings` instead of the project's virtual-geometry settings on
/// `renderer`'s scene renderers, now and when it builds one (`None`
/// restores them). Tests and tools.
pub fn set_virtual_geometry_settings(
    renderer: &mut engine_backend::subsystems::render::helio_renderer::HelioRenderer,
    settings: Option<VirtualGeometrySettings>,
) {
    renderer.set_up_host_parts(
        "meshes.virtual_geometry_settings",
        Arc::new(move |part: &mut dyn RenderHostPart| {
            if let Some(part) = part.as_any_mut().downcast_mut::<MeshesHostPart>() {
                part.set_virtual_geometry_settings(settings);
            }
        }),
    );
}

/// `renderer`'s virtual-geometry streaming runtime, once it is built.
pub fn virtual_geometry_runtime(
    renderer: &engine_backend::subsystems::render::helio_renderer::HelioRenderer,
) -> Option<&helio_vg_stream::VgRuntime> {
    renderer
        .host_part::<MeshesHostPart>()
        .map(|part| part.virtual_geometry_runtime())
}

/// The project's `project.virtual_geometry` settings as the runtime's.
pub fn virtual_geometry_runtime_settings(
    settings: VirtualGeometrySettings,
) -> helio_vg_stream::VgRuntimeSettings {
    let settings = settings.sanitized();
    helio_vg_stream::VgRuntimeSettings {
        mode: match settings.mode {
            VirtualGeometryMode::Auto => helio_vg_format::VgMode::Auto,
            VirtualGeometryMode::ForceNonRtFallback => helio_vg_format::VgMode::ForceNonRtFallback,
            VirtualGeometryMode::ForceHwRaster => helio_vg_format::VgMode::ForceHwRaster,
            VirtualGeometryMode::Off => helio_vg_format::VgMode::Off,
        },
        tau_px: settings.tau_pixels,
        page_budget_mb: settings.page_budget_mb,
        max_visible_clusters: settings.max_visible_clusters,
        two_phase_occlusion: settings.two_phase_occlusion,
        tier3: settings.tier3,
        prefetch_factor: settings.prefetch_factor,
        tile_density_limit: settings.tile_density_limit,
        dense_sensitivity: settings.dense_sensitivity,
        ..helio_vg_stream::VgRuntimeSettings::default()
    }
}

impl RenderHostPart for MeshesHostPart {
    fn configure(&mut self, config: helio::RendererConfig) -> helio::RendererConfig {
        helio_pass_vg::with_virtual_geometry(config, self.virtual_geometry.runtime())
    }

    fn derivations(
        &mut self,
        device: &Arc<wgpu::Device>,
        mirror: &GpuMirrorHandle,
    ) -> Vec<Box<dyn SceneDerivation>> {
        let (owners, generations, hidden, transforms) = {
            let context = engine_backend::scene::object_join_context(false);
            (
                context.owners,
                context.generations,
                context.hidden,
                context.transforms,
            )
        };
        let skins = crate::skin_cache::SkinCache::new(device.clone());
        let skin_buffers = skins.derivation();
        self.skin_cache = Some(skins);
        vec![
            // The skin cache's buffers, for the drawers (updated before the
            // frame, in `publish_frame`).
            Box::new(skin_buffers),
            self.virtual_geometry.asset_ready_derivation(device),
            self.virtual_geometry.instances_derivation(device),
            Box::new(AuthoredLodSelection::new(
                device,
                AuthoredLodKeys {
                    owners,
                    generations,
                    hidden,
                    transforms,
                    level_handles: BufferKey::of("lod_component_levels::handles"),
                    levels: BufferKey::of("lod_component_levels"),
                    camera: helio_core::CAMERA_BUFFER_KEY,
                },
                Some(mirror.clone()),
                // Pulsar's derivations record into one encoder: they share
                // one staging pool.
                engine_backend::gpu::Uploads::new(device),
            )),
        ]
    }

    /// Build and stream the virtual-geometry assets the scene asks for,
    /// with the project's settings (or the override), and swap the meshes'
    /// fallbacks in or their full geometry back (a write, only on frames
    /// with a swap to make).
    fn prepare_frame(&mut self, scene: &SharedScene) {
        let settings = self
            .settings_override
            .unwrap_or_else(|| {
                VirtualGeometrySettings::from_config(engine_state::settings::global_config())
            })
            .sanitized();
        {
            let scene = scene.read();
            let Some(mirror) = scene.world.gpu_mirror() else {
                return;
            };
            self.virtual_geometry.sync(
                &scene.world,
                mirror,
                virtual_geometry_runtime_settings(settings),
                settings.fallback_relative_error,
            );
        }
        if self.virtual_geometry.has_swaps() {
            self.virtual_geometry.apply(&mut scene.write().world);
        }
    }

    /// The skin cache's pass for the posed skinned meshes, then the meshes'
    /// ray-traced scene (`crate::ray_scene`, on a device with hardware ray
    /// queries: what every ray stream's mesh tracer reads), refit from it.
    fn publish_frame(
        &mut self,
        scene: &SharedScene,
        renderer: &mut helio::Renderer,
        camera: Option<&helio::Camera>,
    ) {
        if matches!(self.ray_scene, RayScene::Pending) {
            self.ray_scene = match crate::ray_scene::WorldRayScene::new(
                renderer.device().clone(),
                renderer.queue().clone(),
            ) {
                Some(rays) => RayScene::Ready(Box::new(rays)),
                None => {
                    tracing::info!(
                        "Meshes: the renderer's device has no hardware ray queries; rays (GI) see no meshes"
                    );
                    RayScene::Unsupported
                }
            };
        }
        let Some(skins) = self.skin_cache.as_mut() else {
            return;
        };
        let device = renderer.device().clone();
        let queue = renderer.queue().clone();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Meshes: skin cache and ray-traced scene"),
        });
        let scene = scene.read();
        let settings = {
            use engine_backend::subsystems::render::helio_renderer::project_settings;
            helio_pass_mesh_rays::RayTracingSettings::from_settings(&project_settings::resolved(
                &helio_pass_mesh_rays::RAY_TRACING,
            ))
        };
        // Skinned only where the frame draws or traces them.
        let view = camera.map(|camera| crate::skin_cache::SkinView {
            eye: camera.eye,
            view_proj: camera.view_proj_in(camera.eye),
            rays: settings,
        });
        let skin_frame = skins.update(&scene.world, view.as_ref(), &queue, &mut encoder);
        let stats = renderer.frame_stats().clone();
        skins.report(&stats);
        let geometry = self.virtual_geometry.geometry_bytes();
        stats.add_named(helio_mesh_api::stats::VG_FALLBACK_BYTES, geometry.fallback);
        stats.add_named(helio_mesh_api::stats::VG_CLASSIC_BYTES, geometry.classic);
        if let RayScene::Ready(rays) = &mut self.ray_scene {
            rays.prepare(
                &scene.world,
                renderer.world_origin(),
                camera.map_or(renderer.world_origin(), |camera| camera.eye),
                settings,
                skins,
                &skin_frame,
                &mut encoder,
                &stats,
            );
        }
        queue.submit([encoder.finish()]);
        if let RayScene::Ready(rays) = &self.ray_scene {
            if let Some(scene_rays) = rays.scene_rays() {
                renderer
                    .set_scene_payload(&helio_frame_api::rays::SCENE_RAYS, Arc::new(scene_rays));
                renderer.set_scene_payload(&helio_mesh_api::RAY_PROGRAMS, rays.programs());
            }
            match rays.emitters() {
                Some(emitters) => {
                    renderer.set_scene_payload(&helio_mesh_api::RAY_EMITTERS, emitters)
                }
                None => renderer.clear_scene_payload(&helio_mesh_api::RAY_EMITTERS),
            }
        }
    }

    /// Authored meshes: the ground's certified planes say nothing about
    /// them, so a camera keeps its near plane while any is enabled.
    fn keeps_near_plane(&self, world: &pulsar_scenedb::World) -> bool {
        use pulsar_scene_model::attachments::ComponentOwner;
        world
            .query::<(&crate::StaticMeshComponent, &ComponentOwner)>()
            .any(|(_, (_, owner))| owner.is_enabled())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every project setting reaches the runtime settings the cull and raster
    /// passes read (`feature/vg`'s `cull_settings` copies `tau_px`,
    /// `prefetch_factor` and `tile_density_limit` into `VgCullDynamic`; the
    /// raster reads `dense_sensitivity` and `tier3`). Distinct non-default
    /// values, so a field mapped from the wrong source or left at its default
    /// fails here.
    #[test]
    fn project_settings_are_forwarded_into_the_runtime_settings() {
        let settings = VirtualGeometrySettings {
            mode: VirtualGeometryMode::ForceHwRaster,
            tau_pixels: 3.5,
            prefetch_factor: 4.5,
            tile_density_limit: 0.0,
            dense_sensitivity: 2.5,
            page_budget_mb: 777,
            max_visible_clusters: 123_456,
            two_phase_occlusion: false,
            tier3: true,
            ..VirtualGeometrySettings::default()
        };
        let runtime = virtual_geometry_runtime_settings(settings);
        assert_eq!(runtime.mode, helio_vg_format::VgMode::ForceHwRaster);
        assert_eq!(runtime.tau_px, 3.5);
        assert_eq!(runtime.prefetch_factor, 4.5);
        assert_eq!(
            runtime.tile_density_limit, 0.0,
            "0 (valve off) is forwarded"
        );
        assert_eq!(runtime.dense_sensitivity, 2.5);
        assert_eq!(runtime.page_budget_mb, 777);
        assert_eq!(runtime.max_visible_clusters, 123_456);
        assert!(!runtime.two_phase_occlusion);
        assert!(runtime.tier3);
    }

    #[test]
    fn out_of_range_settings_are_clamped_before_they_are_forwarded() {
        let runtime = virtual_geometry_runtime_settings(VirtualGeometrySettings {
            prefetch_factor: 1000.0,
            tile_density_limit: -4.0,
            dense_sensitivity: 0.0,
            ..VirtualGeometrySettings::default()
        });
        assert_eq!(
            runtime.prefetch_factor,
            VirtualGeometrySettings::PREFETCH_FACTOR_RANGE.1
        );
        assert_eq!(runtime.tile_density_limit, 0.0);
        assert_eq!(
            runtime.dense_sensitivity,
            VirtualGeometrySettings::DENSE_SENSITIVITY_RANGE.0
        );
    }
}
