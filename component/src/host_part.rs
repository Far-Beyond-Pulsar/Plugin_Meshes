//! The meshes' per-renderer state (a `RenderHostPartRegistration` the root
//! submits): the
//! virtual-geometry host (builds, caches and streams the cluster assets of
//! static meshes with `virtual_geometry` set, and swaps their error-bounded
//! fallbacks in for their full classic geometry; its runtime feeds the VG
//! passes), the impostor host ([`crate::impostor_host`]: atlases of the
//! static meshes with `impostor` set), the authored LOD selection, the skin
//! cache
//! ([`crate::skin_cache`]: every drawer's and the ray-traced scene's skinned
//! vertices) and the ray-traced scene ([`crate::ray_scene`]).
//!
//! Each frame, after the scene's GPU mirror is flushed, the skin cache's
//! pass and the ray-traced scene's BLAS and TLAS builds are recorded into
//! one encoder, in that order (the deforming BLASes refit from the vertices
//! the pass wrote), and submitted with the frame's own work, ahead of it.
//! The TLAS, which costs a crowd a walk over everyone, is recorded on another
//! thread while the frame records.
//!
//! Its derivations run after the object joins and before the row joins, in
//! this order: which VG assets are ready, which instances are VG-active,
//! then the authored LOD selection (VG-active instances suppress it).

use std::sync::{Arc, Mutex, MutexGuard};

use engine_backend::scene::SharedScene;
use engine_backend::scene::lock::SceneLockExt as _;
use engine_backend::subsystems::render::helio_renderer::RenderHostPart;
use helio_core::SceneDerivation;
use helio_pass_mesh_rays::RayTracingSettings;
use pulsar_scenedb::gpu::GpuMirrorHandle;

use crate::authored_lod::{AuthoredLodKeys, AuthoredLodSelection};
use crate::impostor_host::ImpostorHost;
use crate::instanced_mesh_host::InstancedMeshHost;
use crate::owned_geometry_host::OwnedGeometryHost;
use crate::plant_objects_host::PlantObjectsHost;
use crate::ray_scene::WorldRayScene;
use crate::skin_cache::SkinView;
use crate::vg_settings::{VirtualGeometryMode, VirtualGeometrySettings};
use crate::virtual_geometry_host::VirtualGeometryHost;

/// The project's impostor settings.
fn impostor_settings() -> helio_pass_impostor::ImpostorSettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    helio_pass_impostor::ImpostorSettings::from_settings(&project_settings::resolved(
        &helio_pass_impostor::IMPOSTORS,
    ))
}

/// The project's `virtual_geometry` settings.
fn vg_settings() -> VirtualGeometrySettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    VirtualGeometrySettings::from_settings(&project_settings::resolved(
        &crate::vg_settings::VIRTUAL_GEOMETRY,
    ))
}

/// The project's `clade` settings (near composed plants).
fn clade_settings() -> crate::clade_settings::CladeSettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    crate::clade_settings::CladeSettings::from_settings(&project_settings::resolved(
        &crate::clade_settings::CLADE,
    ))
}

/// The project's transparency settings (refraction, rough glass blur), a
/// graph setting the transparent drawers read when the graph builds.
fn transparency_settings() -> helio_pass_transparent::TransparencySettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    helio_pass_transparent::TransparencySettings::from_settings(&project_settings::resolved(
        &helio_pass_transparent::TRANSPARENCY,
    ))
}

/// One renderer's meshes part.
pub struct MeshesHostPart {
    virtual_geometry: VirtualGeometryHost,
    /// Says in the editor's tasks how many meshes are still loading.
    #[cfg(feature = "prepare")]
    loading: crate::loading_status::LoadingStatus,
    impostors: ImpostorHost,
    /// The geometry of owners without mesh objects (stored foliage), held resident for them.
    owned_geometry: OwnedGeometryHost,
    /// The meshes placed from instance files.
    instanced: InstancedMeshHost,
    /// The mesh objects drawn as composed plants.
    plants: PlantObjectsHost,
    /// Replaces the project's virtual-geometry settings (tests, tools).
    settings_override: Option<VirtualGeometrySettings>,
    /// The share of the display's resolution the renderer's frames have, as it was last seen:
    /// what the Clade sizes are converted by.
    render_scale: f32,
    /// Where the camera was at the last published frame (world space).
    eye: glam::DVec3,
    /// Pixels across that a sphere of 1 m radius is 1 m from that camera.
    pixels: Option<f32>,
    /// What the Problems panel says about the settings.
    findings: crate::settings_findings::SettingsFindings,
    /// Virtual geometry's loaded detail beside its limit.
    detail: crate::detail_memory::DetailMemory,
    /// What the Problems panel says about LOD levels that cannot be drawn.
    lod_findings: crate::lod_findings::LodFindings,
    /// The ray-traced scene, made on the first frame (the renderer's
    /// device says whether it has ray queries).
    ray_scene: RayScene,
    /// What the meshes still loading will upload, told to the pools.
    expected_geometry: crate::expected_geometry::ExpectedGeometry,
    /// The skin cache, made with the renderer (its pipeline compiles then).
    skin_cache: Option<crate::skin_cache::SkinCache>,
    /// Microseconds the last frame's impostor sync and virtual-geometry sync
    /// took, reported with the frame's statistics.
    sync_micros: [u64; 2],
    /// A frame between [`RenderHostPart::publish_frame`] and
    /// [`RenderHostPart::finish_publishing`].
    publishing: Option<Publishing>,
}

/// What `publish_frame` recorded so far (skinning, bottom levels), and what
/// the ray-traced scene took of it.
struct Publishing {
    encoder: wgpu::CommandEncoder,
    ray_time: std::time::Duration,
}

enum RayScene {
    Pending,
    /// No hardware ray queries on the renderer's device.
    Unsupported,
    /// Another thread has it from the end of publishing until the frame is
    /// submitted ([`helio::Renderer::record_with_frame`]).
    Ready(Arc<Mutex<WorldRayScene>>),
}

impl RayScene {
    fn get(&self) -> Option<MutexGuard<'_, WorldRayScene>> {
        match self {
            Self::Ready(rays) => Some(rays.lock().expect("the ray-traced scene")),
            _ => None,
        }
    }
}

impl MeshesHostPart {
    pub fn new() -> Self {
        Self {
            virtual_geometry: VirtualGeometryHost::new(),
            #[cfg(feature = "prepare")]
            loading: Default::default(),
            impostors: ImpostorHost::new(),
            owned_geometry: OwnedGeometryHost::new(),
            instanced: InstancedMeshHost::new(),
            plants: Default::default(),
            settings_override: None,
            render_scale: 1.0,
            eye: glam::DVec3::ZERO,
            pixels: None,
            findings: Default::default(),
            detail: Default::default(),
            lod_findings: Default::default(),
            ray_scene: RayScene::Pending,
            expected_geometry: Default::default(),
            skin_cache: None,
            sync_micros: [0; 2],
            publishing: None,
        }
    }

    /// The skin cache (after the renderer is built).
    pub fn skin_cache(&self) -> Option<&crate::skin_cache::SkinCache> {
        self.skin_cache.as_ref()
    }

    /// The ray-traced scene (after the first frame, with hardware ray
    /// queries).
    pub fn ray_scene(&self) -> Option<MutexGuard<'_, WorldRayScene>> {
        self.ray_scene.get()
    }

    /// How many mesh sections the ray-traced scene holds (`None` before the
    /// first frame or without hardware ray queries).
    pub fn ray_traced_sections(&self) -> Option<usize> {
        self.ray_scene.get().map(|rays| rays.instance_count())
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

impl Default for MeshesHostPart {
    fn default() -> Self {
        Self::new()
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

/// How many of `renderer`'s mesh objects draw as composed plants (`clade.mesh_objects`). Tests
/// and tools.
pub fn mesh_plants_named(
    renderer: &engine_backend::subsystems::render::helio_renderer::HelioRenderer,
) -> usize {
    renderer
        .host_part::<MeshesHostPart>()
        .map_or(0, |part| part.plants.table().named())
}

/// `renderer`'s impostor atlases, once it is built.
pub fn impostor_runtime(
    renderer: &engine_backend::subsystems::render::helio_renderer::HelioRenderer,
) -> Option<&helio_pass_impostor::ImpostorRuntime> {
    renderer
        .host_part::<MeshesHostPart>()
        .map(|part| part.impostors.runtime())
}

/// The project's `project.virtual_geometry` settings as the runtime's. `clade`: Clade is on
/// (`clade.enabled`), which keeps the machinery running for its plants when the project's
/// mode is off; the ordinary meshes then stay classic ([`helio_vg_stream::VgRuntimeSettings::meshes`]).
pub fn virtual_geometry_runtime_settings(
    settings: VirtualGeometrySettings,
    clade: bool,
) -> helio_vg_stream::VgRuntimeSettings {
    let settings = settings.sanitized();
    let (mode, meshes) = match settings.mode {
        VirtualGeometryMode::Auto => (helio_vg_format::VgMode::Auto, true),
        VirtualGeometryMode::ForceHwRaster => (helio_vg_format::VgMode::ForceHwRaster, true),
        VirtualGeometryMode::Off if clade => (helio_vg_format::VgMode::Auto, false),
        VirtualGeometryMode::Off => (helio_vg_format::VgMode::Off, false),
    };
    helio_vg_stream::VgRuntimeSettings {
        mode,
        meshes,
        tau_px: settings.tau_pixels,
        page_budget_mb: settings.page_budget_mb,
        page_uploads: settings.page_uploads,
        coarsest_tau_px: settings.coarser_when_full.then_some(settings.coarser_limit),
        max_visible_clusters: settings.max_visible_clusters,
        two_phase_occlusion: settings.two_phase_occlusion,
        fit_surface_bins: settings.fit_cut_outs,
        crowded_error: settings.plant_detail,
        ask_in_view: settings.ask_in_view.then_some(settings.ask_margin / 100.0),
        sw_edge_px: settings.compute_edge,
        sw_edge_masked_px: settings.compute_edge_leaves,
        prefetch_factor: settings.prefetch_factor,
        level_hysteresis: settings.level_hysteresis,
        level_fade_band: settings.level_fade_band,
        ..helio_vg_stream::VgRuntimeSettings::default()
    }
}

fn ray_settings() -> RayTracingSettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    RayTracingSettings::from_settings(&project_settings::resolved(
        &helio_pass_mesh_rays::RAY_TRACING,
    ))
}

/// Skinned meshes are skinned only where the frame draws or traces them.
fn skin_view(camera: Option<&helio::Camera>, rays: RayTracingSettings) -> Option<SkinView> {
    camera.map(|camera| SkinView {
        eye: camera.eye,
        view_proj: camera.view_proj_in(camera.eye),
        rays,
    })
}

impl RenderHostPart for MeshesHostPart {
    fn configure(&mut self, config: helio::RendererConfig) -> helio::RendererConfig {
        self.render_scale = config.render_scale;
        let config = helio_pass_vg::with_virtual_geometry(config, self.virtual_geometry.runtime());
        let mut config = helio_pass_impostor::with_impostors(
            config,
            self.impostors.runtime(),
            impostor_settings(),
        );
        config.features.insert(transparency_settings());
        config.features.insert(self.owned_geometry.link());
        config.features.insert(self.instanced.link());
        config.features.insert(self.plants.link());
        config
    }

    fn pipeline_installed(&mut self) {
        self.virtual_geometry.runtime().graph_installed();
    }

    fn derivations(
        &mut self,
        device: &Arc<wgpu::Device>,
        mirror: &GpuMirrorHandle,
    ) -> Vec<Box<dyn SceneDerivation>> {
        crate::geometry_memory::track(mirror);
        let skins = crate::skin_cache::SkinCache::new(device.clone());
        let skin_buffers = skins.derivation();
        self.skin_cache = Some(skins);
        let lod = AuthoredLodSelection::new(
            device,
            AuthoredLodKeys::standard(),
            Some(mirror.clone()),
            // Pulsar's derivations record into one encoder: they share
            // one staging pool.
            engine_backend::gpu::Uploads::new(device),
        );
        self.lod_findings.watch(lod.levels());
        vec![
            // The skin cache's buffers, for the drawers (updated before the
            // frame, in `publish_frame`).
            Box::new(skin_buffers),
            self.virtual_geometry.asset_ready_derivation(device),
            self.impostors.ready_derivation(device),
            self.impostors.mean_derivation(device),
            self.owned_geometry.derivation(device),
            self.instanced.derivation(device),
            {
                let mut instances = self.virtual_geometry.instances_derivation(device);
                instances.set_plants(self.plants.table());
                instances
            },
            Box::new(lod),
        ]
    }

    /// Build and stream the virtual-geometry assets the scene asks for,
    /// with the project's settings (or the override), and swap the meshes'
    /// fallbacks in or their full geometry back (a write, only on frames
    /// with a swap to make).
    fn prepare_frame(&mut self, scene: &SharedScene) {
        let settings = self
            .settings_override
            .unwrap_or_else(vg_settings)
            .sanitized();
        let clade = clade_settings().at_scale(self.render_scale);
        self.owned_geometry
            .link()
            .set_clade_geometry_shadows(clade.geometry_shadows);
        let mirror = {
            let scene = {
                profiling::profile_scope!("meshes: scene read lock");
                scene.read_traced()
            };
            let Some(mirror) = scene.world.gpu_mirror() else {
                return;
            };
            let live = {
                profiling::profile_scope!("meshes: impostor settings");
                impostor_settings()
            };
            self.impostors
                .runtime()
                .set_drawn_leaf_normals(live.drawn_leaf_normals);
            self.impostors.runtime().set_cast_shadows(live.cast_shadows);
            self.impostors.runtime().set_count_pixels(live.count_pixels);
            self.impostors
                .runtime()
                .set_upload_budget(live.atlas_upload_bytes);
            self.impostors
                .runtime()
                .set_traced_rate(live.traced_shadow_block);
            self.impostors.set_bake_settings(live.bake);
            self.impostors.set_mip_bias(live.march.mip_bias);
            self.findings.update(
                &live,
                clade.enabled,
                self.owned_geometry.wants_plants(),
                self.virtual_geometry.runtime().foliage_cull_fell_back(),
            );
            self.expected_geometry.update(&scene.world, mirror.store());
            {
                profiling::profile_scope!("lod.findings");
                self.lod_findings.update(&scene.world);
            }
            {
                profiling::profile_scope!("impostors.sync");
                let started = std::time::Instant::now();
                self.impostors.sync(&scene.world);
                self.sync_micros[0] = started.elapsed().as_micros() as u64;
            }
            {
                profiling::profile_scope!("virtual_geometry.sync");
                let started = std::time::Instant::now();
                self.virtual_geometry.sync(
                    &scene.world,
                    mirror,
                    helio_vg_stream::VgRuntimeSettings {
                        foliage_cull: clade.cull,
                        ..virtual_geometry_runtime_settings(settings, clade.enabled)
                    },
                    crate::copy_budget::CopySettings {
                        automatic_extra: self.detail.copy_extra(),
                        ..settings.copies()
                    },
                );
                self.sync_micros[1] = started.elapsed().as_micros() as u64;
            }
            mirror.clone()
        };
        {
            profiling::profile_scope!("owned_geometry.sync");
            self.owned_geometry
                .sync(scene, &mirror, self.virtual_geometry.runtime(), clade);
        }
        {
            profiling::profile_scope!("plant_objects.sync");
            // Half of what one cluster bin of the run holds, as for stored plants: the rest is
            // left for detail, so the cut can always come back under it.
            let capacity =
                helio_pass_vg::run_cluster_capacity(&self.virtual_geometry.runtime().settings());
            self.plants.sync(
                scene,
                clade.enabled && clade.mesh_objects,
                &self.owned_geometry,
                capacity / 2,
                self.eye,
            );
        }
        {
            profiling::profile_scope!("instanced_meshes.sync");
            self.instanced.sync(
                scene,
                &self.owned_geometry,
                self.virtual_geometry.runtime(),
                self.pixels,
            );
        }
        if let Some(mut rays) = self.ray_scene.get() {
            profiling::profile_scope!("ray_scene.stream");
            rays.stream(&mirror);
        }
        if self.virtual_geometry.has_swaps() {
            profiling::profile_scope!("virtual_geometry.apply");
            let mut store = {
                profiling::profile_scope!("virtual_geometry.apply: scene write lock");
                scene.write_traced()
            };
            // The budget keeps the write lock short; what is left is applied
            // on the next frames (`has_swaps` stays true).
            let budget = match settings.swap_budget_ms {
                0 => std::time::Duration::MAX,
                ms => std::time::Duration::from_millis(u64::from(ms)),
            };
            self.virtual_geometry.apply(&mut store.world, budget);
        }
    }

    /// With a crowd: the scene's flush sends where they are meanwhile.
    fn looks(&self) -> bool {
        let skins = self.skin_cache.as_ref();
        skins.is_some_and(|skins| skins.holds_crowd())
    }

    /// Where the skinned meshes are and which of them the frame wants.
    fn look(&mut self, world: &pulsar_scenedb::World, camera: Option<&helio::Camera>) {
        profiling::profile_scope!("skin_cache.look");
        let clusters = self.virtual_geometry.draws();
        if let Some(skins) = &mut self.skin_cache {
            skins.set_clusters(clusters);
            skins.look(world, skin_view(camera, ray_settings()).as_ref());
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
        self.render_scale = renderer.render_scale();
        if let Some(camera) = camera {
            self.eye = camera.eye;
            // An orthographic view shows a piece as wide at any distance.
            self.pixels = Some(if camera.proj.w_axis.w != 0.0 {
                f32::INFINITY
            } else {
                camera.proj.y_axis.y.abs() * renderer.output_height() as f32
            });
        }
        if self.instanced.takes_rebuild() | self.plants.takes_rebuild() {
            renderer.request_graph_rebuild();
        }
        if matches!(self.ray_scene, RayScene::Pending) {
            self.ray_scene = match WorldRayScene::new(
                renderer.device().clone(),
                renderer.queue().clone(),
                self.impostors.plant_cards(),
            ) {
                Some(rays) => RayScene::Ready(Arc::new(Mutex::new(rays))),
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
        let scene = {
            profiling::profile_scope!("meshes publish: scene read lock");
            scene.read_traced()
        };
        let settings = ray_settings();
        let skin_frame = {
            profiling::profile_scope!("skin_cache.update");
            if !skins.has_looked() {
                skins.set_clusters(self.virtual_geometry.draws());
                skins.look(&scene.world, skin_view(camera, settings).as_ref());
            }
            skins.skin(&scene.world, &queue, &mut encoder)
        };
        let mut ray_time = std::time::Duration::ZERO;
        if let Some(mut rays) = self.ray_scene.get() {
            profiling::profile_scope!("ray_scene.prepare");
            let started = std::time::Instant::now();
            rays.set_instance_sets(self.instanced.ray_sets());
            rays.set_opaque_glass_shadows(transparency_settings().opaque_shadows);
            rays.prepare(
                &scene.world,
                renderer.world_origin(),
                camera.map_or(renderer.world_origin(), |camera| camera.eye),
                settings,
                skins,
                &skin_frame,
                &mut encoder,
            );
            ray_time = started.elapsed();
        }
        self.publishing = Some(Publishing { encoder, ray_time });
    }

    fn finish_publishing(&mut self, renderer: &mut helio::Renderer) {
        let Some(Publishing {
            mut encoder,
            mut ray_time,
        }) = self.publishing.take()
        else {
            return;
        };
        let stats = renderer.frame_stats().clone();
        if let Some(skins) = &self.skin_cache {
            skins.report(&stats);
        }
        self.impostors.report(&stats);
        self.instanced.report(&stats);
        // Loads finish on their own threads: a still viewport draws until
        // they are taken in.
        self.impostors
            .runtime()
            .set_host_pending(self.impostors.pending());
        self.virtual_geometry.runtime().set_host_pending(
            self.virtual_geometry.pending()
                || self.owned_geometry.pending()
                || self.instanced.pending(),
        );
        #[cfg(feature = "prepare")]
        self.loading.follow(
            self.virtual_geometry.loading_meshes(),
            std::time::Instant::now(),
        );
        self.detail
            .update(self.virtual_geometry.runtime(), renderer.device(), &stats);
        let geometry = self.virtual_geometry.geometry_bytes();
        stats.add_named(helio_mesh_api::stats::VG_FALLBACK_BYTES, geometry.fallback);
        stats.add_named(helio_mesh_api::stats::VG_CLASSIC_BYTES, geometry.classic);
        let copies = self.virtual_geometry.copy_memory();
        stats.add_named(helio_mesh_api::stats::VG_COPIES_FLOOR_BYTES, copies.floor);
        stats.add_named(helio_mesh_api::stats::VG_COPIES_EXTRA_BYTES, copies.extra);
        stats.add_named(helio_mesh_api::stats::VG_COPIES_LIMIT_BYTES, copies.limit);
        stats.add_named(
            helio_mesh_api::stats::VG_COPIES_COARSER,
            u64::from(copies.coarser),
        );
        stats.add_named(
            helio_mesh_api::stats::CPU_IMPOSTORS_SYNC_US,
            self.sync_micros[0],
        );
        stats.add_named(
            helio_mesh_api::stats::CPU_VIRTUAL_GEOMETRY_SYNC_US,
            self.sync_micros[1],
        );
        let mut record = move |rays: &mut WorldRayScene, encoder: &mut wgpu::CommandEncoder| {
            profiling::profile_scope!("ray_scene.record");
            let started = std::time::Instant::now();
            rays.record(encoder, &stats);
            ray_time += started.elapsed();
            stats.add_named(
                helio_mesh_api::stats::CPU_RAY_SCENE_PREPARE_US,
                ray_time.as_micros() as u64,
            );
        };
        let mut recorded = true;
        if let Some(mut rays) = self.ray_scene.get() {
            recorded = !rays.upload();
            if recorded {
                record(&mut rays, &mut encoder);
            }
            if let Some(scene_rays) = rays.scene_rays() {
                renderer
                    .set_scene_payload(&helio_frame_api::rays::SCENE_RAYS, Arc::new(scene_rays));
                renderer.set_scene_payload(&helio_mesh_api::RAY_PROGRAMS, rays.programs());
                renderer.set_scene_payload(
                    &helio_mesh_api::RAY_GROUND_ROWS,
                    Arc::new(rays.ground_rows()),
                );
                renderer
                    .set_scene_payload(&helio_mesh_api::RAY_GROUND_CHANGES, rays.ground_changes());
                // In display pixels: never fewer than the rendered ones a ray's footprint counts in.
                renderer.set_scene_payload(
                    &helio_mesh_api::RAY_DRAWN_ERROR,
                    Arc::new(self.virtual_geometry.runtime().drawn_tau_px()),
                );
            }
            match rays.emitters() {
                Some(emitters) => {
                    renderer.set_scene_payload(&helio_mesh_api::RAY_EMITTERS, emitters)
                }
                None => renderer.clear_scene_payload(&helio_mesh_api::RAY_EMITTERS),
            }
        }
        let rays = match &self.ray_scene {
            RayScene::Ready(rays) if !recorded => Some(rays.clone()),
            _ => None,
        };
        // Finished there too: the acceleration structures' builds are encoded
        // then.
        renderer.record_with_frame(move || {
            if let Some(rays) = rays {
                let mut rays = rays.lock().expect("the ray-traced scene");
                record(&mut rays, &mut encoder);
            }
            encoder
        });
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
    /// passes read (`feature/vg`'s `cull_settings` copies them into `VgCullDynamic`).
    /// Distinct non-default values, so a field mapped from the wrong source or left at its default
    /// fails here.
    #[test]
    fn project_settings_are_forwarded_into_the_runtime_settings() {
        let settings = VirtualGeometrySettings {
            mode: VirtualGeometryMode::ForceHwRaster,
            tau_pixels: 3.5,
            prefetch_factor: 4.5,
            level_hysteresis: 0.75,
            level_fade_band: 0.3,
            page_budget_mb: 777,
            page_uploads: 33,
            coarser_when_full: true,
            coarser_limit: 9.0,
            max_visible_clusters: 123_456,
            two_phase_occlusion: false,
            fit_cut_outs: false,
            plant_detail: 0.5,
            ask_in_view: true,
            ask_margin: 25.0,
            compute_edge: 7.0,
            compute_edge_leaves: 9.0,
            ..VirtualGeometrySettings::default()
        };
        let runtime = virtual_geometry_runtime_settings(settings, false);
        assert_eq!(runtime.mode, helio_vg_format::VgMode::ForceHwRaster);
        assert_eq!(runtime.tau_px, 3.5);
        assert_eq!(runtime.prefetch_factor, 4.5);
        assert_eq!(runtime.level_hysteresis, 0.75);
        assert_eq!(runtime.level_fade_band, 0.3);
        assert_eq!((runtime.page_budget_mb, runtime.page_uploads), (777, 33));
        assert_eq!(runtime.coarsest_tau_px, Some(9.0));
        let off = VirtualGeometrySettings {
            coarser_when_full: false,
            ..settings
        };
        assert_eq!(
            virtual_geometry_runtime_settings(off, false).coarsest_tau_px,
            None
        );
        assert_eq!(runtime.max_visible_clusters, 123_456);
        assert!(!runtime.two_phase_occlusion);
        assert!(!runtime.fit_surface_bins);
        assert_eq!(
            (
                runtime.crowded_error,
                runtime.sw_edge_px,
                runtime.sw_edge_masked_px
            ),
            (0.5, 7.0, 9.0)
        );
        assert_eq!(runtime.ask_in_view, Some(0.25));
        assert_eq!(
            virtual_geometry_runtime_settings(VirtualGeometrySettings::default(), false)
                .ask_in_view,
            None
        );
    }

    /// Clade has its own switch (the user's decision, 2026-12-10): with the project's mode off and
    /// Clade on, the machinery runs (mode `Auto`) for the Clades, but the ordinary meshes
    /// stay classic (`meshes` false: their instances off, the renderer's decision for them no). With
    /// Clade off and the mode off nothing runs; with the mode on, Clade changes nothing.
    #[test]
    fn clade_runs_the_machinery_with_the_mode_off_and_leaves_the_meshes_classic() {
        let off = VirtualGeometrySettings {
            mode: VirtualGeometryMode::Off,
            ..VirtualGeometrySettings::default()
        };
        let clade_only = virtual_geometry_runtime_settings(off, true);
        assert_eq!(clade_only.mode, helio_vg_format::VgMode::Auto);
        assert!(!clade_only.meshes);
        let nothing = virtual_geometry_runtime_settings(off, false);
        assert_eq!(nothing.mode, helio_vg_format::VgMode::Off);
        assert!(!nothing.meshes);
        let on = VirtualGeometrySettings {
            mode: VirtualGeometryMode::Auto,
            ..VirtualGeometrySettings::default()
        };
        for clade in [false, true] {
            let both = virtual_geometry_runtime_settings(on, clade);
            assert_eq!(both.mode, helio_vg_format::VgMode::Auto);
            assert!(both.meshes);
        }
        let runtime = helio_vg_stream::VgRuntime::new(clade_only);
        assert_eq!(
            runtime.renderer_decision(),
            Some(false),
            "ordinary meshes keep their classic geometry"
        );
    }

    #[test]
    fn out_of_range_settings_are_clamped_before_they_are_forwarded() {
        let runtime = virtual_geometry_runtime_settings(
            VirtualGeometrySettings {
                prefetch_factor: 1000.0,
                ..VirtualGeometrySettings::default()
            },
            false,
        );
        assert_eq!(runtime.prefetch_factor, 8.0);
    }
}
