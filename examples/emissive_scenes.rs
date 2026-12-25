//! Scenes lit only by emissive surfaces, for the meshes' render regression
//! cases (`regression/cases.toml`): what GI's gather makes of glowing panels
//! today (they light the scene only where a ray meets them) against the
//! reference path tracer.
//!
//! `HELIO_EMISSIVE_SCENE`:
//! - `tunnel` (default): a closed tunnel 60 m long lit by panels alone: six
//!   ceiling panels, four small bright ones on the walls (the flashes a
//!   gather's rays find now and then) and two textured signs (a stripe and a
//!   colour checker: their light is not their mean colour's).
//! - `box`: one ceiling panel in a closed room with a cube on its floor: the
//!   energy case (every bounce stays inside).
//!
//! Deterministic for a capture (`HELIO_CAPTURE`, a fixed step, nothing
//! animated, the rows written once): `HELIO_DEBUG_MODE=62` with
//! `HELIO_REFERENCE_MAX_DEPTH=12` is the path tracer's image of the same view.

use glam::{Mat4, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_core::texture_mips::{mip_chain, TexelKind};
use meshes_examples::v3_demo_common::{
    box_mesh, flush_scene_db, make_material, new_scene_db_with_gpu_mirror, scene_db_handle,
    spawn_material, spawn_mesh, spawn_object, SceneRays, SurfaceCapture,
};
use pulsar_scenedb::{Entity, SceneDb, World};
use std::sync::{Arc, RwLock};
use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

/// A textured sign's side in texels.
const SIGN_TEXELS: u32 = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scene {
    Tunnel,
    Box,
}

impl Scene {
    fn from_env() -> Self {
        match std::env::var("HELIO_EMISSIVE_SCENE").as_deref() {
            Ok("box") => Scene::Box,
            _ => Scene::Tunnel,
        }
    }

    /// The camera's eye and the point it looks at.
    fn view(self) -> (Vec3, Vec3) {
        match self {
            Scene::Tunnel => (Vec3::new(0.6, 1.6, 27.0), Vec3::new(-0.3, 1.2, 0.0)),
            Scene::Box => (Vec3::new(2.0, 1.7, 2.0), Vec3::new(-1.0, 0.6, -1.0)),
        }
    }
}

/// A sign's emission texture (sRGB): bright stripes, or a colour checker.
fn sign_texels(checker: bool) -> Vec<u8> {
    let mut texels = Vec::with_capacity((SIGN_TEXELS * SIGN_TEXELS * 4) as usize);
    for y in 0..SIGN_TEXELS {
        for x in 0..SIGN_TEXELS {
            let c = if checker {
                match ((x / 16) + 2 * (y / 16)) % 4 {
                    0 => [255, 40, 30],
                    1 => [30, 220, 60],
                    2 => [40, 80, 255],
                    _ => [250, 250, 240],
                }
            } else if (x / 8) % 2 == 0 {
                [255, 245, 220]
            } else {
                [12, 12, 12]
            };
            texels.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    texels
}

/// Registers a sign's texture with its full mip chain; its index in the
/// scene's textures.
fn upload_sign(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    store: &mut pulsar_scenedb::gpu::TextureStore,
    checker: bool,
) -> u32 {
    let chain = mip_chain(
        &sign_texels(checker),
        SIGN_TEXELS,
        SIGN_TEXELS,
        TexelKind::Colour,
    );
    let mips: Vec<&[u8]> = chain.iter().map(|level| level.texels.as_slice()).collect();
    store
        .register_mips(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("emissive sign"),
                size: wgpu::Extent3d {
                    width: SIGN_TEXELS,
                    height: SIGN_TEXELS,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            &mips,
        )
        .expect("register a sign's texture")
}

/// A box of half extents `half` centred at `centre`.
fn slab(world: &mut World, material: Entity, centre: Vec3, half: Vec3) {
    let mesh = spawn_mesh(world, box_mesh([0.0; 3], half.to_array()));
    let _ = spawn_object(
        world,
        mesh,
        material,
        Mat4::from_translation(centre),
        half.length(),
    );
}

/// A closed room of inner half extents `half` (floor at y 0), walls 0.2 m
/// thick.
fn room(world: &mut World, walls: Entity, floor: Entity, half: Vec3) {
    let t = 0.1;
    let y = half.y;
    slab(
        world,
        floor,
        Vec3::new(0.0, -t, 0.0),
        Vec3::new(half.x + 2.0 * t, t, half.z + 2.0 * t),
    );
    slab(
        world,
        walls,
        Vec3::new(0.0, 2.0 * y + t, 0.0),
        Vec3::new(half.x + 2.0 * t, t, half.z + 2.0 * t),
    );
    for side in [-1.0, 1.0] {
        slab(
            world,
            walls,
            Vec3::new(side * (half.x + t), y, 0.0),
            Vec3::new(t, y, half.z + 2.0 * t),
        );
        slab(
            world,
            walls,
            Vec3::new(0.0, y, side * (half.z + t)),
            Vec3::new(half.x, y, t),
        );
    }
}

/// A panel's material: emission `colour` times `strength`, its texture's
/// where it has one.
fn panel(world: &mut World, colour: [f32; 3], strength: f32, texture: Option<u32>) -> Entity {
    let mut material = make_material([0.05, 0.05, 0.05, 1.0], 0.6, 0.0, colour, strength);
    if let Some(texture) = texture {
        material.tex_emissive = texture;
    }
    spawn_material(world, material)
}

fn build_tunnel(world: &mut World, signs: [u32; 2]) {
    let walls = spawn_material(
        world,
        make_material([0.6, 0.58, 0.55, 1.0], 0.8, 0.0, [0.0; 3], 0.0),
    );
    let floor = spawn_material(
        world,
        make_material([0.4, 0.4, 0.42, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
    );
    room(world, walls, floor, Vec3::new(2.0, 1.5, 30.0));
    // Ceiling panels along it.
    let ceiling = panel(world, [1.0, 0.92, 0.8], 4.0, None);
    for z in [-25.0, -15.0, -5.0, 5.0, 15.0, 25.0] {
        slab(
            world,
            ceiling,
            Vec3::new(0.0, 2.98, z),
            Vec3::new(0.6, 0.02, 0.3),
        );
    }
    // Small bright panels low on the walls.
    for (k, z) in [-20.0f32, -8.0, 4.0, 18.0].into_iter().enumerate() {
        let colour = [
            [1.0, 0.3, 0.1],
            [0.2, 0.6, 1.0],
            [1.0, 1.0, 0.9],
            [0.3, 1.0, 0.4],
        ][k];
        let side = if k % 2 == 0 { -1.98 } else { 1.98 };
        let bright = panel(world, colour, 60.0, None);
        slab(
            world,
            bright,
            Vec3::new(side, 0.9, z),
            Vec3::new(0.02, 0.075, 0.075),
        );
    }
    // Two textured signs.
    for (k, (side, z)) in [(-1.98f32, -10.0f32), (1.98, 12.0)].into_iter().enumerate() {
        let sign = panel(world, [1.0, 1.0, 1.0], 6.0, Some(signs[k]));
        slab(
            world,
            sign,
            Vec3::new(side, 1.6, z),
            Vec3::new(0.02, 0.3, 0.75),
        );
    }
}

fn build_box(world: &mut World) {
    let walls = spawn_material(
        world,
        make_material([0.5, 0.5, 0.5, 1.0], 0.85, 0.0, [0.0; 3], 0.0),
    );
    let floor = spawn_material(
        world,
        make_material([0.45, 0.42, 0.4, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
    );
    room(world, walls, floor, Vec3::new(2.5, 1.5, 2.5));
    let light = panel(world, [1.0, 0.95, 0.88], 8.0, None);
    slab(
        world,
        light,
        Vec3::new(0.0, 2.98, 0.0),
        Vec3::new(0.5, 0.02, 0.5),
    );
    let cube = spawn_material(
        world,
        make_material([0.7, 0.35, 0.25, 1.0], 0.7, 0.0, [0.0; 3], 0.0),
    );
    slab(world, cube, Vec3::new(-0.8, 0.5, -0.6), Vec3::splat(0.5));
}

fn main() {
    env_logger::init();
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut App { state: None })
        .expect("run");
}

struct App {
    state: Option<AppState>,
}

struct AppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface_format: wgpu::TextureFormat,
    renderer: Renderer,
    scene_db: SceneDb,
    rays: SceneRays,
    capture: SurfaceCapture,
    scene: Scene,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let scene = Scene::from_env();
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Helio: emissive scenes")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280u32, 720u32)),
                )
                .expect("window"),
        );
        let capture = SurfaceCapture::from_env();
        let size = window.inner_size();
        let mut graphics = pollster::block_on(helio::HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            helio::HelioGraphicsConfig {
                vr_support: false,
                application_name: "Emissive scenes".into(),
                surface_usage: capture.usage(),
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let format = graphics.surface_config.format;
        let config = RendererConfig::new(size.width, size.height, format)
            .with_feature(helio_pass_gi::GiSettings::default().with_choices(|key| {
                std::env::var(format!("HELIO_GI_{}", key.to_ascii_uppercase())).ok()
            }))
            .with_feature(
                helio_light_api::DirectSettings::default().with_choices(|key| {
                    std::env::var(format!("HELIO_DIRECT_{}", key.to_ascii_uppercase())).ok()
                }),
            )
            .with_feature(helio_capture::reference_settings(
                helio_pass_reference::ReferenceSettings::default(),
            ));
        let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);
        let mut store = pulsar_scenedb::gpu::TextureStore::with_reserved_slots(
            4,
            helio_core::TEXTURE_TABLE_RESERVED_SLOTS,
        );
        let signs = [false, true].map(|checker| upload_sign(&device, &queue, &mut store, checker));
        let handle = scene_db_handle(&scene_db)
            .with_texture_store(Arc::new(RwLock::new(store)))
            .expect("the scene's textures");
        // The meshes', materials' and lights' features with GI: the panels'
        // light reaches the scene through GI's rays alone.
        let mut renderer = RendererBuilder::new(config, handle)
            .with_graph(helio_mesh_host::presets::with(
                helio_presets::Preset::Deferred,
                &helio_feature_api::FeatureSet::new().with(helio_pass_gi::GiFeature),
            ))
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        capture.configure(&mut renderer);
        let surface = graphics.surface;
        renderer.set_feature_live(helio::AmbientLight {
            color: [0.0; 3],
            intensity: 0.0,
        });
        renderer.set_clear_color([0.0, 0.0, 0.0, 1.0]);
        if let Some(mode) = std::env::var("HELIO_DEBUG_MODE")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            renderer.set_debug_mode(mode);
        }
        match scene {
            Scene::Tunnel => build_tunnel(&mut scene_db.world, signs),
            Scene::Box => build_box(&mut scene_db.world),
        }
        let rays = SceneRays::new(&device, &queue);
        self.state = Some(AppState {
            window,
            surface,
            device,
            queue,
            surface_format: format,
            renderer,
            scene_db,
            rays,
            capture,
            scene,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        ..
                    },
                ..
            } => event_loop.exit(),
            WindowEvent::Resized(s) if s.width > 0 && s.height > 0 => {
                state.surface.configure(
                    &state.device,
                    &wgpu::SurfaceConfiguration {
                        usage: state.capture.usage(),
                        format: state.surface_format,
                        width: s.width,
                        height: s.height,
                        present_mode: wgpu::PresentMode::Fifo,
                        alpha_mode: wgpu::CompositeAlphaMode::Auto,
                        view_formats: vec![],
                        desired_maximum_frame_latency: 2,
                        color_space: wgpu::SurfaceColorSpace::Auto,
                    },
                );
                state.renderer.set_render_size(s.width, s.height);
            }
            WindowEvent::RedrawRequested => {
                state.render();
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }
}

impl AppState {
    fn render(&mut self) {
        let size = self.window.inner_size();
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let (eye, at) = self.scene.view();
        let camera = Camera::perspective_look_at(
            eye,
            at,
            Vec3::Y,
            std::f32::consts::FRAC_PI_3,
            aspect,
            0.05,
            200.0,
        );
        flush_scene_db(&self.scene_db, &self.queue);
        self.rays
            .publish(&self.scene_db.world, &mut self.renderer, &camera);
        if let Err(e) = self
            .capture
            .render_window_frame(&mut self.renderer, &camera, &self.surface)
        {
            log::error!("Render error: {e:?}");
        }
    }
}
