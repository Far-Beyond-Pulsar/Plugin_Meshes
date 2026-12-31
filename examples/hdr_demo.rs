//! HDR Display Output Demo.
//!
//! Shows emissive objects at extreme brightness levels on an HDR display: the
//! renderer draws into a float target that holds light above white, and
//! `DisplayEncoder` turns it into the surface's values (scRGB here).
//!
//! Controls:
//!   WASD        — move forward/left/back/right
//!   Space/Shift — move up/down
//!   Mouse drag  — look around (click to grab cursor)
//!   H           — switch between SDR and HDR
//!   Escape      — release cursor / exit

use meshes_examples::v3_demo_common;

use helio::{
    Camera, DisplayEncoder, DisplayEncoding, DisplayOutput, Renderer, RendererBuilder,
    RendererConfig, HDR_TARGET, SCRGB_WHITE_NITS,
};
use v3_demo_common::{
    cube_mesh, directional_light, make_material, new_scene_db_with_gpu_mirror, plane_mesh,
    point_light, scene_db_handle, spawn_light, spawn_material, spawn_mesh, spawn_object,
};

use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use std::collections::HashSet;
use std::sync::Arc;

fn main() {
    env_logger::init();
    log::info!("Starting Helio HDR Demo");

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("Event loop error");
}

struct App {
    state: Option<AppState>,
}

struct AppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface_config: wgpu::SurfaceConfiguration,
    adapter: wgpu::Adapter,
    sdr_format: wgpu::TextureFormat,
    encoder: Option<DisplayEncoder>,
    renderer: Renderer,
    scene_db: pulsar_scenedb::SceneDb,
    last_frame: std::time::Instant,

    cam_pos: glam::Vec3,
    cam_yaw: f32,
    cam_pitch: f32,
    keys: HashSet<KeyCode>,
    cursor_grabbed: bool,
    mouse_delta: (f32, f32),

    hdr: bool,
}

impl AppState {
    /// 200 cd/m² of white and a peak of 1000: a game asks the display
    /// (`wgpu::Surface::display_hdr_info`).
    fn output(&self) -> DisplayOutput {
        if self.hdr {
            DisplayOutput {
                encoding: DisplayEncoding::ExtendedLinear,
                white: 200.0 / SCRGB_WHITE_NITS,
                headroom: 5.0,
            }
        } else {
            DisplayOutput::SDR
        }
    }

    fn show_hdr(&mut self, hdr: bool) {
        let float = wgpu::TextureFormat::Rgba16Float;
        let offered = self.surface.get_capabilities(&self.adapter);
        let offers_hdr = offered
            .color_spaces(float)
            .contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
        if hdr && !offers_hdr {
            log::warn!("[HDR Demo] The surface offers no HDR");
            return;
        }
        self.hdr = hdr;
        let (format, color_space, target) = if hdr {
            let space = wgpu::SurfaceColorSpace::ExtendedSrgbLinear;
            (float, space, HDR_TARGET)
        } else {
            let space = wgpu::SurfaceColorSpace::Auto;
            (self.sdr_format, space, self.sdr_format)
        };
        self.surface_config.format = format;
        self.surface_config.color_space = color_space;
        self.surface.configure(&self.device, &self.surface_config);
        self.renderer.set_surface_format(target);
        let name = if hdr { "HDR" } else { "SDR" };
        self.window.set_title(&format!("Helio — {name}"));
    }

    /// Draws into a target of the renderer's format and encodes it for the
    /// display.
    fn draw(&mut self, camera: &Camera) -> helio::Result<()> {
        let format = self.renderer.target_format();
        let (wgpu::CurrentSurfaceTexture::Success(image)
        | wgpu::CurrentSurfaceTexture::Suboptimal(image)) = self.surface.get_current_texture()
        else {
            return Ok(());
        };
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR demo target"),
            size: image.texture.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let picture = target.create_view(&Default::default());
        self.renderer.render(camera, &picture)?;
        let output = self.output();
        let surface_format = image.texture.format();
        if (self.encoder.as_ref()).is_none_or(|made| made.format() != surface_format) {
            self.encoder = Some(DisplayEncoder::new(&self.device, surface_format));
        }
        let mut commands = self.device.create_command_encoder(&Default::default());
        if let Some(display) = &mut self.encoder {
            let surface = image.texture.create_view(&Default::default());
            display.encode(
                &self.device,
                &self.queue,
                &mut commands,
                &picture,
                &surface,
                output,
            );
        }
        self.queue.submit([commands.finish()]);
        self.queue.present(image);
        Ok(())
    }
}

impl App {
    fn new() -> Self {
        Self { state: None }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Helio — HDR Display Output")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280u32, 720u32)),
                )
                .expect("Failed to create window"),
        );

        let size = window.inner_size();
        let mut graphics = pollster::block_on(helio::HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            helio::HelioGraphicsConfig {
                application_name: "Hdr Demo".into(),
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let format = graphics.surface_config.format;
        let surface_format = format;

        let config = RendererConfig::new(size.width, size.height, surface_format);
        let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);
        let graph_scene_db = scene_db_handle(&scene_db);
        let mut renderer = RendererBuilder::new(config, graph_scene_db.clone())
            .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        let surface_config = graphics.surface_config;
        let adapter = graphics.adapter;
        let surface = graphics.surface;
        renderer.set_editor_mode(true);

        let white = spawn_material(
            &mut scene_db.world,
            make_material([0.9, 0.9, 0.92, 1.0], 0.6, 0.0, [0.0, 0.0, 0.0], 0.0),
        );
        let emissive_red = spawn_material(
            &mut scene_db.world,
            make_material([1.0, 0.1, 0.1, 1.0], 0.3, 0.0, [10.0, 0.5, 0.5], 10.0),
        );
        let emissive_green = spawn_material(
            &mut scene_db.world,
            make_material([0.1, 1.0, 0.1, 1.0], 0.3, 0.0, [0.5, 10.0, 0.5], 10.0),
        );
        let emissive_blue = spawn_material(
            &mut scene_db.world,
            make_material([0.1, 0.1, 1.0, 1.0], 0.3, 0.0, [0.5, 0.5, 10.0], 10.0),
        );
        let emissive_sun = spawn_material(
            &mut scene_db.world,
            make_material([1.0, 0.9, 0.7, 1.0], 0.2, 0.0, [50.0, 45.0, 35.0], 50.0),
        );
        let metal = spawn_material(
            &mut scene_db.world,
            make_material([0.95, 0.93, 0.88, 1.0], 0.1, 1.0, [0.0, 0.0, 0.0], 0.0),
        );

        let ground = spawn_mesh(&mut scene_db.world, plane_mesh([0.0, 0.0, 0.0], 8.0));
        let _ = spawn_object(
            &mut scene_db.world,
            ground,
            white,
            glam::Mat4::IDENTITY,
            8.0,
        );

        let red_cube = spawn_mesh(&mut scene_db.world, cube_mesh([-1.5, 0.5, -1.0], 0.5));
        let _ = spawn_object(
            &mut scene_db.world,
            red_cube,
            emissive_red,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let green_cube = spawn_mesh(&mut scene_db.world, cube_mesh([1.5, 0.5, -1.0], 0.5));
        let _ = spawn_object(
            &mut scene_db.world,
            green_cube,
            emissive_green,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let blue_cube = spawn_mesh(&mut scene_db.world, cube_mesh([0.0, 0.5, 1.5], 0.5));
        let _ = spawn_object(
            &mut scene_db.world,
            blue_cube,
            emissive_blue,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let metal_cube = spawn_mesh(&mut scene_db.world, cube_mesh([-1.5, 0.5, 2.5], 0.5));
        let _ = spawn_object(
            &mut scene_db.world,
            metal_cube,
            metal,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let sun_sphere = spawn_mesh(&mut scene_db.world, cube_mesh([3.0, 4.0, -3.0], 0.4));
        let _ = spawn_object(
            &mut scene_db.world,
            sun_sphere,
            emissive_sun,
            glam::Mat4::IDENTITY,
            0.4,
        );

        spawn_light(
            &mut scene_db.world,
            directional_light([0.3, -0.8, 0.5], [1.0, 0.95, 0.85], 15.0),
        );
        spawn_light(
            &mut scene_db.world,
            point_light([3.0, 4.0, -3.0], [1.0, 0.9, 0.7], 20.0, 15.0),
        );

        self.state = Some(AppState {
            window,
            surface,
            device,
            queue,
            scene_db,
            surface_config,
            adapter,
            sdr_format: surface_format,
            encoder: None,
            renderer,
            last_frame: std::time::Instant::now(),
            cam_pos: glam::Vec3::new(0.0, 3.0, 6.0),
            cam_yaw: 0.0,
            cam_pitch: -0.3,
            keys: HashSet::new(),
            cursor_grabbed: false,
            mouse_delta: (0.0, 0.0),
            hdr: false,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let state = match self.state.as_mut() {
            Some(s) => s,
            None => return,
        };

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        state: ElementState::Released,
                        ..
                    },
                ..
            } => {
                if state.cursor_grabbed {
                    state.cursor_grabbed = false;
                    let _ = state.window.set_cursor_grab(CursorGrabMode::None);
                    state.window.set_cursor_visible(true);
                } else {
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        ..
                    },
                ..
            } => {
                if key_state == ElementState::Pressed {
                    state.keys.insert(code);
                    if code == KeyCode::KeyH {
                        state.show_hdr(!state.hdr);
                    }
                } else {
                    state.keys.remove(&code);
                }
            }
            WindowEvent::CursorMoved {
                device_id: _,
                position,
            } => {
                if state.cursor_grabbed {
                    let center = state.window.inner_size();
                    let dx = position.x as f32 - center.width as f32 / 2.0;
                    let dy = position.y as f32 - center.height as f32 / 2.0;
                    state.mouse_delta = (dx, dy);
                    let _ = state
                        .window
                        .set_cursor_position(winit::dpi::PhysicalPosition::new(
                            center.width as f64 / 2.0,
                            center.height as f64 / 2.0,
                        ));
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
                ..
            } => {
                state.cursor_grabbed = true;
                let _ = state.window.set_cursor_grab(CursorGrabMode::Confined);
                state.window.set_cursor_visible(false);
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    state.surface_config.width = size.width;
                    state.surface_config.height = size.height;
                    state
                        .surface
                        .configure(&state.device, &state.surface_config);
                    state.renderer.set_render_size(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = std::time::Instant::now();
                let dt = (now - state.last_frame).as_secs_f32().min(0.05);
                state.last_frame = now;

                let speed = 5.0;
                let (sy, cy) = state.cam_yaw.sin_cos();
                let (sp, cp) = state.cam_pitch.sin_cos();
                let forward = glam::Vec3::new(sy * cp, sp, -cy * cp);
                let right = glam::Vec3::new(cy, 0.0, sy);

                if state.keys.contains(&KeyCode::KeyW) {
                    state.cam_pos += forward * speed * dt;
                }
                if state.keys.contains(&KeyCode::KeyS) {
                    state.cam_pos -= forward * speed * dt;
                }
                if state.keys.contains(&KeyCode::KeyA) {
                    state.cam_pos -= right * speed * dt;
                }
                if state.keys.contains(&KeyCode::KeyD) {
                    state.cam_pos += right * speed * dt;
                }
                if state.keys.contains(&KeyCode::Space) {
                    state.cam_pos.y += speed * dt;
                }
                if state.keys.contains(&KeyCode::ShiftLeft) {
                    state.cam_pos.y -= speed * dt;
                }

                state.cam_yaw -= state.mouse_delta.0 * 0.005;
                state.cam_pitch =
                    (state.cam_pitch - state.mouse_delta.1 * 0.005).clamp(-1.55, 1.55);
                state.mouse_delta = (0.0, 0.0);

                let aspect = state.window.inner_size().width as f32
                    / state.window.inner_size().height.max(1) as f32;

                let mut settings = helio_pass_postprocess::PostProcessSettings::default();
                let camera = Camera::perspective_look_at(
                    state.cam_pos,
                    state.cam_pos + forward,
                    glam::Vec3::Y,
                    std::f32::consts::FRAC_PI_4,
                    aspect,
                    0.1,
                    200.0,
                );
                settings.tonemap_operator = helio::TonemapOperator::Aces;
                settings.display_headroom = state.output().headroom;

                v3_demo_common::set_post_baseline(&mut state.renderer, &settings);
                v3_demo_common::flush_scene_db(&state.scene_db, &state.queue);
                if let Err(e) = state.draw(&camera) {
                    log::error!("Render error: {:?}", e);
                }
                state.window.request_redraw();
            }
            _ => {}
        }
    }
}
