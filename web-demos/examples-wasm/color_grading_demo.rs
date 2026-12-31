use crate::common::{
    cube_mesh, insert_object, make_material, plane_mesh, point_light, spawn_light, spawn_material,
    spawn_mesh,
};
use glam::Vec3;
use helio::{Camera, Renderer, TonemapOperator};
use helio_wasm::{HelioWasmApp, InputState, KeyCode};
use pulsar_scenedb::SceneDb;
use std::sync::Arc;

const LOOK_SENS: f32 = 0.0024;
const FLY_SPEED: f32 = 5.0;

/// A warm film look as a grading table: an S curve on each channel, warm
/// lights and cool shadows.
fn warm_film_table(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    use wgpu::util::DeviceExt;
    const SIZE: u32 = 33;
    let mut texels = Vec::with_capacity((SIZE * SIZE * SIZE) as usize);
    let at = |i: u32| i as f32 / (SIZE - 1) as f32;
    for b in 0..SIZE {
        for g in 0..SIZE {
            for r in 0..SIZE {
                let colour = [at(r), at(g), at(b)];
                let warmth = 0.12 * (colour[0] * 0.3 + colour[1] * 0.6 + colour[2] * 0.1 - 0.5);
                let look = [warmth, 0.0, -warmth];
                let out: [u8; 3] = std::array::from_fn(|c| {
                    let v = colour[c];
                    let curve = v * v * (3.0 - 2.0 * v);
                    (((v + curve) * 0.5 + look[c]).clamp(0.0, 1.0) * 255.0).round() as u8
                });
                texels.extend([out[0], out[1], out[2], 255]);
            }
        }
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("Color Grading Demo Table"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &texels,
    );
    texture.create_view(&Default::default())
}

pub struct Demo {
    // This host's update callback has no World argument. Retain the authored
    // database here so interactive controls can update its persistent rows.
    scene_db: SceneDb,
    cam_pos: Vec3,
    cam_yaw: f32,
    cam_pitch: f32,
    grading_mode: u32,
    hue_shift: f32,
    lut_intensity: f32,
}

impl HelioWasmApp for Demo {
    meshes_app!();

    fn title() -> &'static str {
        "Helio — Color Grading Demo"
    }

    fn render_scale() -> f32 {
        1.0
    }

    fn init(
        renderer: &mut Renderer,
        scene_db: &mut SceneDb,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        _w: u32,
        _h: u32,
    ) -> Self {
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
        let metal = spawn_material(
            &mut scene_db.world,
            make_material([0.95, 0.93, 0.88, 1.0], 0.1, 1.0, [0.0, 0.0, 0.0], 0.0),
        );

        let ground = spawn_mesh(&mut scene_db.world, plane_mesh([0.0, 0.0, 0.0], 8.0));
        let _ = insert_object(
            &mut scene_db.world,
            ground,
            white,
            glam::Mat4::IDENTITY,
            8.0,
        );

        let red_cube = spawn_mesh(&mut scene_db.world, cube_mesh([-1.5, 0.5, -1.0], 0.5));
        let _ = insert_object(
            &mut scene_db.world,
            red_cube,
            emissive_red,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let green_cube = spawn_mesh(&mut scene_db.world, cube_mesh([1.5, 0.5, -1.0], 0.5));
        let _ = insert_object(
            &mut scene_db.world,
            green_cube,
            emissive_green,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let blue_cube = spawn_mesh(&mut scene_db.world, cube_mesh([0.0, 0.5, 1.5], 0.5));
        let _ = insert_object(
            &mut scene_db.world,
            blue_cube,
            emissive_blue,
            glam::Mat4::IDENTITY,
            0.5,
        );

        let metal_cube = spawn_mesh(&mut scene_db.world, cube_mesh([-1.5, 0.5, 2.5], 0.5));
        let _ = insert_object(
            &mut scene_db.world,
            metal_cube,
            metal,
            glam::Mat4::IDENTITY,
            0.5,
        );

        spawn_light(
            &mut scene_db.world,
            point_light([3.0, 4.0, -3.0], [1.0, 0.9, 0.7], 20.0, 15.0),
        );

        renderer.set_scene_payload(
            &helio_pass_postprocess::GRADING_TABLES,
            Arc::new(helio_pass_postprocess::GradingTables(warm_film_table(
                &device, &queue,
            ))),
        );

        Self {
            scene_db: std::mem::take(scene_db),
            cam_pos: Vec3::new(0.0, 3.0, 6.0),
            cam_yaw: 0.0,
            cam_pitch: -0.3,
            grading_mode: 0,
            hue_shift: 0.0,
            lut_intensity: 1.0,
        }
    }

    fn update(
        &mut self,
        renderer: &mut Renderer,
        dt: f32,
        _elapsed: f32,
        input: &InputState,
    ) -> Camera {
        self.cam_yaw += input.mouse_delta.0 * LOOK_SENS;
        self.cam_pitch = (self.cam_pitch - input.mouse_delta.1 * LOOK_SENS).clamp(-1.55, 1.55);
        let (sy, cy) = self.cam_yaw.sin_cos();
        let (sp, cp) = self.cam_pitch.sin_cos();
        let fwd = Vec3::new(sy * cp, sp, -cy * cp);
        let right = Vec3::new(cy, 0.0, sy);

        if input.keys.contains(&KeyCode::KeyW) {
            self.cam_pos += fwd * FLY_SPEED * dt;
        }
        if input.keys.contains(&KeyCode::KeyS) {
            self.cam_pos -= fwd * FLY_SPEED * dt;
        }
        if input.keys.contains(&KeyCode::KeyA) {
            self.cam_pos -= right * FLY_SPEED * dt;
        }
        if input.keys.contains(&KeyCode::KeyD) {
            self.cam_pos += right * FLY_SPEED * dt;
        }
        if input.keys.contains(&KeyCode::Space) {
            self.cam_pos.y += FLY_SPEED * dt;
        }
        if input.keys.contains(&KeyCode::ShiftLeft) {
            self.cam_pos.y -= FLY_SPEED * dt;
        }

        // Mode / parameter changes
        if input.keys.contains(&KeyCode::Digit1) {
            self.grading_mode = 0;
        }
        if input.keys.contains(&KeyCode::Digit2) {
            self.grading_mode = 1;
        }
        if input.keys.contains(&KeyCode::Digit3) {
            self.grading_mode = 2;
        }
        if input.keys.contains(&KeyCode::KeyQ) {
            self.hue_shift = (self.hue_shift - 5.0).clamp(-180.0, 180.0);
        }
        if input.keys.contains(&KeyCode::KeyE) {
            self.hue_shift = (self.hue_shift + 5.0).clamp(-180.0, 180.0);
        }
        if input.keys.contains(&KeyCode::KeyR) {
            self.lut_intensity = (self.lut_intensity - 0.1).clamp(0.0, 1.0);
        }
        if input.keys.contains(&KeyCode::KeyF) {
            self.lut_intensity = (self.lut_intensity + 0.1).clamp(0.0, 1.0);
        }

        let mut settings = helio_pass_postprocess::PostProcessSettings::default();
        let camera = Camera::perspective_look_at(
            self.cam_pos,
            self.cam_pos + fwd,
            Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            input.aspect_ratio(),
            0.1,
            200.0,
        );
        settings.tonemap_operator = TonemapOperator::Aces;

        match self.grading_mode {
            0 => {
                settings.color_contrast = [1.2, 1.2, 1.2];
                settings.color_saturation = [1.3, 1.3, 1.3];
            }
            1 => {
                settings.lift_color = [0.02, 0.01, 0.04];
                settings.gamma_color = [0.95, 1.0, 1.05];
                settings.gain_color = [1.1, 1.0, 0.95];
                settings.hue_shift = self.hue_shift;
            }
            _ => {
                settings.lut_table = 1;
                settings.lut_intensity = self.lut_intensity;
                settings.hue_shift = self.hue_shift;
            }
        }

        // The host's post settings: the tone map's baseline.
        renderer.set_scene_payload(&helio_pass_postprocess::POST_BASELINE, Arc::new(settings));
        self.scene_db.world.flush_gpu_mirror(renderer.queue());
        camera
    }
}
