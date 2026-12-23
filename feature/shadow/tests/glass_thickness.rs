//! The glass shadow thickness layer (`shadow_transmittance.wgsl`,
//! `vs_thickness`/`fs_thickness`): the shader validates as the drawer composes
//! it, and its arithmetic, restated here on the CPU, measures the metres
//! crossed for both kinds of shadow face.

use glam::camera::rh::proj::directx::{orthographic, perspective};
use glam::camera::rh::view::look_at_mat4;
use glam::{Mat4, Vec3, Vec4};

const SHADER: &str = include_str!("../shaders/shadow_transmittance.wgsl");

#[test]
fn the_transmittance_shader_validates_as_composed() {
    let source = helio_core::shader::resolve_with(
        SHADER,
        &[
            helio_mats::MATERIAL_ROW_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::SKINNING_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    );
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
}

/// `light_space`.
fn light_space(m: Mat4, world: Vec3) -> Vec3 {
    let clip = m * world.extend(1.0);
    let row = |i: usize| m.row(i).truncate();
    if row(3).length_squared() < 1e-12 {
        return Vec3::new(0.0, 0.0, clip.z / row(2).length());
    }
    Vec3::new(clip.x / row(0).length(), clip.y / row(1).length(), clip.w)
}

/// `fs_thickness`'s path of one fragment: the distance to `world`, or to the
/// opaque surface on the same texel when that is nearer.
fn path(m: Mat4, world: Vec3, opaque: f32) -> f32 {
    let clip: Vec4 = m * world.extend(1.0);
    let mut along = light_space(m, world);
    if clip.z / clip.w > opaque {
        let row2 = m.row(2).truncate();
        let row3 = m.row(3).truncate();
        if row3.length_squared() < 1e-12 {
            along = Vec3::new(0.0, 0.0, opaque / row2.length());
        } else {
            let a = row2.dot(row3) / row3.length_squared();
            let b = m.w_axis.z - a * m.w_axis.w;
            along *= (b / (opaque - a)) / along.z;
        }
    }
    along.length()
}

/// A perspective face (a local light at `eye`) and an orthographic one (the sun).
fn faces(eye: Vec3) -> [Mat4; 2] {
    let view = look_at_mat4(eye, eye + Vec3::NEG_Y, Vec3::Z);
    [
        perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 50.0) * view,
        orthographic(-10.0, 10.0, -10.0, 10.0, 0.0, 40.0) * view,
    ]
}

/// Two faces of a slab, one ray through both: their signed paths, from any
/// common origin, leave the metres between them.
#[test]
fn a_closed_volume_sums_to_the_metres_crossed() {
    let eye = Vec3::new(0.0, 10.0, 0.0);
    let [perspective, orthographic] = faces(eye);
    for (m, direction) in [
        (perspective, Vec3::new(0.3, -1.0, 0.2).normalize()),
        (orthographic, Vec3::NEG_Y),
    ] {
        let start = if m == orthographic {
            Vec3::new(1.0, 10.0, 2.0)
        } else {
            eye
        };
        let (front, back) = (start + direction * 6.0, start + direction * 6.25);
        for reference in [0.0, 5.9, 100.0] {
            let sum = -(path(m, front, 1.0) - reference) + (path(m, back, 1.0) - reference);
            assert!((sum - 0.25).abs() < 1e-3, "{sum}");
        }
        // The winding's sign does not matter: the reader takes the magnitude.
        let sum = (path(m, front, 1.0) - 1.0) - (path(m, back, 1.0) - 1.0);
        assert!((sum.abs() - 0.25).abs() < 1e-3, "{sum}");

        // An opaque surface between the faces ends the path there, and one in
        // front of both leaves nothing.
        let depth = |p: Vec3| {
            let c = m * p.extend(1.0);
            c.z / c.w
        };
        let inside = depth(start + direction * 6.1);
        let sum = path(m, back, inside) - path(m, front, inside);
        assert!((sum - 0.1).abs() < 1e-2, "{sum}");
        let before = depth(start + direction * 3.0);
        let sum = path(m, back, before) - path(m, front, before);
        assert!(sum.abs() < 1e-3, "{sum}");
    }
}
