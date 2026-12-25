//! A skinned instance's triangle between two poses under a moving camera: its motion vectors
//! and normals, against the CPU twin of the blend (`helio_vg_format::skin::blend`). The corners
//! follow different joints, so a shade that posed the frame before as this one, or the triangle
//! as one body, is off by pixels. Skips (passes) when no adapter is available.

mod common;
#[path = "common/triangle.rs"]
mod triangle;

use common::*;
use glam::{Mat4, Quat, Vec3};
use helio_vg_format::skin::{blend, Influences, JointRows, PoseRow, JOINT_ROWS};
use helio_vg_format::testing::{TestCluster, TestPage};
use helio_vg_format::{GpuVgInstance, INST_ENABLED, INST_SKINNED};
use triangle::{shade, Triangle};

/// The mesh instance the object row is of: its row of the pose table, not the first.
const MESH_INSTANCE: u32 = 3;

fn joint(angle: f32, shift: Vec3) -> JointRows {
    let m = Mat4::from_rotation_translation(
        Quat::from_euler(glam::EulerRot::XYZ, 0.3 * angle, -0.2 * angle, angle),
        shift,
    );
    std::array::from_fn(|r| m.row(r).to_array())
}

#[test]
fn a_posed_triangle_keeps_exact_motion_and_normals() {
    let Some(gpu) = gpu() else { return };
    let positions = [[-0.6, -0.6, 0.1], [0.65, -0.5, -0.1], [0.0, 0.7, 0.05]];
    let influences = [
        Influences::rigid(4),
        Influences {
            joints: [1, 4, 0, 0],
            weights: [155, 100, 0, 0],
        },
        Influences {
            joints: [6, 1, 4, 0],
            weights: [120, 90, 45, 0],
        },
    ];
    let page = TestPage::build_skinned(
        0,
        &[TestCluster {
            positions: &positions,
            tris: &[[0, 1, 2]],
            material: 0,
            attrs: Some(&attr_rows([[0; 2]; 3])),
        }],
        &[influences.to_vec()],
    );
    let rest: Vec<Vec3> = page.decoded[0]
        .iter()
        .map(|p| Vec3::from_array(*p))
        .collect();

    let pose = |angle: f32| -> Vec<JointRows> {
        (0..7)
            .map(|j| {
                joint(
                    angle * (1.0 + j as f32 * 0.3),
                    Vec3::new(0.02 * j as f32, angle * 0.2, -0.01),
                )
            })
            .collect()
    };
    let (now, before) = (pose(0.35), pose(0.2));
    // The table: the rows, then the pose before, then this one.
    let first = MESH_INSTANCE + 1;
    let mut rows = [PoseRow::default(); MESH_INSTANCE as usize + 1];
    rows[MESH_INSTANCE as usize] = PoseRow {
        now: first + now.len() as u32 * JOINT_ROWS,
        before: first,
        joints: now.len() as u32,
        _pad: 0,
    };
    let mut table = bytemuck::cast_slice(&rows).to_vec();
    table.extend_from_slice(bytemuck::cast_slice(&before));
    table.extend_from_slice(bytemuck::cast_slice(&now));

    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.2),
        Quat::from_rotation_y(0.3),
        Vec3::new(0.1, -0.1, -3.0),
    );
    let mut row = object_row_with(0, transform);
    row[0] = MESH_INSTANCE;
    let placed = |k: usize, pose: &[JointRows]| {
        let m = blend(&influences[k], pose);
        let m = Mat4::from_cols_array_2d(&[m[0], m[1], m[2], [0.0, 0.0, 0.0, 1.0]]).transpose();
        (
            transform.transform_point3(m.transform_point3(rest[k])),
            transform
                .transform_vector3(m.transform_vector3(Vec3::Z).normalize())
                .normalize(),
        )
    };
    // `object_row_with`: the transform itself is the one of the frame before.
    let shaded = shade(
        &gpu,
        &Triangle {
            page: &page,
            instance: GpuVgInstance {
                asset_slot: 0,
                flags: INST_ENABLED | INST_SKINNED,
                lod_error_scale: 1.0,
                object_row: 0,
            },
            objects: &row,
            published: None,
            poses: Some(&table),
            view: Mat4::IDENTITY,
            proj,
            material_flags: 0,
            prev_vp: proj * Mat4::from_translation(Vec3::new(0.03, -0.02, 0.0)),
            world: std::array::from_fn(|k| placed(k, &now).0),
            before: std::array::from_fn(|k| placed(k, &before).0),
            normals: std::array::from_fn(|k| placed(k, &now).1),
        },
    );
    eprintln!("{shaded:?}");
    shaded.check();
}
