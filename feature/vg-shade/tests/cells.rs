//! A volume cell (`GpuCluster::FLAG_CELLS`) shaded: every pixel of its square, which faces the view
//! whatever the camera's roll, has the cell's one normal, turned to the eye where its two-sided
//! surface is seen from behind, and the motion of a point that far across the view from the cell's
//! middle. Skips (passes) when no adapter is available.

mod common;
#[path = "common/triangle.rs"]
mod triangle;

use common::*;
use glam::{Mat3, Mat4, Quat, Vec3};
use helio_vg_format::testing::{TestCluster, TestPage};
use helio_vg_format::{cell_record, GpuVgInstance, VertexAttr, INST_ENABLED};
use triangle::{shade, Triangle};

/// The cell's edge, in the mesh.
const SIZE: f32 = 1.5;
/// `helio_mats::FLAG_DOUBLE_SIDED` as the material row's flags word.
const DOUBLE_SIDED: u32 = 1;

#[test]
fn a_cell_has_one_normal_and_the_motion_of_its_place() {
    let Some(gpu) = gpu() else { return };
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    // The eye stays at the origin and rolls and turns.
    let view = Mat4::from_quat(Quat::from_euler(glam::EulerRot::XYZ, 0.05, -0.08, 0.6));
    let place = |angle: f32, shift: Vec3| {
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.2),
            Quat::from_rotation_y(angle),
            shift + Vec3::new(0.1, -0.1, -3.0),
        )
    };
    let now = place(0.3, Vec3::ZERO);
    let before = place(0.1, Vec3::new(-0.2, 0.1, 0.0));
    let mut row = object_row_with(0, now);
    for (i, x) in before.to_cols_array().into_iter().enumerate() {
        row[20 + i] = x.to_bits();
    }
    for (z, material_flags) in [
        (1.0, 0),
        (1.0, DOUBLE_SIDED),
        (-1.0, 0),
        (-1.0, DOUBLE_SIDED),
    ] {
        // Two more vertices only give the page a size to place the cell in.
        let positions = [[0.05, -0.1, 0.1], [-1.0; 3], [1.0; 3]];
        let attr = VertexAttr {
            normal: [0.3, 0.2, 0.9 * z],
            tangent: [1.0, 0.0, 0.0],
            bitangent_sign: 1.0,
            uv0: [0.5; 2],
            uv1: [0.0; 2],
        };
        let mut page = TestPage::build(
            0,
            &[TestCluster {
                positions: &positions,
                tris: &[[0, 0, 0]],
                material: 0,
                attrs: Some(&[cell_record(&attr, 0.4); 3]),
            }],
        );
        page.make_cells(0, SIZE, 1.0);
        let cell = Vec3::from_array(page.decoded[0][0]);
        // A triangle in the plane of its square, which the view's own axes span.
        let axes = Mat3::from_mat4(view).transpose();
        let half = 0.5 * SIZE * 1.2;
        let across = [(-0.9, -0.9), (0.9, -0.7), (0.1, 0.9)]
            .map(|(x, y): (f32, f32)| half * (x * axes.x_axis + y * axes.y_axis));
        let (world, was) = (now.transform_point3(cell), before.transform_point3(cell));
        let stored = VertexAttr::decode(&attr.encode()).unwrap().normal;
        let normal = now.transform_vector3(Vec3::from_array(stored)).normalize();
        let behind = normal.dot(-world) < 0.0;
        assert_eq!(behind, z < 0.0);
        let turned = if behind && material_flags == DOUBLE_SIDED {
            -normal
        } else {
            normal
        };
        let shaded = shade(
            &gpu,
            &Triangle {
                page: &page,
                instance: GpuVgInstance {
                    asset_slot: 0,
                    flags: INST_ENABLED,
                    lod_error_scale: 1.0,
                    object_row: 0,
                },
                objects: &row,
                published: None,
                poses: None,
                view,
                proj,
                material_flags,
                prev_vp: proj * Mat4::from_translation(Vec3::new(0.03, -0.02, 0.0)) * view,
                world: across.map(|a| world + a),
                before: across.map(|a| was + a),
                normals: [turned; 3],
            },
        );
        eprintln!("normal z {z}, flags {material_flags}: {shaded:?}");
        shaded.check();
    }
}
