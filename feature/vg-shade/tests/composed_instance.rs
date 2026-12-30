//! A composed instance (`helio_vg_format::composed`) whose part is enlarged,
//! moving under a moving camera: its motion vectors and normals, against the CPU
//! twin of the part's placement (`composed::part_placed`, what the raster
//! applies). The shade takes the enlargement without asking whether the part
//! survives, solves the pixel's barycentrics itself and carries both frames'
//! positions; a slip in any of them moves the vectors, which the upscaler
//! follows. Skips (passes) when no adapter is available.

mod common;
#[path = "common/triangle.rs"]
mod triangle;

use common::*;
use glam::{Mat3, Mat4, Quat, Vec3};
use helio_vg_format::composed::{
    part_placed, part_rank, ComposedHeader, ComposedPart, ROW_PARTS_WORD, ROW_RANK_WORD,
};
use helio_vg_format::{GpuVgInstance, INST_COMPOSED, INST_PUBLISHED};
use triangle::{shade, Triangle};

/// `MP_KIND_NEEDLE | MP_KIND_FOLIAGE`: enlarged across its axis only.
const NEEDLE_FOLIAGE: u32 = 1 | 4;
/// The words of a row's previous transform.
const ROW_PREV_TRANSFORM: usize = 20;

#[test]
fn an_enlarged_part_keeps_exact_motion_and_normals() {
    let Some(gpu) = gpu() else { return };

    // ── both frames' cameras and transforms ──
    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let vp = proj * view;
    let prev_vp = proj * Mat4::from_translation(Vec3::new(0.03, -0.02, 0.0));
    let rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.2, -0.3, 0.4);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.2),
        rotation,
        Vec3::new(0.1, -0.05, -3.0),
    );
    let prev_transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.2),
        rotation,
        Vec3::new(0.17, -0.11, -3.05),
    );

    // ── the part: small enough on screen to be thinned, and kept by its rank ──
    let axis = Vec3::new(0.6, 0.0, 0.8);
    let part = ComposedPart {
        centre: [0.02, -0.01, 0.03],
        radius: 0.06,
        axis: axis.to_array(),
        tube_radius: 0.0,
        piece: 7,
        kind: NEEDLE_FOLIAGE,
        level_widen: 1.0,
        exponents: 0,
    };
    let header = ComposedHeader {
        // `MpTuning`: only the foliage rule acts.
        tuning: [0.5, 1.0, 4.0, 3.0, 0.0, 32.0, 16.0, 0.0],
        ..Default::default()
    };
    // Rank 0: drawn at any density.
    let offset = part_rank(part.piece, 0).wrapping_neg();
    let placed = part_placed(
        &header,
        offset,
        &part,
        &transform.to_cols_array_2d(),
        &vp.to_cols_array_2d(),
        N as f32,
    )
    .expect("a part of rank 0 is drawn");
    let enlarge = Mat4::from_cols_array_2d(&[
        [placed[0][0], placed[1][0], placed[2][0], 0.0],
        [placed[0][1], placed[1][1], placed[2][1], 0.0],
        [placed[0][2], placed[1][2], placed[2][2], 0.0],
        [placed[0][3], placed[1][3], placed[2][3], 1.0],
    ]);
    let across = enlarge.transform_vector3(Vec3::Y).length();
    let along = enlarge.transform_vector3(axis).length();
    assert!(
        across > 1.2 && (along - 1.0).abs() < 1e-3,
        "the part must be enlarged across its axis: {across} / {along}"
    );

    // ── one cluster holding the part (its rows: the cluster's own, the part's) ──
    let positions = [[-0.45, -0.45, 0.1], [0.5, -0.4, -0.1], [0.0, 0.55, 0.05]];
    let attrs = attr_rows([[0, 0], [0x3c00, 0], [0, 0x3c00]]);
    let page = helio_vg_format::testing::TestPage::build_with_parts(
        0,
        &[helio_vg_format::testing::TestCluster {
            positions: &positions,
            tris: &[[0, 1, 2]],
            material: 0,
            attrs: Some(&attrs),
        }],
        &[Some((0, vec![1, 1, 1]))],
    );
    let vertices: Vec<Vec3> = page.decoded[0]
        .iter()
        .map(|p| Vec3::from_array(*p))
        .collect();
    let mut table = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::bytes_of(&ComposedPart::cluster(&[part])));
    table.extend_from_slice(bytemuck::bytes_of(&part));
    let mut row = object_row_with(0, transform);
    for (i, v) in prev_transform.to_cols_array().into_iter().enumerate() {
        row[ROW_PREV_TRANSFORM + i] = v.to_bits();
    }
    row[ROW_PARTS_WORD as usize] = 0;
    row[ROW_RANK_WORD as usize] = offset;

    let model = transform * enlarge;
    let prev_model = prev_transform * enlarge;
    // The vertices' normal (asset +z) through the whole placement's inverse transpose.
    let normal = (Mat3::from_mat4(model).inverse().transpose() * Vec3::Z).normalize();
    let shaded = shade(
        &gpu,
        &Triangle {
            page: &page,
            instance: GpuVgInstance {
                asset_slot: 0,
                flags: 1 | INST_COMPOSED | INST_PUBLISHED,
                lod_error_scale: 1.0,
                object_row: 0,
            },
            // The plain rows hold nothing: the instance's row is the composed one.
            objects: &[0; 60],
            published: Some((&row, &table)),
            poses: None,
            view,
            proj,
            material_flags: 0,
            prev_vp,
            world: std::array::from_fn(|k| model.transform_point3(vertices[k])),
            before: std::array::from_fn(|k| prev_model.transform_point3(vertices[k])),
            normals: [normal; 3],
        },
    );
    eprintln!("across {across:.3}: {shaded:?}");
    shaded.check();
}
