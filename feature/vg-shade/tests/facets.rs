//! A flat facet narrower than a pixel is shaded as rough as its sides turn
//! (`helio_mesh_api::mark_facets`, Pulsar-Native#2462), and one that is pixels
//! wide keeps the material's roughness and so its highlight. The expected
//! widening is worked out here from the facet's own numbers, so the shader and
//! the byte's layout cannot part. Skips (passes) when no adapter is available.

mod common;
#[path = "common/triangle.rs"]
mod triangle;

use common::*;
use glam::{Mat4, Vec3};
use helio_vg_format::testing::{TestCluster, TestPage};
use helio_vg_format::{GpuVgInstance, INST_ENABLED};
use triangle::{shade, Triangle};

/// How far off the triangle stands, and how much its instance enlarges it.
const DEPTH: f32 = 4.0;
const SCALE: f32 = 2.0;

/// The least and the most roughness of a triangle that faces the view, with
/// `facets` in its corners.
fn roughness(gpu: &Gpu, facets: [u8; 3]) -> [f32; 2] {
    let proj = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let mut attrs = attr_rows([[0, 0], [0x3c00, 0], [0, 0x3c00]]);
    for (row, facet) in attrs.iter_mut().zip(facets) {
        row[3] = facet;
    }
    let positions = [[-0.6, -0.6, 0.0], [0.6, -0.5, 0.0], [0.0, 0.6, 0.0]];
    let page = TestPage::build(
        0,
        &[TestCluster {
            positions: &positions,
            tris: &[[0, 1, 2]],
            material: 0,
            attrs: Some(&attrs),
        }],
    );
    let model =
        Mat4::from_translation(Vec3::new(0.0, 0.0, -DEPTH)) * Mat4::from_scale(Vec3::splat(SCALE));
    let world = std::array::from_fn(|k| model.transform_point3(page.decoded[0][k].into()));
    // The harness wants it to move by itself.
    let before = Mat4::from_translation(Vec3::new(0.3, -0.2, 0.0)) * model;
    let mut row = object_row_with(0, model);
    for (word, v) in row[20..36].iter_mut().zip(before.to_cols_array()) {
        *word = v.to_bits();
    }
    let shaded = shade(
        gpu,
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
            view: Mat4::IDENTITY,
            proj,
            material_flags: 0,
            prev_vp: proj,
            world,
            before: std::array::from_fn(|k| before.transform_point3(page.decoded[0][k].into())),
            normals: [Vec3::Z; 3],
        },
    );
    shaded.check();
    shaded.roughness
}

#[test]
fn a_facet_thinner_than_a_pixel_is_rougher_and_a_wide_one_is_not() {
    let Some(gpu) = gpu() else { return };
    // A pixel's side on the triangle, in the mesh's units.
    let pixel = 2.0 * DEPTH * 30f32.to_radians().tan() / N as f32 / SCALE;
    let mut widened = 0;
    for code in 12..=22u8 {
        for turn in [1, 3, 6] {
            let facet = code << 3 | turn;
            let (width, turn) = helio_mesh_api::unpack_facet(facet).unwrap();
            let across = pixel / width;
            let turn = turn * across.clamp(1.0, 16.0);
            let shown = turn * turn * (2.0 * across - 1.0).clamp(0.0, 1.0);
            let aa = helio_mats::SpecularAa::default();
            let kernel = (2.0 * aa.variance * shown).min(aa.clamp);
            let want = (0.5f32.powi(4) + kernel).sqrt().sqrt();
            let [least, most] = roughness(&gpu, [facet; 3]);
            assert!(
                (least - want).abs() < 0.01 && (most - want).abs() < 0.01,
                "{width} wide, {across} to a pixel: {least} to {most}, not {want}"
            );
            widened += u32::from(want > 0.51);
            if width >= 2.0 * pixel {
                assert!(most < 0.505, "{width} wide is {} pixels", width / pixel);
            }
        }
    }
    assert!((6..27).contains(&widened), "{widened} widened");

    // A coarse triangle over a facet and what lies beside it is neither.
    let [_, most] = roughness(&gpu, [12 << 3 | 6, 12 << 3 | 6, 0]);
    assert!(most < 0.505, "{most}");
}
