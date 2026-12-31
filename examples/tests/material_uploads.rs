//! What a change of a material costs the scene's upload: the material's row,
//! and none of the geometry that wears it.

mod drawn;

use drawn::Drawn;
use glam::Vec3;
use helio::Camera;
use helio_mats::MaterialRow;
use helio_mesh_api::{MeshUpload, PackedVertex};
use meshes_examples::v3_demo_common::*;

/// Quads along a side of the sheet.
const QUADS: u32 = 96;

/// A sheet of many vertices about the origin, 2 m a side, facing +z.
fn sheet() -> MeshUpload {
    let side = QUADS + 1;
    let at = |i: u32| i as f32 / QUADS as f32;
    let vertices = (0..side * side)
        .map(|k| {
            let (u, v) = (at(k % side), at(k / side));
            let position = [u * 2.0 - 1.0, v * 2.0 - 1.0, 0.0];
            PackedVertex::from_components(position, [0.0, 0.0, 1.0], [u, v], [1.0, 0.0, 0.0], 1.0)
        })
        .collect();
    let indices = (0..QUADS * QUADS)
        .flat_map(|q| {
            let a = q / QUADS * side + q % QUADS;
            [a, a + 1, a + side + 1, a, a + side + 1, a + side]
        })
        .collect();
    MeshUpload { vertices, indices }
}

fn glowing(colour: [f32; 3]) -> MaterialRow {
    MaterialRow::new([0.0, 0.0, 0.0, 1.0], 1.0, 0.0, colour, 1.0)
}

#[test]
fn a_changed_material_uploads_its_row_and_no_geometry() {
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::ZERO,
        Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        1.0,
        0.1,
        100.0,
    );
    let Some(mut drawn) = Drawn::new(camera) else {
        return;
    };
    let mesh = sheet();
    let count = mesh.vertices.len();
    let red = glowing([1.0, 0.0, 0.0]);
    let material = drawn.object(mesh.clone(), 1.5, red);
    let uploaded = |drawn: &Drawn| {
        let stats = flush_scene_db(&drawn.scene, &drawn.queue).expect("the scene has a mirror");
        stats.bytes
    };
    drawn.settle(4);
    assert_eq!(uploaded(&drawn), 0, "a still scene uploads nothing");

    // The mesh's vertices on the GPU, marked: any upload of them, by whoever,
    // takes the mark away.
    let mirror = drawn.scene.world.gpu_mirror().expect("a mirror").clone();
    let pool = mirror
        .store()
        .resolve_buffer_handle(helio_mesh_api::MESH_VERTICES.key())
        .expect("the mesh vertices' pool")
        .buffer;
    let mut marked = mesh.vertices.clone();
    for vertex in &mut marked {
        vertex.tex_coords0 = [0.25, 0.75];
    }
    let marked: Vec<u8> = bytemuck::cast_slice(&marked).to_vec();
    drawn.queue.write_buffer(&pool, 0, &marked);
    let held =
        |drawn: &Drawn| drawn.read(&pool)[..count * PackedVertex::STRIDE as usize] == marked[..];
    assert!(held(&drawn), "the mesh is the pool's first");

    let middle = (drawn::SIZE / 2 * drawn::SIZE + drawn::SIZE / 2) as usize;
    // The parameters, then the shading model, then all of it at once.
    let green = glowing([0.0, 1.0, 0.0]);
    let mut blue = glowing([0.0, 0.0, 1.0]);
    blue.workflow = helio_mats::MaterialWorkflow::Specular as u32;
    for (row, want) in [(green, Vec3::Y), (blue, Vec3::Z), (red, Vec3::X)] {
        drawn.wear(material, row);
        let bytes = uploaded(&drawn);
        assert!(bytes > 0, "the row is uploaded");
        assert!(bytes <= 1024, "{bytes} bytes for one material's row");
        drawn.settle(1);
        let seen = drawn.light()[middle];
        assert!(
            (seen - want).abs().max_element() < 0.02,
            "{seen}, not {want}"
        );
        assert_eq!(uploaded(&drawn), 0, "and nothing after it");
        assert!(held(&drawn), "the geometry was uploaded again");
    }
}
