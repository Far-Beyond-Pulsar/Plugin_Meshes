//! A `.mesh` exported as glTF binary and read back through the engine's own
//! model importer.

// The plugin as a game links it: its root, with every registration.
use meshes_plugin as _;
use std::path::Path;

use asset_export::{export_to, exporter_by_id, exporters_for, Overwrite};
use asset_import::{importer_for, OptionValues, Previous};
use meshes_component::mesh_cache::{
    content_id_for_bytes, decode_asset, encode_asset, MeshAssetSettings, MeshAssetUpload,
    MeshLocalBounds, MeshMaterialSlot, MeshSection,
};
use meshes_plugin::helio_mesh_api::{MeshUpload, PackedVertex};
use plugin_editor_api::SourceAlpha;

fn vertex(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], sign: f32) -> PackedVertex {
    let tangent = if normal[0] == 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, -1.0]
    };
    PackedVertex::from_components(position, normal, uv, tangent, sign)
}

/// Two triangles, lopsided on every axis so a mirrored or swapped axis shows:
/// one facing +Z, one facing +X with a mirrored tangent frame.
fn sample() -> MeshAssetUpload {
    let mut geometry = MeshUpload {
        vertices: vec![
            vertex([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.1, 0.9], 1.0),
            vertex([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.8, 0.9], 1.0),
            vertex([0.0, 3.0, 0.0], [0.0, 0.0, 1.0], [0.1, 0.2], 1.0),
            vertex([5.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0], -1.0),
            vertex([5.0, 0.0, -4.0], [1.0, 0.0, 0.0], [1.5, 1.0], -1.0),
            vertex([5.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0], -1.0),
        ],
        indices: vec![0, 1, 2, 3, 4, 5],
    };
    // Painted, and drawn so (`plain`): from red to blue and white.
    geometry.vertices[0].set_linear_color([1.0, 0.0, 0.0, 1.0]);
    geometry.vertices[1].set_linear_color([0.0, 0.0, 0.5, 1.0]);
    // Painted for a graph the slot does not have: not in the file.
    geometry.vertices[3].set_linear_color([0.0, 1.0, 0.0, 1.0]);
    let mut plain = MeshMaterialSlot {
        source_material: Some(0),
        name: "paint".to_string(),
        ..Default::default()
    };
    plain.surface.base_color = [0.2, 0.4, 0.6, 1.0];
    plain.surface.metallic = 0.25;
    plain.surface.roughness = 0.75;
    plain.surface.vertex_colors = true;
    let mut leaf = MeshMaterialSlot {
        source_material: Some(1),
        name: "leaf".to_string(),
        ..Default::default()
    };
    leaf.surface.base_color = [0.9, 0.8, 0.7, 1.0];
    leaf.surface.emissive = [1.0, 0.5, 0.0];
    leaf.surface.emissive_intensity = 3.0;
    leaf.surface.alpha_cutoff = Some(0.3);
    leaf.surface.double_sided = true;
    let bounds = MeshLocalBounds::from_geometry(&geometry).unwrap();
    MeshAssetUpload {
        geometry,
        sections: vec![
            MeshSection {
                first_index: 0,
                index_count: 3,
                material_slot: 0,
            },
            MeshSection {
                first_index: 3,
                index_count: 3,
                material_slot: 1,
            },
        ],
        material_slots: vec![plain, leaf],
        bounds,
        settings: MeshAssetSettings::default(),
    }
}

fn write_sample(root: &Path) -> std::path::PathBuf {
    let asset = sample();
    let path = root.join("sample.mesh");
    let id = content_id_for_bytes(&asset.geometry);
    std::fs::write(&path, encode_asset(&asset, id)).unwrap();
    path
}

fn close(a: &[f32], b: &[f32]) {
    assert!(
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.01),
        "{a:?} != {b:?}"
    );
}

fn corners(asset: &MeshAssetUpload, section: usize) -> Vec<PackedVertex> {
    let s = asset.sections[section];
    let range = s.first_index as usize..(s.first_index + s.index_count) as usize;
    asset.geometry.indices[range]
        .iter()
        .map(|&i| asset.geometry.vertices[i as usize])
        .collect()
}

#[test]
fn the_exporter_is_registered_for_meshes() {
    let found = exporters_for(Path::new("a/Thing.MESH"));
    let glb = found.iter().find(|e| e.id() == "mesh.glb").unwrap();
    assert_eq!(glb.extension(), "glb");
    assert!(glb.handles("mesh") && !glb.handles("glb"));
    assert!(exporter_by_id("mesh.glb").is_some());
    assert_eq!(found.iter().filter(|e| e.id() == "mesh.glb").count(), 1);
}

#[test]
fn an_exported_mesh_imports_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = write_sample(root);
    let glb = root.join("out.glb");
    let lost = export_to(
        exporter_by_id("mesh.glb").unwrap(),
        root,
        &source,
        &glb,
        Overwrite::Refuse,
        &mut |_, _| {},
    )
    .unwrap();
    assert!(lost.iter().any(|line| line.contains("vertex colours")));

    let imported = importer_for("glb")
        .unwrap()
        .import(
            &glb,
            &root.join("back.mesh"),
            &OptionValues::new(),
            &Previous {
                project_root: root,
                outputs: &[],
            },
        )
        .unwrap();
    assert!(imported.parts.is_empty(), "one mesh stays one mesh");
    let (back, _) = decode_asset(&std::fs::read(&imported.asset).unwrap()).unwrap();
    let original = sample();

    assert_eq!(
        back.geometry.vertices.len(),
        original.geometry.vertices.len()
    );
    assert_eq!(back.geometry.indices.len(), original.geometry.indices.len());
    close(&back.bounds.min, &original.bounds.min);
    close(&back.bounds.max, &original.bounds.max);
    assert_eq!(back.sections.len(), 2);
    for section in 0..2 {
        let (a, b) = (corners(&original, section), corners(&back, section));
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            close(&b.position, &a.position);
            close(&b.tex_coords0, &a.tex_coords0);
            close(&b.unpacked_normal(), &a.unpacked_normal());
            close(&b.unpacked_tangent(), &a.unpacked_tangent());
            assert_eq!(b.bitangent_sign(), a.bitangent_sign());
            let expected = if section == 0 {
                a.linear_color()
            } else {
                [1.0; 4]
            };
            close(&b.linear_color(), &expected);
        }
        // The front face still looks the way its normals do.
        let [p, q, r] = [b[0].position, b[1].position, b[2].position];
        let u: [f32; 3] = std::array::from_fn(|i| q[i] - p[i]);
        let v: [f32; 3] = std::array::from_fn(|i| r[i] - p[i]);
        let face = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let normal = b[0].unpacked_normal();
        assert!(face.iter().zip(normal).map(|(f, n)| f * n).sum::<f32>() > 0.0);
    }

    assert_eq!(back.material_slots.len(), 2);
    for (a, b) in original.material_slots.iter().zip(&back.material_slots) {
        close(&b.surface.base_color, &a.surface.base_color);
        close(&[b.surface.metallic], &[a.surface.metallic]);
        close(&[b.surface.roughness], &[a.surface.roughness]);
        assert_eq!(b.surface.double_sided, a.surface.double_sided);
        assert_eq!(b.surface.alpha_cutoff, a.surface.alpha_cutoff);
        assert_eq!(b.surface.vertex_colors, a.surface.vertex_colors);
    }
    // Emission past 1 travels as the emissive strength.
    let factors = imported.surfaces[1].factors.unwrap();
    close(&factors.emissive, &[3.0, 1.5, 0.0]);
    assert!(matches!(factors.alpha, SourceAlpha::Mask { .. }));
}

#[test]
fn a_file_that_is_no_mesh_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("broken.mesh");
    std::fs::write(&source, b"not a mesh").unwrap();
    let glb = dir.path().join("broken.glb");
    let result = export_to(
        exporter_by_id("mesh.glb").unwrap(),
        dir.path(),
        &source,
        &glb,
        Overwrite::Refuse,
        &mut |_, _| {},
    );
    assert!(result.is_err());
    assert!(!glb.exists());
}
