//! What a material says of its surface, drawn and read back from the G-buffer:
//! each channel on its own, from the row's factors and from textures, and a
//! glTF file's metallic-roughness chart from the file to the texel.

mod drawn;

use drawn::{Drawn, Surface, SIZE};
use glam::Vec3;
use helio::Camera;
use helio_mats::MaterialRow;
use meshes_examples::v3_demo_common::box_mesh;

/// Patches a side of the charts, and texels a side of a patch.
const PATCHES: u32 = 4;
const PATCH: u32 = 16;

/// A camera whose view the front (+z) of a 2 m cube about the origin fills, a
/// chart's texel a pixel.
fn facing() -> Camera {
    let away = 3.0f32;
    Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, 1.0 + away),
        Vec3::ZERO,
        Vec3::Y,
        2.0 * (1.0 / away).atan(),
        1.0,
        0.1,
        100.0,
    )
}

/// A chart of `PATCHES` by `PATCHES` flat patches, each of the texel
/// `texel(column, row)`, rows down the image.
fn chart(texel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let side = PATCHES * PATCH;
    (0..side * side)
        .flat_map(|i| texel(i % side / PATCH, i / side / PATCH))
        .collect()
}

/// The surface at the middle of each patch: column, row, surface.
fn patches(surfaces: &[Surface]) -> Vec<(u32, u32, Surface)> {
    let pitch = SIZE / PATCHES;
    (0..PATCHES * PATCHES)
        .map(|k| {
            let (column, row) = (k % PATCHES, k / PATCHES);
            let (x, y) = (column * pitch + pitch / 2, row * pitch + pitch / 2);
            (column, row, surfaces[(y * SIZE + x) as usize])
        })
        .collect()
}

/// Channels of one metallic-roughness chart that no two agree in, nor a patch
/// in any with another: red up the columns, green down the rows, blue its own.
fn packed(column: u32, row: u32) -> [u8; 4] {
    let k = row * PATCHES + column;
    let [r, g, b] = [250 - 15 * k, 30 + 14 * k, 8 + 15 * ((k * 7 + 3) % 16)];
    [r as u8, g as u8, b as u8, 255]
}

fn unorm(byte: u8) -> f32 {
    f32::from(byte) / 255.0
}

/// Half an 8-bit step of the target, and the texel's filtering.
const STEP: f32 = 1.5 / 255.0;

fn near(what: &str, got: f32, want: f32, within: f32) {
    assert!((got - want).abs() <= within, "{what}: {got}, not {want}");
}

fn near3(what: &str, got: Vec3, want: Vec3, within: f32) {
    let off = (got - want).abs().max_element();
    assert!(off <= within, "{what}: {got}, not {want}");
}

/// A dielectric with a value of its own in every channel.
fn plain() -> MaterialRow {
    let mut row = MaterialRow::new([0.8, 0.5, 0.2, 1.0], 0.6, 0.25, [0.5, 1.0, 2.0], 1.5);
    row.flags &= !helio_mats::FLAG_HAS_NORMAL_MAP;
    row
}

/// The reflectance at normal incidence the metallic workflow makes of a
/// surface.
fn metallic_f0(albedo: Vec3, metallic: f32) -> Vec3 {
    Vec3::splat(0.04).lerp(albedo, metallic)
}

/// Every channel of `s` is `want`'s.
fn same(what: &str, s: &Surface, want: &Surface) {
    near3(&format!("{what}: albedo"), s.albedo, want.albedo, STEP);
    near3(&format!("{what}: normal"), s.normal, want.normal, 0.012);
    near(&format!("{what}: occlusion"), s.ao, want.ao, STEP);
    near(
        &format!("{what}: roughness"),
        s.roughness,
        want.roughness,
        STEP,
    );
    near(
        &format!("{what}: metalness"),
        s.metallic,
        want.metallic,
        STEP,
    );
    near3(&format!("{what}: F0"), s.f0, want.f0, STEP);
    let glow = want.emissive.max_element().max(0.01);
    near3(
        &format!("{what}: emission"),
        s.emissive,
        want.emissive,
        glow * 0.01,
    );
}

#[test]
fn each_channel_holds_its_own_input_and_no_other() {
    let Some(mut drawn) = Drawn::new(facing()) else {
        return;
    };
    let base = plain();
    let material = drawn.object(box_mesh([0.0; 3], [1.0; 3]), 1.8, base);
    let surface = Surface {
        albedo: Vec3::new(0.8, 0.5, 0.2),
        normal: Vec3::Z,
        ao: 1.0,
        roughness: 0.6,
        metallic: 0.25,
        f0: metallic_f0(Vec3::new(0.8, 0.5, 0.2), 0.25),
        emissive: Vec3::new(0.75, 1.5, 3.0),
        light: Vec3::ZERO,
    };
    drawn.settle(4);
    for (column, row, s) in patches(&drawn.surfaces()) {
        same(&format!("factors, patch {column} {row}"), &s, &surface);
    }

    // One texture at a time in the slot of one channel: that channel (and the
    // reflectance made from it) follows its chart, the others stay.
    let packed_chart = drawn.texture(PATCHES * PATCH, &chart(packed));
    // A tilt of its own a patch, toward +x along the columns and up the image
    // against the rows, in the texels of an OpenGL normal map.
    let slope = |k: u32| (k as f32 - 1.5) * 0.3;
    let tilt = move |column: u32, row: u32| {
        let (x, y) = (slope(column), -slope(row));
        Vec3::new(x, y, (1.0 - x * x - y * y).sqrt())
    };
    let normal_chart = drawn.texture(
        PATCHES * PATCH,
        &chart(|column, row| {
            let n = (tilt(column, row) * 0.5 + 0.5) * 255.0;
            [n.x.round() as u8, n.y.round() as u8, n.z.round() as u8, 255]
        }),
    );
    let rgb = |column, row| {
        let [r, g, b, _] = packed(column, row).map(unorm);
        Vec3::new(r, g, b)
    };
    type Wear = fn(&mut MaterialRow, u32);
    type Want<'a> = &'a dyn Fn(u32, u32, &mut Surface);
    let cases: [(&str, u32, Wear, Want); 5] = [
        (
            "base colour",
            packed_chart,
            |row, slot| row.tex_base_color = slot,
            &|c, r, s| {
                s.albedo *= rgb(c, r);
                s.f0 = metallic_f0(s.albedo, s.metallic);
            },
        ),
        (
            "normal",
            normal_chart,
            |row, slot| {
                row.tex_normal = slot;
                row.flags |= helio_mats::FLAG_HAS_NORMAL_MAP;
            },
            &|c, r, s| s.normal = tilt(c, r),
        ),
        (
            "occlusion",
            packed_chart,
            |row, slot| row.tex_occlusion = slot,
            // glTF's occlusion is red.
            &|c, r, s| s.ao = rgb(c, r).x,
        ),
        (
            "roughness and metalness",
            packed_chart,
            |row, slot| row.tex_roughness = slot,
            // Green and blue, each times its factor.
            &|c, r, s| {
                s.roughness = (0.6 * rgb(c, r).y).max(0.045);
                s.metallic = 0.25 * rgb(c, r).z;
                s.f0 = metallic_f0(s.albedo, s.metallic);
            },
        ),
        (
            "emission",
            packed_chart,
            |row, slot| row.tex_emissive = slot,
            &|c, r, s| s.emissive *= rgb(c, r),
        ),
    ];
    for (channel, slot, wear, want) in cases {
        let mut row = base;
        wear(&mut row, slot);
        drawn.wear(material, row);
        drawn.settle(4);
        for (column, line, s) in patches(&drawn.surfaces()) {
            let mut wanted = surface;
            want(column, line, &mut wanted);
            same(
                &format!("{channel} chart, patch {column} {line}"),
                &s,
                &wanted,
            );
        }
    }
}

/// A square of `gltf_chart`'s material: glTF's own frame (counter-clockwise,
/// UVs from the top left).
fn chart_gltf() -> String {
    let positions: [[f32; 3]; 4] = [
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let normals = [[0.0f32, 0.0, 1.0]; 4];
    let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut bytes: Vec<u8> = bytemuck::cast_slice(&positions).to_vec();
    bytes.extend_from_slice(bytemuck::cast_slice(&normals));
    bytes.extend_from_slice(bytemuck::cast_slice(&uvs));
    bytes.extend_from_slice(bytemuck::cast_slice(&indices));
    std::fs::write(folder().join("chart.bin"), &bytes).unwrap();
    serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
            "indices": 3, "material": 0
        }] }],
        "materials": [{ "name": "chart", "pbrMetallicRoughness": {
            "baseColorFactor": [0.9, 0.6, 0.3, 1.0],
            "metallicFactor": 0.8,
            "roughnessFactor": 0.9,
            "metallicRoughnessTexture": { "index": 0 }
        } }],
        "textures": [{ "source": 0 }],
        "images": [{ "uri": "chart.png" }],
        "buffers": [{ "uri": "chart.bin", "byteLength": bytes.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 48, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 96, "byteLength": 32 },
            { "buffer": 0, "byteOffset": 128, "byteLength": 12 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
              "min": [-1.0, -1.0, 1.0], "max": [1.0, 1.0, 1.0] },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR" }
        ]
    })
    .to_string()
}

/// This test's own folder.
fn folder() -> std::path::PathBuf {
    let folder = std::env::temp_dir().join(format!("gbuffer_chart_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// A glTF's metallic-roughness texture has roughness in green and metalness in
/// blue, each times its factor; red is nobody's here. Loaded from the file as
/// an import does, drawn, and read from the G-buffer.
#[test]
fn a_gltf_s_metallic_roughness_chart_is_decoded_by_channel() {
    let Some(mut drawn) = Drawn::new(facing()) else {
        return;
    };
    let folder = folder();
    let side = PATCHES * PATCH;
    image::RgbaImage::from_raw(side, side, chart(packed))
        .unwrap()
        .save(folder.join("chart.png"))
        .unwrap();
    std::fs::write(folder.join("chart.gltf"), chart_gltf()).unwrap();
    let loaded = helio_asset_compat::load_scene_file(folder.join("chart.gltf"));
    let _ = std::fs::remove_dir_all(&folder);
    let scene = loaded.expect("the chart loads");

    let source = &scene.materials[0];
    let packed_slot = source.textures.roughness_metallic.as_ref();
    let image = &scene.textures[packed_slot.expect("the packed texture").texture_index];
    // Data, not colour: an sRGB read would bend both channels.
    assert_eq!(image.format, wgpu::TextureFormat::Rgba8Unorm);
    assert!(source.textures.occlusion.is_none(), "the file names none");
    let slot = drawn.texture(image.width, &image.data);
    let mut row = MaterialRow::from(source.gpu);
    row.tex_roughness = slot;
    let mesh = helio_mesh_api::MeshUpload {
        vertices: scene.meshes[0].vertices.clone(),
        indices: scene.meshes[0].indices.clone(),
    };
    drawn.object(mesh, 1.8, row);
    drawn.settle(4);

    let albedo = Vec3::new(0.9, 0.6, 0.3);
    for (column, line, s) in patches(&drawn.surfaces()) {
        let [_, green, blue, _] = packed(column, line).map(unorm);
        let metallic = 0.8 * blue;
        let wanted = Surface {
            albedo,
            normal: Vec3::Z,
            ao: 1.0,
            roughness: 0.9 * green,
            metallic,
            f0: metallic_f0(albedo, metallic),
            emissive: Vec3::ZERO,
            light: Vec3::ZERO,
        };
        same(&format!("patch {column} {line}"), &s, &wanted);
    }
}
