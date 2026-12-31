use std::path::Path;
use std::sync::Arc;

use glam::{DMat4, DQuat, DVec3, Vec3};
use helio_mats::TextureTransform;
use helio_mesh_api::{MeshUpload, PackedVertex};

mod remesh;

use super::sample::to_linear;
use super::*;
use crate::mesh_cache::content_id_for_bytes;

fn colour(rgb: [f32; 3]) -> ImportedSurfaceMaterial {
    ImportedSurfaceMaterial {
        base_color: [rgb[0], rgb[1], rgb[2], 1.0],
        ..Default::default()
    }
}

fn flat(rgb: [f32; 3]) -> Arc<Material> {
    Arc::new(Material::Known(Box::new(Surface::flat(colour(rgb)))))
}

/// The engine's cube.
fn cube() -> Arc<MeshAssetUpload> {
    let asset = crate::mesh_files::load_mesh_asset_upload(Path::new("SM_Cube"));
    Arc::new(asset.expect("embedded"))
}

fn source(mesh: &Arc<MeshAssetUpload>, material: &Arc<Material>, placement: DMat4) -> Source {
    Source {
        geometry: Geometry::Static(mesh.clone()),
        materials: vec![material.clone(); mesh.material_slots.len().max(1)],
        placement,
        owners: Owners::One(0),
    }
}

/// The cube scaled so that it is `size` metres, at `at`.
fn placed(size: DVec3, at: DVec3) -> DMat4 {
    let bounds = cube().bounds;
    let own = DVec3::from_array(std::array::from_fn(|a| {
        f64::from(bounds.max[a] - bounds.min[a])
    }));
    DMat4::from_scale_rotation_translation(size / own, DQuat::IDENTITY, at)
}

/// `side` by `side` boxes of three colours on a square.
fn city(side: usize) -> Vec<Source> {
    let mesh = cube();
    let materials = [flat([0.8, 0.1, 0.1]), flat([0.1, 0.8, 0.1]), flat([0.1; 3])];
    (0..side * side)
        .map(|i| {
            let (x, z) = (i % side, i / side);
            let height = 10.0 + (i * 7 % 13) as f64;
            let size = DVec3::new(12.0, height, 12.0);
            let at = DVec3::new(x as f64 * 30.0, height * 0.5, z as f64 * 30.0);
            source(&mesh, &materials[i % 3], placed(size, at))
        })
        .collect()
}

fn settings(error: f32, max_triangles: u32) -> BakeSettings {
    BakeSettings {
        error,
        max_triangles,
        max_atlas: 1024,
        metres_per_texel: 1.0,
    }
}

fn triangles(mesh: &MeshUpload) -> Vec<[PackedVertex; 3]> {
    let triangles = mesh.indices.as_chunks::<3>().0.iter();
    triangles
        .map(|t| t.map(|i| mesh.vertices[i as usize]))
        .collect()
}

/// A sphere of radius `radius` with a UV around and up it.
fn sphere(radius: f32, rings: u32) -> Arc<MeshAssetUpload> {
    let around = rings * 2;
    let mut geometry = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let (sin, cos) = (v * std::f32::consts::PI).sin_cos();
        for s in 0..=around {
            let u = s as f32 / around as f32;
            let (z, x) = ((u % 1.0) * std::f32::consts::TAU).sin_cos();
            let n = [x * sin, cos, z * sin];
            geometry.vertices.push(PackedVertex::from_components(
                n.map(|c| c * radius),
                n,
                [u, v],
                [-z, 0.0, x],
                1.0,
            ));
        }
    }
    let row = around + 1;
    for r in 0..rings {
        for s in 0..around {
            let a = r * row + s;
            let (b, c, d) = (a + 1, a + row, a + row + 1);
            if r > 0 {
                geometry.indices.extend([a, b, c]);
            }
            if r + 1 < rings {
                geometry.indices.extend([b, d, c]);
            }
        }
    }
    let bounds = MeshLocalBounds::from_geometry(&geometry).unwrap();
    Arc::new(MeshAssetUpload {
        geometry,
        bounds,
        ..Default::default()
    })
}

/// The farthest a point of `from` is from the surface of `to`, by comparing
/// each with all.
fn farthest(from: &MeshUpload, to: &MeshUpload) -> f32 {
    let to: Vec<[Vec3; 3]> = triangles(to)
        .iter()
        .map(|t| t.map(|v| Vec3::from(v.position)))
        .collect();
    let near = |p: Vec3| {
        let distances = to.iter().map(|&[a, b, c]| distance(p, a, b, c));
        distances.fold(f32::MAX, f32::min)
    };
    let mut worst = 0.0f32;
    for t in triangles(from) {
        let [a, b, c] = t.map(|v| Vec3::from(v.position));
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.3, 0.3), (0.5, 0.2)] {
            worst = worst.max(near(a + (b - a) * u + (c - a) * v));
        }
    }
    worst
}

fn distance(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let n = (b - a).cross(c - a).normalize_or_zero();
    let onto = p - n * (p - a).dot(n);
    let inside = [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(s, e)| (e - s).cross(onto - s).dot(n) >= 0.0);
    if inside && n != Vec3::ZERO {
        return (p - onto).length();
    }
    [(a, b), (b, c), (c, a)]
        .iter()
        .map(|&(s, e)| {
            let t = ((p - s).dot(e - s) / (e - s).length_squared()).clamp(0.0, 1.0);
            (p - s - (e - s) * t).length()
        })
        .fold(f32::MAX, f32::min)
}

fn texel(image: &Image, uv: [f32; 2]) -> [u8; 4] {
    let x = ((uv[0] * image.width as f32) as u32).min(image.width - 1);
    let y = ((uv[1] * image.height as f32) as u32).min(image.height - 1);
    image.rgba[((y * image.width + x) * 4) as usize..][..4]
        .try_into()
        .unwrap()
}

/// The area-weighted mean base colour, as light, over the surface.
fn mean_colour(stand_in: &StandIn) -> [f64; 3] {
    let atlas = stand_in.atlas.as_ref().unwrap();
    let mut sum = [0.0f64; 3];
    let mut area = 0.0;
    for t in triangles(&stand_in.mesh.geometry) {
        let [a, b, c] = t.map(|v| Vec3::from(v.position));
        let part = f64::from((b - a).cross(c - a).length());
        const STEPS: u32 = 16;
        let mut samples = Vec::new();
        for i in 0..STEPS {
            for j in 0..STEPS - i {
                let step = STEPS as f32;
                samples.push([(i as f32 + 0.33) / step, (j as f32 + 0.33) / step]);
            }
        }
        for &[u, v] in &samples {
            let uv: [f32; 2] = std::array::from_fn(|k| {
                let [a, b, c] = t.map(|v| v.tex_coords0[k]);
                a + (b - a) * u + (c - a) * v
            });
            let rgba = texel(&atlas.base_color, uv);
            for (sum, byte) in sum.iter_mut().zip(rgba) {
                let light = to_linear(f32::from(byte) / 255.0);
                *sum += f64::from(light) * part / samples.len() as f64;
            }
        }
        area += part;
    }
    sum.map(|it| it / area)
}

/// Black and white squares, in sRGB.
fn checker(side: u32) -> Arc<Image> {
    let rgba = (0..side * side)
        .flat_map(|i| {
            let white = (i % side / 4 + i / side / 4).is_multiple_of(2);
            let value = if white { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect();
    Arc::new(Image {
        width: side,
        height: side,
        rgba,
    })
}

fn textured(image: Arc<Image>, scale: f32) -> Arc<Material> {
    let mut surface = Surface::flat(colour([1.0; 3]));
    surface.base_color = Some(Layer {
        image,
        transform: TextureTransform {
            scale: [scale; 2],
            ..TextureTransform::IDENTITY
        },
    });
    Arc::new(Material::Known(Box::new(surface)))
}

#[test]
fn a_city_of_boxes_becomes_one_mesh_with_one_small_atlas() {
    let sources = city(12);
    let out = bake(&sources, &settings(1.0, 20_000)).unwrap();
    assert!(out.left_out.is_empty());
    assert_eq!(out.mesh.sections.len(), 1);
    assert_eq!(out.mesh.material_slots.len(), 1);
    assert_eq!(out.mesh.geometry.indices.len() / 3, 144 * 12);
    assert!(out.error <= 1.0, "{}", out.error);
    let atlas = out.atlas.as_ref().unwrap();
    // Three constant colours share three small blocks.
    assert!(atlas.base_color.width <= 32 && atlas.base_color.height <= 32);
    assert!(atlas.normal.is_none() && atlas.emissive.is_none());
    let bounds = out.mesh.bounds;
    assert!((bounds.min[0] + 6.0).abs() < 0.01 && (bounds.max[0] - 336.0).abs() < 0.01);
    assert!(bounds.min[1].abs() < 0.01 && (bounds.max[1] - 22.0).abs() < 0.01);
}

/// A closed round mesh whose corners are all shared.
fn pebble() -> Arc<MeshAssetUpload> {
    let ball = sphere(5.0, 8);
    let mut first = std::collections::HashMap::new();
    let mut geometry = ball.geometry.clone();
    for index in &mut geometry.indices {
        let at = geometry.vertices[*index as usize].position;
        let key = at.map(|c| (c * 1000.0).round() as i32);
        *index = *first.entry(key).or_insert(*index);
    }
    Arc::new(MeshAssetUpload {
        geometry,
        bounds: ball.bounds,
        ..Default::default()
    })
}

#[test]
fn equal_round_things_under_a_limit_do_not_all_go() {
    let ball = pebble();
    let sources: Vec<Source> = (0..100)
        .map(|i| {
            let at = DVec3::new(f64::from(i % 10) * 40.0, 5.0, f64::from(i / 10) * 40.0);
            source(&ball, &flat([0.5; 3]), DMat4::from_translation(at))
        })
        .collect();
    // Room for four triangles each.
    let out = bake(&sources, &settings(0.1, 400)).unwrap();
    let kept = out.mesh.geometry.indices.len() / 3;
    assert!(kept <= 400, "{kept}");
    let mut left: Vec<[i32; 2]> = triangles(&out.mesh.geometry)
        .iter()
        .map(|t| [0, 2].map(|a| (t[0].position[a] / 40.0).round() as i32))
        .collect();
    left.sort_unstable();
    left.dedup();
    // Most are still there, none went in a simplification.
    assert!(left.len() >= 90, "{} balls, {kept} triangles", left.len());
}

#[test]
fn a_limit_under_what_one_box_has_is_still_met() {
    let at = placed(DVec3::splat(10.0), DVec3::ZERO);
    let out = bake(&[source(&cube(), &flat([0.5; 3]), at)], &settings(0.1, 6)).unwrap();
    let kept = out.mesh.geometry.indices.len() / 3;
    assert!(kept <= 6, "{kept}");
}

#[test]
fn hard_edged_meshes_are_smoothed_to_meet_the_limit() {
    // Every triangle with corners of its own: no edge can collapse as it is.
    let round = sphere(20.0, 24);
    let mut faceted = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    for t in triangles(&round.geometry) {
        let [a, b, c] = t.map(|v| Vec3::from(v.position));
        let n = (b - a).cross(c - a).normalize().to_array();
        for mut v in t {
            let flat = PackedVertex::from_components(v.position, n, [0.0; 2], [1.0, 0.0, 0.0], 1.0);
            (v.normal, v.tex_coords0) = (flat.normal, flat.tex_coords0);
            faceted.indices.push(faceted.vertices.len() as u32);
            faceted.vertices.push(v);
        }
    }
    let faceted = Arc::new(MeshAssetUpload {
        geometry: faceted,
        ..Default::default()
    });
    let paint = flat([0.5; 3]);
    let apart = DMat4::from_translation(DVec3::X * 100.0);
    let out = bake(
        &[
            source(&faceted, &paint, DMat4::IDENTITY),
            source(&faceted, &paint, apart),
        ],
        &settings(0.01, 300),
    )
    .unwrap();
    let kept = out.mesh.geometry.indices.len() / 3;
    assert!(kept <= 300 && kept > 50, "{kept}");
    assert!(out.error < 8.0, "{}", out.error);
    // Both are still there.
    let bounds = out.mesh.bounds;
    assert!(bounds.min[0] < -10.0 && bounds.max[0] > 110.0, "{bounds:?}");
}

#[test]
fn the_surface_moves_no_more_than_the_error() {
    let ball = sphere(20.0, 28);
    let at = DMat4::from_translation(DVec3::new(100.0, 20.0, 100.0));
    let mut moved = ball.geometry.clone();
    for v in &mut moved.vertices {
        v.position = at
            .transform_point3(Vec3::from(v.position).as_dvec3())
            .as_vec3()
            .to_array();
    }
    let sources = [source(&ball, &flat([0.5; 3]), at)];
    for error in [0.4, 1.5] {
        let out = bake(&sources, &settings(error, 20_000)).unwrap();
        let kept = out.mesh.geometry.indices.len() / 3;
        assert!(
            kept * 2 < ball.geometry.indices.len() / 3,
            "{error}: {kept}"
        );
        let off = farthest(&moved, &out.mesh.geometry).max(farthest(&out.mesh.geometry, &moved));
        assert!(off <= error * 1.05, "{error}: {off}");
        assert!(out.error <= error && off <= out.error * 1.2 + 1e-3);
    }
}

#[test]
fn what_is_smaller_than_the_error_is_left_away() {
    let mut sources = city(2);
    let pebble = placed(DVec3::splat(0.5), DVec3::new(100.0, 0.0, 100.0));
    sources.push(source(&cube(), &flat([1.0; 3]), pebble));
    let out = bake(&sources, &settings(1.0, 20_000)).unwrap();
    assert_eq!(out.left_out, vec![(4, Why::TooSmall)]);
    assert_eq!(out.mesh.geometry.indices.len() / 3, 4 * 12);
}

#[test]
fn the_mean_colour_is_kept() {
    // A wall of a fine checker, tiled, beside two constant boxes.
    let wall = textured(checker(256), 5.0);
    let mesh = cube();
    let size = DVec3::splat(40.0);
    let sources = [
        source(&mesh, &wall, placed(size, DVec3::ZERO)),
        source(
            &mesh,
            &flat([0.9, 0.2, 0.1]),
            placed(size, DVec3::X * 100.0),
        ),
    ];
    let out = bake(&sources, &settings(1.0, 20_000)).unwrap();
    let mean = mean_colour(&out);
    let wanted = [0.7, 0.35, 0.3];
    for (got, wanted) in mean.iter().zip(wanted) {
        assert!((got - wanted).abs() < 0.02, "{mean:?}");
    }
}

#[test]
fn textures_are_baked_at_the_resolution_of_the_distance() {
    let mesh = cube();
    let wall = textured(checker(512), 1.0);
    let sources = [source(
        &mesh,
        &wall,
        placed(DVec3::splat(40.0), DVec3::ZERO),
    )];
    let side = |metres_per_texel| {
        let fine = BakeSettings {
            metres_per_texel,
            ..settings(1.0, 20_000)
        };
        bake(&sources, &fine)
            .unwrap()
            .atlas
            .unwrap()
            .base_color
            .width
    };
    assert!(side(0.5) >= side(4.0) * 4, "{} {}", side(0.5), side(4.0));
    // A limit shrinks the charts, and an atlas too small for any is an error.
    let small = BakeSettings {
        max_atlas: 64,
        ..settings(1.0, 20_000)
    };
    let atlas = bake(&sources, &small).unwrap().atlas.unwrap();
    assert!(atlas.base_color.width <= 64 && atlas.base_color.height <= 64);
    let none = BakeSettings {
        max_atlas: 4,
        ..small
    };
    assert!(matches!(
        bake(&sources, &none),
        Err(BakeError::AtlasTooSmall(4))
    ));
}

#[test]
fn normal_roughness_and_glow_reach_the_atlas() {
    let one = |rgba: [u8; 4]| {
        Some(Layer {
            image: Arc::new(Image {
                width: 1,
                height: 1,
                rgba: rgba.to_vec(),
            }),
            transform: TextureTransform::IDENTITY,
        })
    };
    let mut surface = Surface::flat(ImportedSurfaceMaterial {
        roughness: 0.5,
        metallic: 1.0,
        emissive: [1.0, 0.0, 0.0],
        emissive_intensity: 4.0,
        ..colour([1.0; 3])
    });
    surface.normal = one([255, 128, 128, 255]);
    surface.roughness_metallic = one([0, 255, 51, 255]);
    surface.occlusion = one([102, 0, 0, 255]);
    let sources = [source(
        &cube(),
        &Arc::new(Material::Known(Box::new(surface))),
        placed(DVec3::splat(10.0), DVec3::ZERO),
    )];
    let out = bake(&sources, &settings(1.0, 20_000)).unwrap();
    let atlas = out.atlas.unwrap();
    let uv = out.mesh.geometry.vertices[0].tex_coords0;
    assert_eq!(texel(&atlas.orm, uv), [102, 128, 51, 255]);
    let normal = texel(atlas.normal.as_ref().unwrap(), uv);
    assert!(
        normal[0] > 250 && normal[1].abs_diff(128) <= 1,
        "{normal:?}"
    );
    assert_eq!(
        texel(atlas.emissive.as_ref().unwrap(), uv),
        [255, 0, 0, 255]
    );
    let slot = out.mesh.material_slots[0].surface;
    assert_eq!(slot.emissive_intensity, 4.0);
    assert!(slot.emissive_lights_scene);
}

#[test]
fn the_order_of_the_objects_does_not_change_a_byte() {
    let mut sources = city(8);
    let wall = textured(checker(64), 3.0);
    let ball = sphere(8.0, 20);
    for i in 0..5 {
        let at = DMat4::from_translation(DVec3::new(f64::from(i) * 40.0, 8.0, -50.0));
        sources.push(source(&ball, &wall, at));
    }
    let bytes = |sources: &[Source], limit| {
        let out = bake(sources, &settings(0.5, limit)).unwrap();
        let id = content_id_for_bytes(&out.mesh.geometry);
        let atlas = out.atlas.unwrap();
        let mut bytes = crate::mesh_cache::encode_asset(&out.mesh, id);
        bytes.extend(&atlas.base_color.rgba);
        bytes.extend(&atlas.orm.rgba);
        bytes
    };
    // Within the limit and far over it.
    for limit in [20_000, 500] {
        let first = bytes(&sources, limit);
        assert_eq!(bytes(&sources, limit), first);
        let mut shuffled = sources.clone();
        shuffled.reverse();
        shuffled.rotate_left(17);
        // The same content in other allocations.
        for it in shuffled.iter_mut().step_by(3) {
            let Geometry::Static(mesh) = &it.geometry else {
                unreachable!()
            };
            it.geometry = Geometry::Static(Arc::new((**mesh).clone()));
        }
        assert_eq!(bytes(&shuffled, limit), first);
    }
}

#[test]
fn a_stand_in_is_input_for_a_larger_square() {
    let child = bake(&city(6), &settings(1.0, 20_000)).unwrap();
    let parents: Vec<Source> = (0..4)
        .map(|i| {
            let at = DVec3::new(f64::from(i % 2) * 512.0, 0.0, f64::from(i / 2) * 512.0);
            child.as_source(DMat4::from_translation(at), 0).unwrap()
        })
        .collect();
    let parent = bake(&parents, &settings(2.0, 20_000)).unwrap();
    assert!(parent.left_out.is_empty());
    assert_eq!(
        parent.mesh.geometry.indices.len(),
        child.mesh.geometry.indices.len() * 4
    );
    assert!(parent.mesh.bounds.max[0] > 512.0);
    let (of_child, of_parent) = (mean_colour(&child), mean_colour(&parent));
    for (a, b) in of_child.iter().zip(of_parent) {
        assert!((a - b).abs() < 0.01, "{of_child:?} {of_parent:?}");
    }
    // Twice up: the colours of the city are still there.
    let top = parent.as_source(DMat4::IDENTITY, 0).unwrap();
    let top = bake(&[top], &settings(4.0, 20_000)).unwrap();
    for (a, b) in of_child.iter().zip(mean_colour(&top)) {
        assert!((a - b).abs() < 0.02);
    }
    assert!(
        bake(&[], &settings(1.0, 10))
            .unwrap()
            .as_source(DMat4::IDENTITY, 0)
            .is_none()
    );
}

#[test]
fn a_mirrored_object_faces_outwards() {
    let ball = sphere(5.0, 12);
    let at = DVec3::new(50.0, 0.0, 0.0);
    for scale in [
        DVec3::ONE,
        DVec3::new(-1.0, 1.0, 1.0),
        DVec3::new(2.0, -1.0, 1.0),
    ] {
        let placement = DMat4::from_scale_rotation_translation(scale, DQuat::IDENTITY, at);
        let out = bake(
            &[source(&ball, &flat([0.5; 3]), placement)],
            &settings(0.0, 20_000),
        )
        .unwrap();
        for t in triangles(&out.mesh.geometry) {
            let [a, b, c] = t.map(|v| Vec3::from(v.position));
            let outward = (a + b + c) / 3.0 - at.as_vec3();
            let face = (b - a).cross(c - a);
            // The test's sphere winds as `outward`.
            assert!(face.dot(outward) > 0.0, "{scale:?}");
            for v in t {
                assert!(Vec3::from(v.unpacked_normal()).dot(outward) > 0.0);
            }
        }
        let signs = triangles(&out.mesh.geometry)[0].map(|v| v.bitangent_sign());
        let wanted = if scale.x * scale.y * scale.z < 0.0 {
            -1.0
        } else {
            1.0
        };
        assert_eq!(signs, [wanted; 3]);
    }
}

#[test]
fn an_object_larger_than_a_square_is_whole() {
    let size = DVec3::new(3000.0, 10.0, 3000.0);
    let ground = placed(size, DVec3::new(1400.0, -5.0, 1400.0));
    let out = bake(
        &[source(&cube(), &flat([0.3; 3]), ground)],
        &settings(1.0, 20_000),
    )
    .unwrap();
    assert!((out.mesh.bounds.max[0] - 2900.0).abs() < 0.01);
    assert!((out.mesh.bounds.min[0] + 100.0).abs() < 0.01);
}

#[test]
fn what_cannot_be_baked_is_left_out_with_its_reason() {
    let mesh = cube();
    let here = placed(DVec3::splat(10.0), DVec3::ZERO);
    let other = |material: Material| source(&mesh, &Arc::new(material), here);
    let mut unbound = source(&mesh, &flat([1.0; 3]), here);
    unbound.materials.clear();
    let mut skinned = source(&mesh, &flat([1.0; 3]), here);
    skinned.geometry = Geometry::Skinned;
    let flattened = placed(DVec3::new(10.0, 0.0, 10.0), DVec3::ZERO);
    let sources = [
        other(Material::Animated),
        other(Material::Unknown),
        unbound,
        skinned,
        source(&mesh, &flat([1.0; 3]), flattened),
        source(&Arc::new(MeshAssetUpload::default()), &flat([1.0; 3]), here),
    ];
    let out = bake(&sources, &settings(1.0, 20_000)).unwrap();
    let why: Vec<Why> = out.left_out.iter().map(|it| it.1).collect();
    use Why::*;
    assert_eq!(
        why,
        [
            Animated,
            UnknownMaterial,
            UnknownMaterial,
            Skinned,
            BrokenPlacement,
            BrokenMesh
        ]
    );
    assert!(out.atlas.is_none() && out.mesh.geometry.indices.is_empty());
    assert!(out.mesh.bounds.is_empty);
}

#[test]
#[ignore = "a measurement: prints the time and size of large bakes"]
fn measure_large_bakes() {
    let run = |name: &str, sources: &[Source], settings: &BakeSettings| {
        let start = std::time::Instant::now();
        let out = bake(sources, settings).unwrap();
        let time = start.elapsed().as_secs_f32();
        let atlas = out.atlas.as_ref().unwrap();
        for axis in 0..3 {
            let part = remesh::covered(sources, &out, axis, 2.0);
            println!("{name}: axis {axis} covered {:.1} %", part * 100.0);
        }
        println!(
            "{name}: {:.2} s, {} triangles, {} vertices, atlas {}x{}, error {:.2} m",
            time,
            out.mesh.geometry.indices.len() / 3,
            out.mesh.geometry.vertices.len(),
            atlas.base_color.width,
            atlas.base_color.height,
            out.error,
        );
    };
    let which = std::env::var("BAKE_CASE").unwrap_or_default();
    // 12,500 boxes.
    if which != "ball" {
        let mut boxes = city(112);
        boxes.truncate(12_500);
        run("12,500 boxes", &boxes, &settings(2.0, 20_000));
    }
    if which != "boxes" {
        let ball = sphere(100.0, 512);
        let one = [source(
            &ball,
            &textured(checker(1024), 8.0),
            DMat4::IDENTITY,
        )];
        println!("{} triangles in", ball.geometry.indices.len() / 3);
        run("one sphere", &one, &settings(0.5, 20_000));
    }
}

/// The numbers of the objects that `stand_in` has triangles of.
fn owners(stand_in: &StandIn) -> Vec<u32> {
    let count = stand_in.mesh.geometry.indices.len() / 3;
    assert_eq!(stand_in.owners.len(), count);
    let mut owners = stand_in.owners.clone();
    owners.sort_unstable();
    owners.dedup();
    owners
}

/// The objects of `city`, each with its number.
fn numbered(mut sources: Vec<Source>) -> Vec<Source> {
    for (number, source) in sources.iter_mut().enumerate() {
        source.owners = Owners::One(number as u32);
    }
    sources
}

#[test]
fn an_object_can_be_taken_out_of_a_stand_in_and_of_a_larger_one() {
    let child = bake(&numbered(city(4)), &settings(1.0, 20_000)).unwrap();
    assert_eq!(owners(&child), (0..16).collect::<Vec<_>>());
    let parents = [3, 19].map(|first| {
        let at = DVec3::new(f64::from(first / 16) * 512.0, 0.0, 0.0);
        child.as_source(DMat4::from_translation(at), first)
    });
    let parents: Vec<Source> = parents.into_iter().flatten().collect();
    let parent = bake(&parents, &settings(1.0, 20_000)).unwrap();
    assert_eq!(owners(&parent), (3..35).collect::<Vec<_>>());

    // The box in the second place of the first row, in the second city.
    let gone = 19 + 1;
    let left = without(parent.mesh.clone(), &parent.owners, |it| it == gone);
    let all = triangles(&parent.mesh.geometry);
    let is_in_it = |t: &[PackedVertex; 3]| {
        let at = t.iter().map(|v| Vec3::from(v.position)).sum::<Vec3>() / 3.0;
        (at.x - (512.0 + 30.0)).abs() < 7.0 && at.z.abs() < 7.0
    };
    let wanted: Vec<_> = all.iter().filter(|t| !is_in_it(t)).copied().collect();
    assert_eq!(wanted.len(), all.len() - 12);
    let positions = |all: &[[PackedVertex; 3]]| {
        let mut all: Vec<_> = all
            .iter()
            .map(|t| t.map(|v| v.position.map(f32::to_bits)))
            .collect();
        all.sort_unstable();
        all
    };
    assert_eq!(positions(&triangles(&left.geometry)), positions(&wanted));
    assert_eq!(left.sections[0].index_count as usize, wanted.len() * 3);
    assert_eq!(left.material_slots.len(), parent.mesh.material_slots.len());
    let none = without(parent.mesh, &parent.owners, |_| true);
    assert!(none.geometry.indices.is_empty() && none.sections.is_empty());
}

/// Where one surface goes round everything, each part of it is of what it is on.
#[test]
fn a_merged_surface_knows_what_it_is_round() {
    let out = bake(&numbered(city(8)), &settings(1.0, 400)).unwrap();
    assert!(out.mesh.geometry.indices.len() / 3 <= 400);
    assert_eq!(owners(&out).len(), 64);
    for (triangle, owner) in triangles(&out.mesh.geometry).iter().zip(&out.owners) {
        let at = triangle
            .iter()
            .map(|v| Vec3::from(v.position))
            .sum::<Vec3>()
            / 3.0;
        let of = Vec3::new((owner % 8) as f32 * 30.0, at.y, (owner / 8) as f32 * 30.0);
        // The boxes are 30 m apart: in the middle between four it is 21 m.
        assert!(at.distance(of) < 22.0, "{at} is of {owner}");
    }
}

/// `half` of the picture is there, in stripes too thin for the atlas.
fn stripes(half: bool) -> Arc<Material> {
    let texel = |i: u32| {
        let is_there = !half || i.is_multiple_of(2);
        [40, 200, 40, if is_there { 255 } else { 0 }]
    };
    let image = Arc::new(Image {
        width: 256,
        height: 256,
        rgba: (0..256 * 256).flat_map(texel).collect(),
    });
    let Material::Known(surface) = &*textured(image, 1.0) else {
        unreachable!();
    };
    let mut surface = surface.clone();
    surface.values.alpha_cutoff = Some(0.5);
    Arc::new(Material::Known(surface))
}

#[test]
fn leaves_keep_their_holes_and_panes_are_solid() {
    let mesh = cube();
    let mut glass = colour([0.2, 0.2, 0.9]);
    glass.alpha = 0.3;
    let glass = Arc::new(Material::Known(Box::new(Surface::flat(glass))));
    let at = |x: f64| placed(DVec3::splat(20.0), DVec3::new(x, 0.0, 0.0));
    let sources = numbered(vec![
        source(&mesh, &stripes(true), at(0.0)),
        source(&mesh, &glass, at(30.0)),
    ]);
    let out = bake(&sources, &settings(0.5, 20_000)).unwrap();
    assert!(out.left_out.is_empty());
    let cutoffs = out.mesh.material_slots.iter();
    let cutoffs: Vec<_> = cutoffs.map(|slot| slot.surface.alpha_cutoff).collect();
    assert_eq!(cutoffs, [None, Some(HOLES)]);
    let image = &out.atlas.as_ref().unwrap().base_color;
    let part = |number: usize| {
        let section = out.mesh.sections[number];
        let first = section.first_index as usize / 3;
        let all = triangles(&out.mesh.geometry);
        all[first..first + section.index_count as usize / 3].to_vec()
    };
    assert_eq!((part(0).len(), part(1).len()), (12, 12));
    assert!(
        part(0)
            .iter()
            .flatten()
            .all(|v| texel(image, v.tex_coords0)[3] == 255)
    );
    // As much is left as the holes leave, in whole texels.
    let (mut there, mut all) = (0, 0);
    for t in part(1) {
        for i in 1..40 {
            for j in 1..40 - i {
                let weights = [i, j, 40 - i - j].map(|it| it as f32 / 40.0);
                let uv = [0, 1].map(|axis| {
                    (0..3)
                        .map(|c| t[c].tex_coords0[axis] * weights[c])
                        .sum::<f32>()
                });
                let alpha = texel(image, uv)[3];
                assert!(alpha == 0 || alpha == 255);
                there += usize::from(alpha == 255);
                all += 1;
            }
        }
    }
    let left = there as f32 / all as f32;
    assert!((left - 0.5).abs() < 0.08, "{left}");

    // Up to the next size, and in one surface round all: that is closed.
    let top = bake(
        &[out.as_source(DMat4::IDENTITY, 0).unwrap()],
        &settings(0.5, 20_000),
    );
    assert_eq!(top.unwrap().mesh.sections.len(), 2);
    let crowd: Vec<Source> = (0..400)
        .map(|i| {
            let at = DVec3::new(f64::from(i % 20) * 8.0, 0.0, f64::from(i / 20) * 8.0);
            source(&mesh, &stripes(true), placed(DVec3::splat(7.0), at))
        })
        .collect();
    let closed = bake(&crowd, &settings(0.5, 300)).unwrap();
    assert_eq!(closed.mesh.sections.len(), 1);
    assert_eq!(closed.mesh.material_slots[0].surface.alpha_cutoff, None);
    let texels = &closed.atlas.unwrap().base_color.rgba;
    assert!(texels.chunks(4).all(|it| it[3] == 255 || it[..3] == [0; 3]));
}
