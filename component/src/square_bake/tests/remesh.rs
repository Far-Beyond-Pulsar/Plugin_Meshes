//! Squares over their triangle limit: one surface round everything.

use super::*;
use crate::square_bake::shell;
use crate::square_bake::voxels::{Limit, Voxels};

/// Every source triangle in the square's space.
fn placed_triangles(sources: &[Source]) -> Vec<[Vec3; 3]> {
    let mut out = Vec::new();
    for it in sources {
        let Geometry::Static(mesh) = &it.geometry else {
            continue;
        };
        out.extend(triangles(&mesh.geometry).iter().map(|t| {
            t.map(|v| {
                let p = Vec3::from(v.position).as_dvec3();
                it.placement.transform_point3(p).as_vec3()
            })
        }));
    }
    out
}

fn positions(mesh: &MeshUpload) -> Vec<[Vec3; 3]> {
    let triangles = triangles(mesh);
    triangles
        .iter()
        .map(|t| t.map(|v| Vec3::from(v.position)))
        .collect()
}

/// The pixels of `size` metres whose centre the triangles cover, seen along
/// `axis`.
fn pixels(triangles: &[[Vec3; 3]], axis: usize, size: f32) -> std::collections::HashSet<[i32; 2]> {
    let mut out = std::collections::HashSet::new();
    for t in triangles {
        let [a, b, c] = t.map(|p| {
            glam::Vec2::new(p[(axis + 1) % 3], p[(axis + 2) % 3]) / size - glam::Vec2::splat(0.5)
        });
        let whole = (b - a).perp_dot(c - a);
        if whole.abs() < 1e-9 {
            continue;
        }
        let (low, high) = (a.min(b).min(c).ceil(), a.max(b).max(c).floor());
        for y in low.y as i32..=high.y as i32 {
            for x in low.x as i32..=high.x as i32 {
                let p = glam::Vec2::new(x as f32, y as f32);
                let parts = [(b, c), (c, a), (a, b)].map(|(s, e)| (s - p).perp_dot(e - p) / whole);
                if parts.iter().all(|&it| it >= -1e-4) {
                    out.insert([x, y]);
                }
            }
        }
    }
    out
}

/// The part of what the sources cover that the stand-in covers too, seen along
/// `axis`.
pub(super) fn covered(sources: &[Source], out: &StandIn, axis: usize, size: f32) -> f32 {
    let wanted = pixels(&placed_triangles(sources), axis, size);
    let got = pixels(&positions(&out.mesh.geometry), axis, size);
    assert!(!wanted.is_empty());
    wanted.intersection(&got).count() as f32 / wanted.len() as f32
}

fn count(out: &StandIn) -> usize {
    out.mesh.geometry.indices.len() / 3
}

#[test]
fn a_dense_town_over_its_limit_keeps_its_silhouettes() {
    let sources = city(20);
    let out = bake(&sources, &settings(1.0, 1200)).unwrap();
    assert!(count(&out) <= 1200, "{}", count(&out));
    assert!(out.left_out.is_empty());
    // From above and from both sides.
    for axis in 0..3 {
        let part = covered(&sources, &out, axis, 2.0);
        assert!(part > 0.95, "axis {axis}: {part}");
    }
    // The gaps of 18 m that are closed count as error, and no more than they.
    assert!(out.error > 1.0 && out.error < 25.0, "{}", out.error);
}

#[test]
fn a_limit_under_one_box_is_still_met_by_many_objects() {
    let sources = city(4);
    let out = bake(&sources, &settings(1.0, 8)).unwrap();
    assert!(count(&out) <= 8 && count(&out) > 0, "{}", count(&out));
    assert!(out.left_out.is_empty());
    // Under what any closed surface has, the error still says how much is off.
    for limit in [0, 3] {
        let out = bake(&sources, &settings(1.0, limit)).unwrap();
        assert!(count(&out) <= limit as usize && out.error.is_finite());
    }
}

/// A flat square of side one with nothing behind it, across `axis`.
fn sheet(axis: usize) -> Arc<MeshAssetUpload> {
    let (u, v) = (Vec3::AXES[(axis + 1) % 3], Vec3::AXES[(axis + 2) % 3]);
    let normal = Vec3::AXES[axis];
    let vertices = [Vec3::ZERO, u, u + v, v]
        .map(|p| {
            PackedVertex::from_components(
                p.to_array(),
                normal.to_array(),
                [0.0; 2],
                u.to_array(),
                1.0,
            )
        })
        .to_vec();
    let geometry = MeshUpload {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
    };
    let bounds = MeshLocalBounds::from_geometry(&geometry).unwrap();
    Arc::new(MeshAssetUpload {
        geometry,
        bounds,
        ..Default::default()
    })
}

#[test]
fn open_floors_and_walls_thinner_than_a_cell_do_not_vanish() {
    // Floors seen from above and walls seen from their front, each much
    // thinner than any cell and not closed.
    for axis in [1, 0, 2] {
        let mesh = sheet(axis);
        let sources: Vec<Source> = (0..144)
            .map(|i| {
                let mut at = DVec3::ZERO;
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                at[u] = f64::from(i % 12) * 14.0;
                at[v] = f64::from(i / 12) * 14.0;
                at[axis] = f64::from(i % 5);
                let scale = DVec3::splat(10.0);
                let placement = DMat4::from_scale_rotation_translation(scale, DQuat::IDENTITY, at);
                source(&mesh, &flat([0.5; 3]), placement)
            })
            .collect();
        let out = bake(&sources, &settings(1.0, 200)).unwrap();
        assert!(count(&out) <= 200, "{}", count(&out));
        let part = covered(&sources, &out, axis, 1.0);
        assert!(part > 0.95, "axis {axis}: {part}");
    }
}

/// The surface round `source`, at `cell`.
fn surface_of(mesh: &MeshUpload, cell: f32) -> MeshUpload {
    let all = Limit {
        cells: usize::MAX,
        visits: usize::MAX,
    };
    shell::surface(&Voxels::of(mesh, Vec3::splat(-21.0), cell, all).unwrap())
}

#[test]
fn the_surface_has_no_inside_and_a_single_box_stays_itself() {
    let mut geometry = cube().geometry.clone();
    let scale = 40.0 / (cube().bounds.max[0] - cube().bounds.min[0]);
    for v in &mut geometry.vertices {
        v.position = v.position.map(|c| c * scale);
    }
    // Hollow at this size: the cells are those of the walls only.
    let fine = surface_of(&geometry, 4.0);
    for t in positions(&fine) {
        let middle = (t[0] + t[1] + t[2]) / 3.0;
        assert!(middle.abs().max_element() > 18.0, "inside: {middle}");
    }
    let whole = surface_of(&geometry, 64.0);
    for p in positions(&whole).into_iter().flatten() {
        assert!(
            (p.abs() - Vec3::splat(20.0)).abs().max_element() < 1e-3,
            "{p}"
        );
    }
}

#[test]
fn a_grid_over_its_limit_stops_instead_of_growing() {
    let ground = sheet(1);
    let mut geometry = ground.geometry.clone();
    for v in &mut geometry.vertices {
        v.position = v.position.map(|c| c * 100_000.0);
    }
    let few =
        |cells, visits| Voxels::of(&geometry, Vec3::ZERO, 0.5, Limit { cells, visits }).is_none();
    // Forty thousand million cells, given up after the first thousands.
    assert!(few(1000, usize::MAX));
    assert!(few(usize::MAX, 1000));
    // And a whole bake of such a square fits.
    let mut sources = city(12);
    let size = DVec3::new(100_000.0, 1.0, 100_000.0);
    sources.push(source(&cube(), &flat([0.3; 3]), placed(size, DVec3::ZERO)));
    let out = bake(&sources, &settings(0.5, 600)).unwrap();
    assert!(count(&out) <= 600, "{}", count(&out));
    assert!(covered(&sources[144..], &out, 1, 500.0) > 0.95);
}

fn bytes(out: &StandIn) -> Vec<u8> {
    let id = content_id_for_bytes(&out.mesh.geometry);
    let atlas = out.atlas.as_ref().unwrap();
    let mut bytes = crate::mesh_cache::encode_asset(&out.mesh, id);
    bytes.extend(&atlas.base_color.rgba);
    bytes.extend(&atlas.normal.as_ref().unwrap().rgba);
    bytes.extend(&atlas.orm.rgba);
    bytes.extend(out.error.to_le_bytes());
    bytes
}

#[test]
fn a_merged_square_is_the_same_on_any_number_of_threads() {
    let sources = city(16);
    let on = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| bytes(&bake(&sources, &settings(1.0, 600)).unwrap()))
    };
    let one = on(1);
    assert_eq!(on(2), one);
    assert_eq!(on(7), one);
}

#[test]
fn a_merged_square_shows_its_sources() {
    // Red roofs over the whole town, in two heights.
    let mesh = cube();
    let red = flat([0.8, 0.1, 0.1]);
    let sources: Vec<Source> = (0..400)
        .map(|i| {
            let at = DVec3::new(f64::from(i % 20) * 30.0, 6.0, f64::from(i / 20) * 30.0);
            source(&mesh, &red, placed(DVec3::splat(12.0), at))
        })
        .collect();
    let out = bake(&sources, &settings(1.0, 1200)).unwrap();
    let mean = mean_colour(&out);
    for (got, wanted) in mean.iter().zip([0.8, 0.1, 0.1]) {
        assert!((got - wanted).abs() < 0.02, "{mean:?}");
    }
}

#[test]
fn a_merged_square_shades_with_the_normals_of_its_sources() {
    // Floors whose normal map leans both ways.
    let mut surface = Surface::flat(colour([0.5; 3]));
    surface.normal = Some(Layer {
        image: Arc::new(Image {
            width: 1,
            height: 1,
            rgba: vec![189, 173, 230, 255],
        }),
        transform: TextureTransform::IDENTITY,
    });
    let material = Arc::new(Material::Opaque(Box::new(surface)));
    let mesh = sheet(1);
    let sources: Vec<Source> = (0..144)
        .map(|i| {
            let at = DVec3::new(f64::from(i % 12) * 14.0, 0.0, f64::from(i / 12) * 14.0);
            let placement =
                DMat4::from_scale_rotation_translation(DVec3::splat(10.0), DQuat::IDENTITY, at);
            source(&mesh, &material, placement)
        })
        .collect();
    let out = bake(&sources, &settings(1.0, 200)).unwrap();
    // The sheet's tangent is z and its bitangent x.
    let wanted = Vec3::new(0.36, 0.8, 0.48).normalize();
    let map = out.atlas.as_ref().unwrap().normal.as_ref().unwrap();
    let mut roofs = 0;
    for t in triangles(&out.mesh.geometry) {
        let [a, b, c] = t.map(|v| Vec3::from(v.position));
        if (b - a).cross(c - a).normalize().y < 0.99 {
            continue;
        }
        let uv: [f32; 2] =
            std::array::from_fn(|k| t.iter().map(|v| v.tex_coords0[k]).sum::<f32>() / 3.0);
        let [x, y, z, _] = texel(map, uv).map(|c| f32::from(c) / 255.0 * 2.0 - 1.0);
        let n = Vec3::from(t[0].unpacked_normal());
        let tangent = Vec3::from(t[0].unpacked_tangent());
        let world = tangent * x + n.cross(tangent) * t[0].bitangent_sign() * y + n * z;
        assert!(world.normalize().dot(wanted) > 0.99, "{world}");
        roofs += 1;
    }
    assert!(roofs > 0);
}
