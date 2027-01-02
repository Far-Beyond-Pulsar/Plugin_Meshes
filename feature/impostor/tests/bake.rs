//! The bake in compute against the CPU reference: the same views straight from
//! the triangles.

mod common;

use common::{bake, bake_rows, bake_templated, device, Paint};
use glam::{Vec2, Vec3, Vec4};
use helio_impostor_bake::reference::{
    difference, render_impostor, render_mesh, Materials, Reconstruction, SurfaceHit, SurfaceSample,
    View,
};
use helio_impostor_bake::{BakeOptions, Bvh, Mesh};
use helio_impostor_format::{Impostor, ViewMapping, MAP_COLOUR, MAP_DEPTH};
use helio_mats::{MaterialRow, RadiantTemplateRegistry};

struct Grey;
impl Materials for Grey {
    fn evaluate(&self, _: &SurfaceHit) -> SurfaceSample {
        SurfaceSample {
            opaque: true,
            albedo: Vec3::splat(0.5),
        }
    }
}

#[derive(Default)]
struct Solid {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    tangents: Vec<Vec4>,
    indices: Vec<u32>,
    materials: Vec<u32>,
}

impl Solid {
    fn triangle(&mut self, corners: [Vec3; 3], slot: u32) {
        let [a, b, c] = corners;
        let n = (b - a).cross(c - a).normalize();
        for corner in corners {
            self.indices.push(self.positions.len() as u32);
            self.positions.push(corner);
            self.normals.push(n);
            self.uvs.push(Vec2::ZERO);
            self.tangents.push(Vec4::ZERO);
        }
        self.materials.push(slot);
    }

    /// A square facing +Z of half side `half` about `centre`.
    fn square(&mut self, half: f32, centre: Vec3, slot: u32) {
        let at = |x: f32, y: f32| centre + Vec3::new(x * half, y * half, 0.0);
        self.triangle([at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0)], slot);
        self.triangle([at(-1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)], slot);
    }

    fn mesh(&self) -> Mesh<'_> {
        Mesh {
            positions: &self.positions,
            normals: &self.normals,
            uvs: &self.uvs,
            tangents: &self.tangents,
            colors: &[],
            indices: &self.indices,
            materials: &self.materials,
        }
    }
}

/// An octahedron: solid, with a known silhouette and normals.
fn octahedron() -> Solid {
    let p = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let faces = [
        [0, 2, 4],
        [4, 2, 1],
        [1, 2, 5],
        [5, 2, 0],
        [4, 3, 0],
        [1, 3, 4],
        [5, 3, 1],
        [0, 3, 5],
    ];
    let mut solid = Solid::default();
    for face in faces {
        solid.triangle(face.map(|i: usize| p[i]), 0);
    }
    solid
}

const GREY: Paint = Paint {
    colour: [0.5; 3],
    hole: false,
};

/// The texel of view `cell` at the centre of its frame.
fn centre(impostor: &Impostor, map: usize, cell: [u32; 2]) -> [u8; 4] {
    let d = &impostor.desc;
    let x = cell[0] * d.frame[0] + d.frame[0] / 2;
    let y = cell[1] * d.frame[1] + d.frame[1] / 2;
    impostor.levels[0][map][(y * d.grid * d.frame[0] + x) as usize]
}

#[test]
fn a_baked_solid_matches_its_triangles_from_between_the_views() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let solid = octahedron();
    let mesh = solid.mesh();
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 12,
        resolution: 128,
        supersample: 2,
        occlusion_rays: 0,
        ..Default::default()
    };
    let impostor = bake(&device, &queue, &mesh, &[GREY], &options);
    let bvh = Bvh::new(mesh.positions, mesh.indices);
    let sun = Vec3::new(0.4, 0.8, 0.45).normalize();
    for direction in [Vec3::new(0.3, 0.5, 0.8), Vec3::new(-0.7, -0.4, 0.2)] {
        let view = View {
            direction,
            size: 64,
        };
        let real = render_mesh(&mesh, &bvh, &Grey, &impostor, &view, 16, sun);
        let fake = render_impostor(&impostor, &view, Reconstruction::Stochastic, 16, sun);
        let d = difference(&real, &fake);
        assert!((d.coverage_ratio - 1.0).abs() < 0.08, "{direction}: {d:?}");
        assert!((d.luminance_ratio - 1.0).abs() < 0.12, "{direction}: {d:?}");
    }
    // The same mesh bakes to the same atlas.
    assert_eq!(bake(&device, &queue, &mesh, &[GREY], &options), impostor);
}

/// What a mesh gives off is baked as its material says, and only an atlas of a
/// mesh that glows holds it.
#[test]
fn a_glowing_mesh_bakes_its_emission_and_a_dark_one_no_layer_for_it() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let solid = octahedron();
    let mesh = solid.mesh();
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 3,
        resolution: 64,
        supersample: 2,
        occlusion_rays: 0,
        ..Default::default()
    };
    let painted = |emissive: [f32; 3], strength: f32| {
        let mut row = MaterialRow::new([0.5, 0.5, 0.5, 1.0], 0.7, 0.0, emissive, strength);
        row.flags |= helio_mats::FLAG_DOUBLE_SIDED;
        bake_rows(&device, &queue, &mesh, &[row], &options)
    };
    let dark = painted([0.0; 3], 0.0);
    assert_eq!(dark.desc.emissive, 0.0);
    assert_eq!(dark.levels[0][MAP_COLOUR].len(), dark.desc.level_texels(0));

    let glowing = painted([1.0, 0.25, 0.0], 4.0);
    let desc = glowing.desc;
    assert!((desc.emissive - 4.0).abs() < 0.01, "{}", desc.emissive);
    assert_eq!(
        glowing.levels[0][MAP_COLOUR].len(),
        2 * desc.level_texels(0)
    );
    // The layer after the colour: sqrt of each component over the largest.
    let at = desc.level_texels(0)
        + (desc.frame[1] + desc.frame[1] / 2) as usize * desc.level_size(0)[0] as usize
        + (desc.frame[0] + desc.frame[0] / 2) as usize;
    let texel = glowing.levels[0][MAP_COLOUR][at];
    for (got, want) in texel.iter().zip([255u8, 128, 0, 255]) {
        assert!(got.abs_diff(want) <= 2, "{texel:?}");
    }
    // The rest of the atlas is what the dark mesh bakes to.
    assert_eq!(
        glowing.levels[0][MAP_COLOUR][..desc.level_texels(0)],
        dark.levels[0][MAP_COLOUR][..]
    );
}

/// A near drawer writes the material's own occlusion to the G-buffer
/// (`SurfaceData::ao`), so the atlas of the same mesh holds it too.
#[test]
fn a_baked_texel_keeps_the_material_s_own_occlusion() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let solid = octahedron();
    let mesh = solid.mesh();
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 3,
        resolution: 64,
        supersample: 2,
        occlusion_rays: 0,
        ..Default::default()
    };
    let mut row = MaterialRow::new([0.5, 0.5, 0.5, 1.0], 0.7, 0.0, [0.0; 3], 0.0);
    row.flags |= helio_mats::FLAG_DOUBLE_SIDED;
    // The default class with half its surface's light occluded.
    let mut templates = RadiantTemplateRegistry::new();
    templates.register_str_at(
        0,
        "half occluded",
        "fn radiant_eval_surface(material: GpuMaterial, material_tex: MaterialTextureData, input: MaterialInput) -> SurfaceData {
    var s = default_pbr_surface(material, material_tex, input);
    s.ao = 0.5;
    return s;
}
"
        .to_string(),
    );
    let templates = std::sync::Arc::new(std::sync::RwLock::new(templates));
    let open = bake_rows(&device, &queue, &mesh, &[row], &options);
    let occluded = bake_templated(&device, &queue, &mesh, &[row], &options, Some(templates));
    // The occlusion is the colour map's alpha.
    let cell = [1, 1];
    assert_eq!(centre(&open, MAP_COLOUR, cell)[3], 255);
    let stored = centre(&occluded, MAP_COLOUR, cell)[3];
    assert!(stored.abs_diff(128) <= 2, "{stored}");
}

#[test]
fn a_ray_goes_on_through_every_hole_to_the_surface_behind() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    // Forty sheets of holes before a red wall, a quarter of the radius deep:
    // more layers than a batch starts with.
    let mut stack = Solid::default();
    stack.square(1.0, Vec3::ZERO, 0);
    for sheet in 1..=40 {
        stack.square(1.0, Vec3::Z * (sheet as f32 * 0.01), 1);
    }
    let paints = [
        Paint {
            colour: [1.0, 0.0, 0.0],
            hole: false,
        },
        Paint {
            colour: [0.0, 1.0, 0.0],
            hole: true,
        },
    ];
    let options = BakeOptions {
        mapping: ViewMapping::Sphere,
        grid: 3,
        resolution: 64,
        supersample: 2,
        occlusion_rays: 4,
        ..Default::default()
    };
    let impostor = bake(&device, &queue, &stack.mesh(), &paints, &options);
    // The view along -Z.
    let front = (0..9)
        .map(|v| [v % 3, v / 3])
        .find(|&cell| helio_impostor_format::frame_dir(ViewMapping::Sphere, cell, 3).z > 0.99)
        .expect("a view from the front");
    let colour = centre(&impostor, MAP_COLOUR, front);
    assert!(colour[0] > 250 && colour[1] < 5, "{colour:?}");
    assert_eq!(centre(&impostor, MAP_DEPTH, front)[1], 255, "covered");
    // Nothing stands between the wall and the sky: the holes block no light.
    assert!(colour[3] > 240, "occlusion {}", colour[3]);

    // The wall's other side, with a slab close beside the middle of it: the
    // slab does not cover the middle, but takes some of its light.
    stack.square(0.4, Vec3::new(0.43, 0.0, -0.04), 0);
    let shaded = bake(&device, &queue, &stack.mesh(), &paints, &options);
    let back = (0..9)
        .map(|v| [v % 3, v / 3])
        .find(|&cell| helio_impostor_format::frame_dir(ViewMapping::Sphere, cell, 3).z < -0.99)
        .expect("a view from behind");
    let colour = centre(&shaded, MAP_COLOUR, back);
    assert!(colour[0] > 250, "{colour:?}");
    assert!((40..235).contains(&colour[3]), "occlusion {}", colour[3]);
}
