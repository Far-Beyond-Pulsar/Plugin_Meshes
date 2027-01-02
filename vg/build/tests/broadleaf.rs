//! A broadleaf crown as modelled trees have it: leaf blades of a few dozen triangles, each on a
//! stalk of its own, a closed tube about a millimetre wide. Neither can be simplified away by
//! collapsing edges (a piece does not go below a triangle or two), so the builder leaves pieces
//! out, and far away draws the crown in volume cells (Pulsar-Native#2227).

use helio_vg_build::*;
use helio_vg_format::{GpuCluster, VertexAttr, ATTR_STRIDE};

type V3 = [f32; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, s: f32) -> V3 {
    a.map(|x| x * s)
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: V3) -> V3 {
    let length = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    scale(a, 1.0 / length.max(1e-9))
}

const LEAVES: usize = 4000;
/// Quads along a blade; there are two across.
const SEGMENTS: usize = 8;
const BLADE_TRIANGLES: usize = 4 * SEGMENTS;
const STALK_TRIANGLES: usize = 8;
const BLADE: u32 = 0;
const STALK: u32 = 1;

#[derive(Default)]
struct Crown {
    positions: Vec<V3>,
    attributes: Vec<u8>,
    indices: Vec<u32>,
    materials: Vec<u32>,
}

impl Crown {
    fn vertex(&mut self, position: V3, normal: V3, uv0: [f32; 2]) -> u32 {
        self.positions.push(position);
        self.attributes.extend(
            VertexAttr {
                normal,
                tangent: [1.0, 0.0, 0.0],
                bitangent_sign: 1.0,
                uv0,
                uv1: [0.0; 2],
                color: VertexAttr::WHITE,
            }
            .encode(),
        );
        self.positions.len() as u32 - 1
    }

    fn triangle(&mut self, corners: [u32; 3], material: u32) {
        self.indices.extend(corners);
        self.materials.push(material);
    }

    /// An 8 x 5 cm blade from `base` along `along`, slightly folded at its midrib.
    fn blade(&mut self, base: V3, along: V3, normal: V3) {
        let across = cross(normal, along);
        let mut last = [0; 3];
        for k in 0..=SEGMENTS {
            let u = k as f32 / SEGMENTS as f32;
            let half = 0.025 * (std::f32::consts::PI * u).sin();
            let row = [-1.0f32, 0.0, 1.0].map(|side| {
                let at = add(base, scale(along, 0.08 * u));
                let at = add(at, scale(across, half * side));
                let at = add(at, scale(normal, 0.004 * side * side));
                self.vertex(at, normal, [u, 0.5 + 0.5 * side])
            });
            if k > 0 {
                for j in 0..2 {
                    self.triangle([last[j], row[j], row[j + 1]], BLADE);
                    self.triangle([last[j], row[j + 1], last[j + 1]], BLADE);
                }
            }
            last = row;
        }
    }

    /// A closed three-sided tube 15 mm long and 1 mm wide that ends at `end`.
    fn stalk(&mut self, end: V3, along: V3, normal: V3) {
        let side = unit(cross(along, normal));
        let up = cross(along, side);
        let [a, z] = [-0.015f32, 0.0].map(|x| {
            [0.0f32, 1.0, 2.0].map(|k| {
                let (sin, cos) = (k * std::f32::consts::TAU / 3.0).sin_cos();
                let out = add(scale(side, cos), scale(up, sin));
                let at = add(add(end, scale(along, x)), scale(out, 0.0005));
                self.vertex(at, out, [0.0; 2])
            })
        });
        for k in 0..3 {
            let l = (k + 1) % 3;
            self.triangle([a[k], a[l], z[l]], STALK);
            self.triangle([a[k], z[l], z[k]], STALK);
        }
        self.triangle([a[0], a[2], a[1]], STALK);
        self.triangle([z[0], z[1], z[2]], STALK);
    }

    /// [`LEAVES`] leaves in a ball of radius 1.
    fn new() -> Self {
        let mut state = 12345u64;
        let mut random = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut crown = Crown::default();
        for _ in 0..LEAVES {
            let base = loop {
                let p = [(); 3].map(|()| random() * 2.0 - 1.0);
                if p.iter().map(|x| x * x).sum::<f32>() <= 1.0 {
                    break p;
                }
            };
            // Blades face up more than down.
            let normal = unit([random() - 0.5, random() + 0.1, random() - 0.5]);
            let along = unit(cross(
                normal,
                [random() - 0.5, random() - 0.5, random() - 0.5],
            ));
            crown.blade(base, along, normal);
            crown.stalk(base, along, normal);
        }
        crown
    }

    fn cook(&self) -> Vec<u8> {
        build_vgeo(
            &MeshInput {
                positions: &self.positions,
                attributes: &self.attributes,
                attribute_stride: ATTR_STRIDE as usize,
                indices: &self.indices,
                tri_material: &self.materials,
            },
            &BuildOptions::default(),
        )
        .unwrap()
    }
}

/// What is drawn at an error: the triangles of blades and of stalks, and the cells.
#[derive(Debug, Default)]
struct Drawn {
    blades: usize,
    stalks: usize,
    cells: usize,
}

fn drawn(r: &VgeoReader, error: f32) -> Drawn {
    let mut drawn = Drawn::default();
    for page in 0..r.header.asset.page_count {
        let page = r.page(page).unwrap();
        for c in page.clusters().unwrap() {
            if !(c.self_error <= error && error < c.parent_error) {
                continue;
            }
            let count = c.tri_count() as usize;
            if c.flags & GpuCluster::FLAG_CELLS != 0 {
                drawn.cells += count;
            } else if c.material_slot() == STALK {
                drawn.stalks += count;
            } else {
                drawn.blades += count;
            }
        }
    }
    drawn
}

/// At 5 cm a blade is down to a few triangles and nearly every stalk has gone; far enough away
/// the crown is cells.
#[test]
fn a_crown_of_blades_on_stalks_gets_light() {
    let crown = Crown::new();
    assert_eq!(
        crown.materials.len(),
        LEAVES * (BLADE_TRIANGLES + STALK_TRIANGLES)
    );
    let bytes = crown.cook();
    let r = VgeoReader::parse(&bytes).unwrap();

    let full = drawn(&r, 0.0);
    assert_eq!(
        (full.blades, full.stalks, full.cells),
        (LEAVES * BLADE_TRIANGLES, LEAVES * STALK_TRIANGLES, 0)
    );

    let near = drawn(&r, 0.05);
    println!("at 5 cm: {near:?}");
    assert!(near.blades <= 3 * LEAVES, "{near:?}");
    assert!(near.stalks <= LEAVES * STALK_TRIANGLES / 20, "{near:?}");

    for e in [0.1, 0.2, 0.4, 0.8, 1.6] {
        println!("{e}: {:?}", drawn(&r, e));
    }
    let far = drawn(&r, 0.8);
    println!("at 40 cm: {far:?}");
    assert!(far.cells > 0, "{far:?}");
    assert!(far.blades + far.stalks + far.cells <= LEAVES / 4, "{far:?}");
}
