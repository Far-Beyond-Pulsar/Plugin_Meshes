//! The numbers Plugin_Meshes#60's skeleton mark is chosen from. The check beside the cook
//! (`clade_vg_cook`) asks a worst view of 0.989 from a cut at one pixel of error. This reports,
//! for the same views, that cut, the cut at the pixel error the plant draws its bark with, and
//! the floor the cook itself judges by: the full bark seen from an eye a quarter pixel away. It
//! asserts no mark: which one holds is not decided. No device.
//!
//! `CLADE_SKELETON_SOURCE` is one or more `.plantsrc` paths, separated by `;`.
#![cfg(feature = "prepare")]
#![expect(clippy::disallowed_methods)]

use helio_clade_build::cook::{cook_asset, from_asset};
use helio_clade_build::fidelity::{
    Camera, Light, Material, Placement, Plant, Proto, Vertex, camera_for, compare,
    quarter_pixel_moved, render,
};
use helio_clade_format::source::PlantSource;
use helio_clade_format::thinning::Tuning;
use meshes_component::clade_vg_cook::cook;

/// `MP_KIND_SOLID` of the part rules (`thinning.wgsl`): bark.
const KIND_SOLID: u32 = 2;
/// The check beside the cook uses the same three numbers.
const SIZE: u32 = 512;
const JUDGED_PIXELS: f64 = 500.0;
const MARK: f64 = 0.989;

/// Silhouette IoU over the judged views of one prototype.
struct Score {
    sum: f64,
    worst: f64,
    views: usize,
}

impl Score {
    fn new() -> Self {
        Self {
            sum: 0.0,
            worst: 1.0,
            views: 0,
        }
    }

    fn add(&mut self, iou: f64) {
        self.sum += iou;
        self.worst = self.worst.min(iou);
        self.views += 1;
    }

    fn mean(&self) -> f64 {
        self.sum / self.views.max(1) as f64
    }
}

/// The triangles the cut of `vgeo` draws from `cam` at `tau` pixels of error.
fn cut(vgeo: &[u8], cam: &Camera, tau: f32) -> Proto {
    let reader = helio_vg_build::VgeoReader::parse(vgeo).expect("parses");
    let projection = helio_vg_build::Projection {
        eye: cam.eye,
        scale: cam.scale(SIZE),
    };
    let mut cut = Proto::default();
    for selected in reader.select_clusters(tau, &projection).expect("selects") {
        let cluster = reader.decode(&selected).expect("decodes");
        let base = cut.verts.len() as u32;
        cut.verts.extend(cluster.positions.iter().map(|&p| Vertex {
            p,
            n: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
        }));
        cut.tris
            .extend(cluster.tris.iter().map(|t| t.map(|i| base + u32::from(i))));
        cut.tri_material
            .extend(std::iter::repeat_n(0, cluster.tris.len()));
    }
    cut
}

#[test]
fn a_score_keeps_the_mean_and_the_worst_view() {
    let mut score = Score::new();
    for iou in [0.9, 0.7, 0.8] {
        score.add(iou);
    }
    assert_eq!((score.views, score.worst), (3, 0.7));
    assert!((score.mean() - 0.8).abs() < 1e-12);
}

#[test]
#[ignore = "reads plants outside the repository: CLADE_SKELETON_SOURCE"]
fn report_the_skeleton_against_the_quarter_pixel_floor() {
    let paths = std::env::var("CLADE_SKELETON_SOURCE").expect("CLADE_SKELETON_SOURCE");
    // Bark's pixel error as drawn with the default settings.
    let drawn_tau = Tuning::DEFAULT.pixel_error * Tuning::DEFAULT.solid_error_scale;
    for path in paths.split(';').filter(|p| !p.is_empty()) {
        let source = PlantSource::decode(&std::fs::read(path).expect("reads")).expect("decodes");
        let plant = cook_asset(&source, 1);
        let (composed, _) = cook(&plant).expect("cooks");
        let materials = vec![Material::default(); plant.materials.len()];
        let (pieces, _) = from_asset(&plant, materials.clone());
        let mut judged_prototypes = 0;
        for (index, (prototype, asset)) in plant
            .prototypes
            .iter()
            .zip(&composed.prototypes)
            .enumerate()
        {
            if !asset.parts.iter().all(|p| p.kind & KIND_SOLID != 0) {
                continue;
            }
            let full = Plant {
                protos: pieces.protos.clone(),
                placements: prototype
                    .pieces
                    .iter()
                    .map(|piece| Placement {
                        proto: piece.mesh,
                        m: piece.transform,
                    })
                    .collect(),
                materials: materials.clone(),
            };
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for piece in &prototype.pieces {
                let m = &piece.transform;
                for v in &pieces.protos[piece.mesh as usize].verts {
                    for k in 0..3 {
                        let at = m[k][0] * v.p[0] + m[k][1] * v.p[1] + m[k][2] * v.p[2] + m[k][3];
                        lo[k] = lo[k].min(at);
                        hi[k] = hi[k].max(at);
                    }
                }
            }
            let centre: [f32; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
            let radius = 0.5 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt();
            let (mut one_pixel, mut drawn, mut floor) = (Score::new(), Score::new(), Score::new());
            for share in [1.0f32, 0.5, 0.25] {
                for pitch in [0.0f32, 60.0] {
                    for k in 0..8 {
                        let cam = camera_for(
                            centre,
                            radius,
                            share,
                            (k as f32 * 45.0).to_radians(),
                            pitch.to_radians(),
                            60f32.to_radians(),
                        );
                        let want = render(&full, &cam, SIZE, SIZE, 4, &Light::default());
                        let covered: f64 = want.coverage.iter().map(|&c| f64::from(c)).sum();
                        if covered < JUDGED_PIXELS {
                            continue;
                        }
                        let iou = |plant: &Plant, from: &Camera| {
                            let got = render(plant, from, SIZE, SIZE, 4, &Light::default());
                            compare(&got, &want).iou
                        };
                        floor.add(iou(&full, &quarter_pixel_moved(&cam, centre, SIZE)));
                        for (score, tau) in [(&mut one_pixel, 1.0), (&mut drawn, drawn_tau)] {
                            let proto = cut(&asset.vgeo, &cam, tau);
                            score.add(iou(&Plant::single(proto, materials.clone()), &cam));
                        }
                    }
                }
            }
            if floor.views == 0 {
                continue;
            }
            judged_prototypes += 1;
            println!(
                "{path}: bark prototype {index}, {} views (mean / worst): 1 px {:.4} / {:.4}; \
                 drawn {drawn_tau} px {:.4} / {:.4}; quarter pixel {:.4} / {:.4}; \
                 worst view at {MARK}: {}; mean at the quarter-pixel floor: {}",
                floor.views,
                one_pixel.mean(),
                one_pixel.worst,
                drawn.mean(),
                drawn.worst,
                floor.mean(),
                floor.worst,
                if drawn.worst >= MARK { "yes" } else { "no" },
                if drawn.mean() >= floor.mean() {
                    "yes"
                } else {
                    "no"
                },
            );
        }
        assert!(
            judged_prototypes > 0,
            "{path}: no bark prototype was judged"
        );
    }
}
