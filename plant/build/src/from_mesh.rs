//! A plant source derived from a flat mesh, and the gate its cook must pass
//! (`docs/public/docs/engine-dev/geometry/clade-performance.md`, R4a and "As built, P6").
//!
//! A plant with no authored source (`.plantsrc`) is one flat mesh: every leaf written out. The
//! meshes' builder groups such a mesh into pieces that repeat (connected pieces fitted onto a
//! few prototypes by a rotation and a uniform scale, or by an affine map where only that
//! fits) and what is left over (trunk,
//! limbs, pieces that matched nothing). [`source_from_mesh`] writes that grouping as a
//! [`PlantSource`]: the left-over and the small repeated parts as the pieces of one prototype placed
//! once, each larger fitted prototype placed once per member. The cook then treats it as it treats an authored source.
//!
//! A fitted member is not its prototype exactly (the fit has a tolerance), and a flat mesh may
//! fuse what an authored source keeps apart, so a derived cook is accepted only by measurement:
//! [`check`] draws the cooked plant as the runtime chooses it (levels by projected error, thinning
//! by rank, survivors rotated every frame) and compares it with the flat mesh at the harness's
//! cameras ([`crate::fidelity::plan_views`]) under the floor rule ([`within_floor`]: no worse than
//! the mesh itself seen from an eye moved a quarter of a pixel). There is no second answer: a
//! derived cook that fails is not stored, and the caller reports the failure ([`GateReport::summary`]).
//!
//! The grouping is given, not made here: this crate does not depend on the builder that owns it
//! (`helio_vg_build::group_parts`), and the caller that has both hands one to the other.

use std::sync::atomic::{AtomicU64, Ordering};

use helio_clade_format::cooked::Clade;
use helio_clade_format::source::{
    Affine, MaterialRole, Opacity, Piece, Placement, PlantSource, Prototype, SourceError,
    SourceMaterial, SourceMesh, SourceVertex, IDENTITY,
};
use rayon::prelude::*;

use super::{plant, Shape};
use crate::cook::{apply, choose, from_asset, roles, Thinning, DEFAULT_PIXEL_ERROR};
use crate::fidelity::{
    camera_for, compare, quarter_pixel_moved, within_floor, Fidelity, Light, Material, Plant,
    Proto, Resolve, Texture, Vertex, View, V3,
};

/// What a derived source must be made again for: a change of [`source_from_mesh`], of the gate's
/// defaults ([`Gate::plan`]) or of the grouping it is given (`helio_vg_build::group_parts` and its
/// `PartsOptions::plant_source`) raises it, and every stored derived source, and every recorded failure, is then
/// stale. A change of the cook raises `crate::cook::COOK_REVISION`, which a stored one also carries.
/// 3: a material holds its opacity and its texture's mean colour.
pub const DERIVE_REVISION: u32 = 3;

/// The fewest triangles a repeated part needs to be a prototype of its own, placed once a member: a
/// cluster's worth. A placement in view takes rows of its own and at least one cluster of the cull whatever
/// it holds, so a leaf of twenty triangles placed alone costs what a full cluster does (a tree of 65 000
/// such leaves: 65 000 clusters at its coarsest). Smaller parts are pieces of the plant's own prototype:
/// each kind is still cooked once, and the plant's clusters hold many of them.
pub const MIN_PLACED_TRIANGLES: usize = 128;

/// The flat mesh a source is derived from: one material index a triangle.
#[derive(Clone, Copy, Debug)]
pub struct FlatMesh<'a> {
    pub vertices: &'a [SourceVertex],
    pub triangles: &'a [[u32; 3]],
    pub triangle_material: &'a [u32],
}

/// How a flat mesh's triangles divide into repeated pieces and the rest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Grouping {
    /// Each prototype's triangles (indices of the mesh's triangles), where the mesh has them.
    pub prototypes: Vec<Vec<u32>>,
    /// Every member of every prototype, the prototype's own piece included: the prototype and the
    /// transform that takes its triangles onto the member's.
    pub instances: Vec<(u32, Affine)>,
    /// The triangles no prototype stands for.
    pub remainder: Vec<u32>,
}

impl Grouping {
    /// Nothing repeats: the whole mesh is the remainder.
    pub fn whole(mesh: &FlatMesh<'_>) -> Self {
        Self {
            prototypes: Vec::new(),
            instances: Vec::new(),
            remainder: (0..mesh.triangles.len() as u32).collect(),
        }
    }
}

/// What the derived source holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeriveStats {
    /// The mesh's triangles (the derived source draws as many).
    pub triangles: u64,
    /// Of those, the ones a placed prototype draws.
    pub instanced_triangles: u64,
    /// Triangles the source stores (each prototype once, and the remainder).
    pub stored_triangles: u64,
    pub prototypes: u32,
    pub placements: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DeriveError {
    /// The mesh has no triangle.
    Empty,
    /// The mesh itself is malformed: what and where.
    Mesh(String),
    /// The grouping does not divide the mesh's triangles: what and where.
    Grouping(String),
    /// The source that results is refused by its format (too large, an index, a number).
    Source(SourceError),
}

impl std::fmt::Display for DeriveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the mesh has no triangles"),
            Self::Mesh(why) => write!(f, "the mesh is malformed: {why}"),
            Self::Grouping(why) => write!(f, "the grouping does not divide the mesh: {why}"),
            Self::Source(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DeriveError {}

/// The triangles `tris` of `mesh` as a mesh of their own (vertices in first-use order).
fn compact(mesh: &FlatMesh<'_>, tris: &[u32]) -> SourceMesh {
    let mut slot = std::collections::HashMap::new();
    let mut out = SourceMesh {
        vertices: Vec::new(),
        triangles: Vec::with_capacity(tris.len()),
        triangle_material: Vec::with_capacity(tris.len()),
    };
    for &t in tris {
        let tri = mesh.triangles[t as usize].map(|v| {
            *slot.entry(v).or_insert_with(|| {
                out.vertices.push(mesh.vertices[v as usize]);
                out.vertices.len() as u32 - 1
            })
        });
        out.triangles.push(tri);
        out.triangle_material
            .push(mesh.triangle_material[t as usize]);
    }
    out
}

/// The instanced source of `mesh` under `grouping`: the remainder and every member of a part too small to
/// be placed ([`MIN_PLACED_TRIANGLES`]) as the pieces of the first prototype, placed once where the mesh
/// has it (when there are any), then each larger prototype of the grouping, placed once per member. Material `m` of the source is `materials[m]`, the mesh's own index.
///
/// The source draws the mesh's triangle count exactly, or the grouping is refused: every triangle
/// is in the remainder or stands behind one member, none twice. A remainder of leaves only becomes one
/// piece per connected piece. Deterministic.
pub fn source_from_mesh(
    mesh: &FlatMesh<'_>,
    materials: Vec<SourceMaterial>,
    grouping: &Grouping,
) -> Result<(PlantSource, DeriveStats), DeriveError> {
    let n = mesh.triangles.len();
    if n == 0 {
        return Err(DeriveError::Empty);
    }
    if mesh.triangle_material.len() != n {
        return Err(DeriveError::Mesh(format!(
            "{} materials for {n} triangles",
            mesh.triangle_material.len()
        )));
    }
    if let Some(t) = mesh
        .triangles
        .iter()
        .position(|t| t.iter().any(|&v| v as usize >= mesh.vertices.len()))
    {
        return Err(DeriveError::Mesh(format!(
            "triangle {t} names a vertex past {}",
            mesh.vertices.len()
        )));
    }
    if let Some(t) = mesh
        .triangle_material
        .iter()
        .position(|&m| m as usize >= materials.len())
    {
        return Err(DeriveError::Mesh(format!(
            "triangle {t} names material {} of {}",
            mesh.triangle_material[t],
            materials.len()
        )));
    }
    // Every listed triangle exists and is listed once.
    let mut seen = vec![false; n];
    let mut mark = |t: u32, what: &str| -> Result<(), DeriveError> {
        match seen.get_mut(t as usize) {
            None => Err(DeriveError::Grouping(format!(
                "{what} names triangle {t} of {n}"
            ))),
            Some(s) if *s => Err(DeriveError::Grouping(format!(
                "triangle {t} is listed twice ({what})"
            ))),
            Some(s) => {
                *s = true;
                Ok(())
            }
        }
    };
    for &t in &grouping.remainder {
        mark(t, "the remainder")?;
    }
    for (p, tris) in grouping.prototypes.iter().enumerate() {
        if tris.is_empty() {
            return Err(DeriveError::Grouping(format!(
                "prototype {p} has no triangles"
            )));
        }
        for &t in tris {
            mark(t, &format!("prototype {p}"))?;
        }
    }
    let mut members = vec![0u64; grouping.prototypes.len()];
    for (i, (p, m)) in grouping.instances.iter().enumerate() {
        let Some(count) = members.get_mut(*p as usize) else {
            return Err(DeriveError::Grouping(format!(
                "instance {i} names prototype {p} of {}",
                grouping.prototypes.len()
            )));
        };
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err(DeriveError::Grouping(format!(
                "instance {i} has a transform that is not finite"
            )));
        }
        *count += 1;
    }
    if let Some(p) = members.iter().position(|&c| c == 0) {
        return Err(DeriveError::Grouping(format!(
            "prototype {p} is placed nowhere"
        )));
    }
    let instanced: u64 = grouping
        .prototypes
        .iter()
        .zip(&members)
        .map(|(tris, &c)| tris.len() as u64 * c)
        .sum();
    if instanced + grouping.remainder.len() as u64 != n as u64 {
        return Err(DeriveError::Grouping(format!(
            "{instanced} instanced and {} left over triangles for a mesh of {n}",
            grouping.remainder.len()
        )));
    }

    let mut source = PlantSource {
        materials,
        ..PlantSource::default()
    };
    let foliage: Vec<bool> = source
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    let leaf = |t: &u32| foliage[mesh.triangle_material[*t as usize] as usize];
    let mesh_of = |source: &mut PlantSource, tris: &[u32]| -> u32 {
        source.meshes.push(compact(mesh, tris));
        source.meshes.len() as u32 - 1
    };
    // The plant's own prototype: what is left over, and every repeated part too small to be placed.
    let mut own: Vec<Piece> = Vec::new();
    if !grouping.remainder.is_empty() {
        if grouping.remainder.iter().all(leaf) {
            // The cook keeps a mesh of leaves only as one piece, for authored leaves of several parts. What is
            // left of a whole plant is no such leaf: each connected piece of it is one of its own, with its own
            // levels and its own place in the thinning. (Beside bark the cook does this itself.)
            let whole = compact(mesh, &grouping.remainder);
            let proto = Proto {
                verts: whole
                    .vertices
                    .iter()
                    .map(|v| Vertex {
                        p: v.position,
                        n: v.normal,
                        uv: v.uv,
                    })
                    .collect(),
                tris: whole.triangles,
                tri_material: whole.triangle_material,
            };
            for part in crate::cook::components(&proto) {
                let tris: Vec<u32> = part.iter().map(|&t| grouping.remainder[t]).collect();
                own.push(Piece {
                    mesh: mesh_of(&mut source, &tris),
                    transform: IDENTITY,
                });
            }
        } else {
            own.push(Piece {
                mesh: mesh_of(&mut source, &grouping.remainder),
                transform: IDENTITY,
            });
        }
    }
    let small: Vec<bool> = grouping
        .prototypes
        .iter()
        .map(|tris| tris.len() < MIN_PLACED_TRIANGLES)
        .collect();
    let mut shared = vec![0u32; grouping.prototypes.len()];
    for (p, tris) in grouping
        .prototypes
        .iter()
        .enumerate()
        .filter(|(p, _)| small[*p])
    {
        shared[p] = mesh_of(&mut source, tris);
    }
    own.extend(
        grouping
            .instances
            .iter()
            .filter(|(p, _)| small[*p as usize])
            .map(|(p, m)| Piece {
                mesh: shared[*p as usize],
                transform: *m,
            }),
    );
    if !own.is_empty() {
        source.prototypes.push(Prototype { pieces: own });
        source.placements.push(Placement {
            prototype: 0,
            transform: IDENTITY,
        });
    }
    for (p, tris) in grouping
        .prototypes
        .iter()
        .enumerate()
        .filter(|(p, _)| !small[*p])
    {
        let id = mesh_of(&mut source, tris);
        source.prototypes.push(Prototype {
            pieces: vec![Piece {
                mesh: id,
                transform: IDENTITY,
            }],
        });
        shared[p] = source.prototypes.len() as u32 - 1;
    }
    source.placements.extend(
        grouping
            .instances
            .iter()
            .filter(|(p, _)| !small[*p as usize])
            .map(|(p, m)| Placement {
                prototype: shared[*p as usize],
                transform: *m,
            }),
    );
    source.validate().map_err(DeriveError::Source)?;
    let stats = DeriveStats {
        triangles: n as u64,
        instanced_triangles: instanced,
        stored_triangles: source.stored_triangles(),
        prototypes: source.prototypes.len() as u32,
        placements: source.placements.len() as u32,
    };
    debug_assert_eq!(source.drawn_triangles(), stats.triangles);
    Ok((source, stats))
}

/// The materials the cook and its gates draw every form of a plant with: each source material's base colour, cut
/// out by its opacity where the source holds it (a source without: the leaf is drawn whole on both sides alike).
pub fn gate_materials(materials: &[SourceMaterial]) -> Vec<Material> {
    materials
        .iter()
        .map(|m| {
            let cut = m.alpha_cutoff.and(m.opacity.as_ref());
            Material {
                tint: m.base_color,
                albedo: cut.map(|o| Texture {
                    w: o.width,
                    h: o.height,
                    texels: o
                        .alpha
                        .iter()
                        .map(|&a| [1.0, 1.0, 1.0, f32::from(a) / 255.0])
                        .collect(),
                }),
                alpha_cutoff: cut.and(m.alpha_cutoff),
                ..Material::default()
            }
        })
        .collect()
}

/// Whether the mesh has leaves: a triangle whose material is foliage (cut out, or seen from both sides). One
/// without (a root, a bare vine) has nothing to repeat or to thin and is not made a Clade: it stays ordinary
/// geometry. A material no triangle has does not count; bark seen from both sides does.
pub fn has_leaves(triangle_material: &[u32], materials: &[SourceMaterial]) -> bool {
    let leaf: Vec<bool> = materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    leaf.contains(&true)
        && triangle_material
            .iter()
            .any(|&m| leaf.get(m as usize) == Some(&true))
}

/// What a source material holds of its base colour `texture`, at most [`MAX_OPACITY_SIDE`] a side: its mean colour
/// where it is there, and its opacity when `cutoff` cuts any of it.
pub fn surface_of(texture: &Texture, cutoff: Option<f32>) -> (V3, Option<Opacity>) {
    let kept = |x: &&[f32; 4]| cutoff.is_none_or(|c| x[3] >= c);
    let n = texture.texels.iter().filter(kept).count();
    let mean = std::array::from_fn(|k| {
        (texture
            .texels
            .iter()
            .filter(kept)
            .map(|x| f64::from(x[k]))
            .sum::<f64>()
            / n.max(1) as f64) as f32
    });
    let opacity = (n < texture.texels.len()).then(|| Opacity {
        width: texture.w,
        height: texture.h,
        alpha: texture
            .texels
            .iter()
            .map(|x| (x[3] * 255.0).round() as u8)
            .collect(),
    });
    (mean, opacity)
}

/// `mesh` as the measure's plant of one placement.
pub fn flat_plant(mesh: &FlatMesh<'_>, materials: Vec<Material>) -> Plant {
    Plant::single(
        Proto {
            verts: mesh
                .vertices
                .iter()
                .map(|v| Vertex {
                    p: v.position,
                    n: v.normal,
                    uv: v.uv,
                })
                .collect(),
            tris: mesh.triangles.to_vec(),
            tri_material: mesh.triangle_material.to_vec(),
        },
        materials,
    )
}

/// How a derived cook is measured against its mesh.
#[derive(Clone, Debug)]
pub struct Gate {
    pub views: Vec<View>,
    pub resolve: Resolve,
    /// The level rule's projected error, pixels.
    pub pixel_error: f32,
    pub thinning: Thinning,
    /// Thinning survivors rotate every frame, as the runtime draws them.
    pub temporal: bool,
}

impl Gate {
    /// The harness's gate: its 48 cameras (8 yaws, 2 pitches; the hand-over and 50% and 25% of its
    /// distance), its 768-pixel picture resolved over 16 jittered frames, and the draw-time
    /// defaults (`helio_clade_format::thinning::Tuning::DEFAULT`).
    pub fn plan() -> Self {
        Self {
            views: crate::fidelity::plan_views(crate::plant_tuning::SHARE),
            resolve: Resolve::PLAN,
            pixel_error: DEFAULT_PIXEL_ERROR,
            thinning: Thinning::DEFAULT,
            temporal: true,
        }
    }
}

/// One camera of the gate.
#[derive(Clone, Copy, Debug)]
pub struct GateView {
    pub view: View,
    /// The cooked plant's picture against the mesh's.
    pub measured: Fidelity,
    /// The mesh's own picture from an eye moved a quarter of a pixel against the same.
    pub floor: Fidelity,
    /// Triangles the cooked plant drew, mean over the frames.
    pub triangles: f64,
}

impl GateView {
    pub fn passed(&self) -> bool {
        within_floor(&self.measured, &self.floor)
    }
}

/// What the gate measured.
#[derive(Clone, Debug, Default)]
pub struct GateReport {
    pub views: Vec<GateView>,
    /// When a view failed: the derived source drawn whole (nothing simplified or thinned) against
    /// the mesh at the worst view. Outside the floor: the grouping itself lost the picture; within
    /// it: the cook's levels or thinning did.
    pub instancing: Option<Fidelity>,
}

impl GateReport {
    /// Every camera within the floor (and at least one camera measured).
    pub fn passed(&self) -> bool {
        !self.views.is_empty() && self.views.iter().all(GateView::passed)
    }

    pub fn failed(&self) -> usize {
        self.views.iter().filter(|v| !v.passed()).count()
    }

    /// The failed camera furthest under its floor's coverage.
    pub fn worst(&self) -> Option<&GateView> {
        self.views.iter().filter(|v| !v.passed()).min_by(|a, b| {
            (a.measured.iou - a.floor.iou).total_cmp(&(b.measured.iou - b.floor.iou))
        })
    }

    /// One line for a log or a finding: the count, and the worst camera's numbers beside its floor.
    pub fn summary(&self) -> String {
        let Some(w) = self.worst() else {
            return if self.views.is_empty() {
                "no camera was measured".into()
            } else {
                format!("within the floor at all {} cameras", self.views.len())
            };
        };
        let stage = match &self.instancing {
            Some(i) if !within_floor(i, &w.floor) => format!("; the grouping alone is already outside the floor there (coverage {:.4}, area {:.4})", i.iou, i.area_ratio),
            Some(_) => "; the grouping alone is within the floor there, so the levels or the thinning lose it".into(),
            None => String::new(),
        };
        format!(
            "outside the floor at {} of {} cameras; worst at yaw {:.0}, pitch {:.0}, {:.0}% of the image height: coverage {:.4} (floor {:.4}), area {:.4} (allowed 1 +/- {:.3}), colour {:.2} (floor {:.2}), p99 {:.1} (floor {:.1}){stage}",
            self.failed(),
            self.views.len(),
            w.view.yaw.to_degrees(),
            w.view.pitch.to_degrees(),
            w.view.diameter_share * 100.0,
            w.measured.iou,
            w.floor.iou,
            w.measured.area_ratio,
            crate::fidelity::Thresholds::PLAN.max_area_delta,
            w.measured.mean_abs,
            w.floor.mean_abs,
            w.measured.p99,
            w.floor.p99,
        )
    }
}

/// Measures `clade` (the cook of `source`, itself derived from `mesh`) against `mesh` at every
/// camera of `gate`, drawn as the runtime chooses it. CPU only; cameras in parallel.
///
/// The cost is the harness's: three resolved pictures a camera (the mesh, the mesh moved, the cooked
/// plant), each `gate.resolve.frames` rasters of the plant. It runs once per derived source, on the
/// preparation thread.
pub fn check(mesh: &FlatMesh<'_>, source: &PlantSource, clade: &Clade, gate: &Gate) -> GateReport {
    let materials = gate_materials(&source.materials);
    let full = flat_plant(mesh, materials.clone());
    let (pieces, cooked) = from_asset(clade, materials.clone());
    let foliage: Vec<bool> = clade
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    let only = roles(&pieces, &foliage);
    let light = Light::default();
    let res = gate.resolve;
    let (centre, radius) = full.sphere();
    let views: Vec<GateView> = gate
        .views
        .par_iter()
        .map(|v| {
            let cam = camera_for(centre, radius, v.diameter_share, v.yaw, v.pitch, res.fov_y);
            let truth = res.render(&full, &cam, &light);
            let floor = compare(
                &res.render(
                    &full,
                    &quarter_pixel_moved(&cam, centre, res.height),
                    &light,
                ),
                &truth,
            );
            let drawn = AtomicU64::new(0);
            let rep = res.render_temporal(
                &|frame: u32| {
                    let chosen = choose(
                        &pieces,
                        &cooked,
                        &only,
                        &cam,
                        res.height,
                        gate.pixel_error,
                        &gate.thinning,
                        gate.temporal.then_some(frame),
                    );
                    let plant = apply(&pieces, &cooked, &chosen);
                    drawn.fetch_add(plant.triangles(), Ordering::Relaxed);
                    plant
                },
                &cam,
                &light,
            );
            GateView {
                view: *v,
                measured: compare(&rep.resolved, &truth),
                floor,
                triangles: drawn.into_inner() as f64 / res.frames.max(1) as f64,
            }
        })
        .collect();
    let mut report = GateReport {
        views,
        instancing: None,
    };
    if let Some(worst) = report.worst().map(|w| w.view) {
        let whole = plant(source, Shape::Pieces, materials);
        let cam = camera_for(
            centre,
            radius,
            worst.diameter_share,
            worst.yaw,
            worst.pitch,
            res.fov_y,
        );
        report.instancing = Some(compare(
            &res.render(&whole, &cam, &light),
            &res.render(&full, &cam, &light),
        ));
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cook::{cook_asset_with, CookOptions};

    fn materials() -> Vec<SourceMaterial> {
        vec![
            SourceMaterial {
                name: "bark".into(),
                role: MaterialRole::Solid,
                albedo: String::new(),
                base_color: [0.3, 0.2, 0.1],
                alpha_cutoff: None,
                two_sided: false,
                opacity: None,
            },
            SourceMaterial {
                name: "leaf".into(),
                role: MaterialRole::Foliage,
                albedo: String::new(),
                base_color: [0.2, 0.5, 0.1],
                alpha_cutoff: Some(0.5),
                two_sided: true,
                opacity: None,
            },
        ]
    }

    /// A trunk (two quads crossed along y, bark) and `leaves` leaf quads beside it, written out flat. Leaf `k`'s
    /// two triangles are `4 + 2k` and `5 + 2k`, and it is leaf 0 moved by `shift(k)`.
    struct Tree {
        vertices: Vec<SourceVertex>,
        triangles: Vec<[u32; 3]>,
        triangle_material: Vec<u32>,
    }

    fn shift(k: usize) -> [f32; 3] {
        [
            0.3 * (k % 2) as f32 * 2.0 - 0.3,
            0.2 + 0.25 * (k / 2) as f32,
            0.15 * (k % 3) as f32,
        ]
    }

    fn tree(leaves: usize) -> Tree {
        let mut t = Tree {
            vertices: Vec::new(),
            triangles: Vec::new(),
            triangle_material: Vec::new(),
        };
        let quad = |t: &mut Tree, corners: [[f32; 3]; 4], normal: [f32; 3], material: u32| {
            let base = t.vertices.len() as u32;
            for (i, p) in corners.into_iter().enumerate() {
                t.vertices.push(SourceVertex {
                    position: p,
                    normal,
                    uv: [(i & 1) as f32, (i >> 1) as f32],
                });
            }
            t.triangles
                .extend([[base, base + 1, base + 3], [base, base + 3, base + 2]]);
            t.triangle_material.extend([material, material]);
        };
        quad(
            &mut t,
            [
                [-0.05, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                [-0.05, 1.0, 0.0],
                [0.05, 1.0, 0.0],
            ],
            [0.0, 0.0, 1.0],
            0,
        );
        quad(
            &mut t,
            [
                [0.0, 0.0, -0.05],
                [0.0, 0.0, 0.05],
                [0.0, 1.0, -0.05],
                [0.0, 1.0, 0.05],
            ],
            [1.0, 0.0, 0.0],
            0,
        );
        for k in 0..leaves {
            let s = shift(k);
            let at = |x: f32, y: f32| [x + s[0], y + s[1], 0.02 + s[2]];
            quad(
                &mut t,
                [at(0.0, 0.0), at(0.12, 0.0), at(0.0, 0.12), at(0.12, 0.12)],
                [0.0, 0.0, 1.0],
                1,
            );
        }
        t
    }

    impl Tree {
        fn flat(&self) -> FlatMesh<'_> {
            FlatMesh {
                vertices: &self.vertices,
                triangles: &self.triangles,
                triangle_material: &self.triangle_material,
            }
        }
    }

    /// The grouping a builder finds in [`tree`]: one prototype (leaf 0), every leaf a member.
    fn grouping(leaves: usize) -> Grouping {
        let move_by = |k: usize| {
            let (a, b) = (shift(0), shift(k));
            let mut m = IDENTITY;
            for r in 0..3 {
                m[r][3] = b[r] - a[r];
            }
            m
        };
        Grouping {
            prototypes: vec![vec![4, 5]],
            instances: (0..leaves).map(|k| (0, move_by(k))).collect(),
            remainder: vec![0, 1, 2, 3],
        }
    }

    /// A small gate: the plant large in a small picture, so no leaf is under the thinning size.
    fn small_gate() -> Gate {
        let views = [0.0f32, 135.0]
            .into_iter()
            .map(|yaw| View {
                yaw: yaw.to_radians(),
                pitch: (-20f32).to_radians(),
                diameter_share: 0.9,
            })
            .collect();
        Gate {
            views,
            resolve: Resolve {
                height: 128,
                ss: 2,
                frames: 4,
                fov_y: std::f32::consts::FRAC_PI_4,
            },
            pixel_error: DEFAULT_PIXEL_ERROR,
            thinning: Thinning::OFF,
            temporal: false,
        }
    }

    fn cook(source: &PlantSource) -> Clade {
        cook_asset_with(
            source,
            1,
            &CookOptions {
                tune_plant: false,
                ..CookOptions::DEFAULT
            },
        )
    }

    /// Leaves are what a triangle draws, not what the mesh lists.
    #[test]
    fn a_mesh_has_leaves_when_a_triangle_draws_one() {
        let materials = materials();
        assert!(has_leaves(&[0, 0, 1], &materials));
        assert!(
            !has_leaves(&[0, 0, 0], &materials),
            "the leaf material is on no triangle"
        );
        assert!(!has_leaves(&[0, 1], &materials[..1]) && !has_leaves(&[], &materials));
    }

    #[test]
    fn a_grouped_mesh_becomes_a_source_that_draws_the_same_triangles() {
        let t = tree(6);
        let (source, stats) = source_from_mesh(&t.flat(), materials(), &grouping(6)).unwrap();
        assert_eq!(
            stats,
            DeriveStats {
                triangles: 16,
                instanced_triangles: 12,
                stored_triangles: 6,
                prototypes: 1,
                placements: 1
            }
        );
        assert_eq!(source.drawn_triangles(), 16);
        // The trunk, then six pieces that share one leaf: too small to be placed one by one.
        assert_eq!(
            source.placements,
            [Placement {
                prototype: 0,
                transform: IDENTITY
            }]
        );
        assert_eq!(
            source.prototypes[0]
                .pieces
                .iter()
                .map(|p| p.mesh)
                .collect::<Vec<_>>(),
            [0, 1, 1, 1, 1, 1, 1]
        );
        assert_eq!(source.meshes[0].triangle_material, vec![0; 4]);
        assert_eq!(source.meshes[1].triangle_material, vec![1; 2]);
        assert_eq!(
            source.meshes[1].vertices.len(),
            4,
            "a prototype keeps only its own vertices"
        );
        // Deterministic, and it survives its own file format.
        let bytes = source.encode().unwrap();
        assert_eq!(
            bytes,
            source_from_mesh(&t.flat(), materials(), &grouping(6))
                .unwrap()
                .0
                .encode()
                .unwrap()
        );
        assert_eq!(PlantSource::decode(&bytes).unwrap(), source);
        // The same picture as the mesh.
        let mats = gate_materials(&source.materials);
        let (full, inst) = (
            flat_plant(&t.flat(), mats.clone()),
            plant(&source, Shape::Pieces, mats),
        );
        let (c, r) = full.sphere();
        let cam = camera_for(c, r, 0.9, 0.4, -0.3, std::f32::consts::FRAC_PI_4);
        let res = Resolve {
            height: 128,
            ss: 2,
            frames: 1,
            fov_y: std::f32::consts::FRAC_PI_4,
        };
        let f = compare(
            &res.render(&inst, &cam, &Light::default()),
            &res.render(&full, &cam, &Light::default()),
        );
        assert!(f.iou > 0.9999 && f.mean_abs < 1e-2, "{f:?}");
    }

    #[test]
    fn a_repeated_part_that_fills_a_cluster_is_placed_and_leaves_alone_become_pieces() {
        // Six fans of a cluster's triangles, and one leaf of two parts that repeats nowhere.
        let fan = MIN_PLACED_TRIANGLES as u32;
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        for k in 0..6 {
            let base = vertices.len() as u32;
            for i in 0..fan + 2 {
                let (s, c) = (i as f32 * 0.01).sin_cos();
                let p = if i == 0 { [0.0; 3] } else { [c, s, 0.0] };
                vertices.push(SourceVertex {
                    position: [p[0] + 3.0 * k as f32, p[1], 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                });
            }
            triangles.extend((1..=fan).map(|i| [base, base + i, base + i + 1]));
        }
        for x in [40.0, 50.0] {
            let base = vertices.len() as u32;
            vertices.extend(
                [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]].map(|position| SourceVertex {
                    position,
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                }),
            );
            triangles.push([base, base + 1, base + 2]);
        }
        let triangle_material = vec![1; triangles.len()];
        let flat = FlatMesh {
            vertices: &vertices,
            triangles: &triangles,
            triangle_material: &triangle_material,
        };
        let mut to = [IDENTITY; 6];
        to.iter_mut()
            .enumerate()
            .for_each(|(k, m)| m[0][3] = 3.0 * k as f32);
        let grouping = Grouping {
            prototypes: vec![(0..fan).collect()],
            instances: to.map(|m| (0, m)).to_vec(),
            remainder: vec![6 * fan, 6 * fan + 1],
        };
        let (source, stats) = source_from_mesh(&flat, materials(), &grouping).unwrap();
        assert_eq!((stats.prototypes, stats.placements), (2, 7));
        assert_eq!(
            source.prototypes[0].pieces.len(),
            2,
            "each connected piece of what is left is its own"
        );
        assert!(source.placements[1..].iter().all(|p| p.prototype == 1));
    }

    #[test]
    fn a_mesh_where_nothing_repeats_is_one_prototype_placed_once() {
        let t = tree(3);
        let (source, stats) =
            source_from_mesh(&t.flat(), materials(), &Grouping::whole(&t.flat())).unwrap();
        assert_eq!(
            (
                stats.prototypes,
                stats.placements,
                stats.instanced_triangles,
                stats.stored_triangles
            ),
            (1, 1, 0, 10)
        );
        assert_eq!(source.meshes[0].triangles.len(), 10);
        assert_eq!(source.meshes[0].vertices.len(), t.vertices.len());
    }

    #[test]
    fn a_grouping_that_does_not_divide_the_mesh_is_refused() {
        let t = tree(4);
        let refused = |g: Grouping| {
            matches!(
                source_from_mesh(&t.flat(), materials(), &g),
                Err(DeriveError::Grouping(_))
            )
        };
        // A leaf nobody stands for.
        let mut g = grouping(4);
        g.instances.pop();
        assert!(refused(g));
        // A triangle in the remainder and in a prototype.
        let mut g = grouping(4);
        g.remainder.push(4);
        assert!(refused(g));
        // A triangle the mesh does not have, a prototype it does not have, one placed nowhere.
        let mut g = grouping(4);
        g.remainder.push(99);
        assert!(refused(g));
        let mut g = grouping(4);
        g.instances[0].0 = 3;
        assert!(refused(g));
        let mut g = grouping(4);
        g.instances.clear();
        assert!(refused(g));
        let mut g = grouping(4);
        g.instances[1].1[0][3] = f32::NAN;
        assert!(refused(g));
        // The mesh's own faults are named as the mesh's.
        assert_eq!(
            source_from_mesh(
                &FlatMesh {
                    vertices: &[],
                    triangles: &[],
                    triangle_material: &[]
                },
                materials(),
                &Grouping::default()
            ),
            Err(DeriveError::Empty)
        );
        assert!(matches!(
            source_from_mesh(&t.flat(), materials()[..1].to_vec(), &grouping(4)),
            Err(DeriveError::Mesh(_))
        ));
    }

    #[test]
    fn an_exact_derived_cook_passes_the_gate() {
        let t = tree(6);
        let (source, _) = source_from_mesh(&t.flat(), materials(), &grouping(6)).unwrap();
        let report = check(&t.flat(), &source, &cook(&source), &small_gate());
        assert_eq!(report.views.len(), 2);
        assert!(report.passed(), "{}", report.summary());
        assert!(report.instancing.is_none() && report.worst().is_none());
        assert!(report
            .views
            .iter()
            .all(|v| v.triangles > 0.0 && v.floor.iou < 1.0));
        assert!(report.summary().starts_with("within the floor at all 2"));
    }

    #[test]
    fn a_grouping_that_moves_the_leaves_fails_the_gate_and_is_named_as_the_cause() {
        let t = tree(6);
        // Every member a third of a leaf away from where the mesh has it: a fit far outside any tolerance.
        let mut g = grouping(6);
        for (_, m) in &mut g.instances {
            m[0][3] += 0.04;
            m[1][3] -= 0.04;
        }
        let (source, _) = source_from_mesh(&t.flat(), materials(), &g).unwrap();
        let report = check(&t.flat(), &source, &cook(&source), &small_gate());
        assert!(!report.passed());
        assert!(report.failed() >= 1);
        let (worst, alone) = (report.worst().unwrap(), report.instancing.unwrap());
        assert!(
            !worst.passed() && !within_floor(&alone, &worst.floor),
            "{worst:?} {alone:?}"
        );
        let line = report.summary();
        assert!(
            line.starts_with("outside the floor at")
                && line.contains("the grouping alone is already outside the floor"),
            "{line}"
        );
    }

    #[test]
    fn a_gate_with_no_camera_passes_nothing() {
        assert!(!GateReport::default().passed());
        assert_eq!(GateReport::default().summary(), "no camera was measured");
    }
}
