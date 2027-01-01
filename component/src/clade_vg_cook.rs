//! The cook of a plant's composed form (`crate::clade_vg`): the editor's and the packager's
//! side, never a game's (feature `prepare`).
//!
//! ```text
//! .clade (pieces, each with its level chain)
//!   per prototype   levels merged across its pieces                       (helio_clade_build::coarse)
//!                   its pieces' levels finer than those, as parts -> bundles (helio_vg_build)
//!                   -> one `.vgeo`, its root cluster count and error, its bounds; the part rows
//!                   its clusters name, each cluster's own first (the span of its pieces' ranks)
//!   per placement   its bounding sphere and its prototype's coarsest error, in the plant's space,
//!                   its rank offset, and the sky the crown hides from it (`crate::clade_sky`)
//!   the plant       its proxy: the finest level of the whole plant that passes the gate against
//!                   the full plant, as an ordinary `.vgeo`; its mean look
//! ```
//!
//! Nothing that fails a gate is written: a merged level the acceptance refuses is left out, and a
//! proxy outside the floor is not made. There is no fallback to the full mesh; what fell short is
//! in the [`HierarchyReport`] the cook returns, and the preparer reports it as findings.

use helio_clade_build::coarse::{self, MergeOptions};
use helio_clade_build::cook::{PieceShape, Rep, drawn_positions, from_asset, principal_axis};
use helio_clade_build::fidelity::{Material, Placement as Placed, Proto, Vertex};
use helio_clade_build::report::{HierarchyReport, PrototypeHierarchy};
use helio_clade_build::source::det3;
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::{Affine, MaterialRole};
use helio_clade_format::thinning::{
    PieceKind, PieceLevel, Tuning, decide, density_for, placement_offset, rank_of,
};
use helio_mesh_api::ImpostorMeanRow;
use helio_vg_format::composed::ComposedPart;

use crate::clade_sky::{SkyPrototype, plant_sky};
use crate::clade_vg::{
    ComposedPlacement, ComposedPlant, MEAN_PROFILE_BANDS, MeanLook, PlantProxy, PrototypeAsset,
};

/// `MP_KIND_*` of the part rules (`helio_clade_format::thinning`, `thinning.wgsl`).
const KIND_NEEDLE: u32 = 1;
const KIND_SOLID: u32 = 2;
const KIND_FOLIAGE: u32 = 4;

const _: () = assert!(coarse::PROFILE_BANDS == MEAN_PROFILE_BANDS);

/// The content id of prototype `prototype` of the plant cooked from the source whose hash is
/// `source_hash` (stable: the VG runtime's asset identity and the cache key; a new composed format
/// is a new identity).
pub fn prototype_content(source_hash: u64, cook_revision: u32, prototype: usize) -> u128 {
    let words = [
        source_hash,
        u64::from(cook_revision),
        prototype as u64,
        u64::from(helio_vg_build::COOK_REVISION),
        u64::from(crate::clade_vg::VERSION),
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let lo = helio_clade_format::fnv1a64(&bytes);
    let hi = helio_clade_format::fnv1a64(&[&bytes[..], b"composed"].concat());
    (u128::from(hi) << 64 | u128::from(lo)).max(1)
}

/// The content id of the plant's proxy (no prototype has this index).
pub fn proxy_content(source_hash: u64, cook_revision: u32) -> u128 {
    prototype_content(source_hash, cook_revision, usize::MAX)
}

fn apply(m: &Affine, p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
}

fn apply_dir(m: &Affine, d: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[r][0] * d[0] + m[r][1] * d[1] + m[r][2] * d[2])
}

fn normalized(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-20 {
        v.map(|x| x / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// The inverse transpose of `m`'s 3x3 (normals), up to scale.
fn normal_matrix(m: &Affine) -> [[f32; 3]; 3] {
    let c = |r: usize, k: usize| m[r][k];
    // Cofactor matrix = det * inverse transpose.
    std::array::from_fn(|r| {
        std::array::from_fn(|k| {
            let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
            let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
            c(r1, k1) * c(r2, k2) - c(r1, k2) * c(r2, k1)
        })
    })
}

fn largest_scale(m: &Affine) -> f32 {
    (0..3)
        .map(|c| (m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]).sqrt())
        .fold(0.0, f32::max)
}

/// Any unit vector orthogonal to `n` (a tangent where the source has none).
fn orthogonal(n: [f32; 3]) -> [f32; 3] {
    let a = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalized([
        a[1] * n[2] - a[2] * n[1],
        a[2] * n[0] - a[0] * n[2],
        a[0] * n[1] - a[1] * n[0],
    ])
}

/// Appends one level's vertices to an asset's, with their attribute records
/// (`helio_vg_format::VertexAttr`), and returns its triangles' indices into them. The tangents are
/// the ones the importer gives the mesh a plant is drawn as (MikkTSpace over the uvs:
/// `helio_asset_compat::corner_tangents`), so a normal map lies the same way on both; a vertex two
/// of its triangles need different tangents for is split. Any perpendicular where it has no answer.
fn append_level(
    positions: &mut Vec<[f32; 3]>,
    attributes: &mut Vec<u8>,
    verts: &[Vertex],
    tris: &[[u32; 3]],
) -> Vec<u32> {
    let mut indices: Vec<u32> = tris.iter().flatten().copied().collect();
    let corner = |i: usize| helio_asset_compat::Corner {
        position: verts[i].p,
        normal: normalized(verts[i].n),
        uv: verts[i].uv,
    };
    let split = helio_asset_compat::corner_tangents(verts.len(), corner, &mut indices);
    let first = positions.len() as u32;
    for made in split {
        let v = &verts[made.source as usize];
        let normal = normalized(v.n);
        let (tangent, bitangent_sign) = made.tangent.unwrap_or((orthogonal(normal), 1.0));
        positions.push(v.p);
        attributes.extend_from_slice(
            &helio_vg_format::VertexAttr {
                normal,
                tangent,
                bitangent_sign,
                uv0: v.uv,
                uv1: [0.0; 2],
                color: helio_vg_format::VertexAttr::WHITE,
            }
            .encode(),
        );
    }
    indices.iter().map(|&i| first + i).collect()
}

/// The centre and radius of the box around `proto`'s vertices (zeros for none).
fn bounds_of(proto: &Proto) -> ([f32; 3], f32) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &proto.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v.p[k]);
            hi[k] = hi[k].max(v.p[k]);
        }
    }
    if lo[0] > hi[0] {
        return ([0.0; 3], 0.0);
    }
    let c: [f32; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
    (
        c,
        proto
            .verts
            .iter()
            .map(|v| {
                ((v.p[0] - c[0]).powi(2) + (v.p[1] - c[1]).powi(2) + (v.p[2] - c[2]).powi(2)).sqrt()
            })
            .fold(0.0, f32::max),
    )
}

/// The triangles one piece draws where one of its units covers `px` pixels, under the default
/// settings: its level by the part rules' own choice (`decide`), times the share of pieces its
/// thinning draws at that size (foliage by its width against the plant's thinning size, a tube
/// short enough on screen by its width against a pixel, as `thinning::thin` thins them). What a
/// merged level is compared with: it is drawn whole, so it is kept only where it holds no more.
fn drawn_by_piece(levels: &[PieceLevel], kind: &PieceKind, px: f32) -> f64 {
    let t = Tuning::DEFAULT;
    let Some(level) = levels.get(decide(levels, kind, px, 0, None, &t).level as usize) else {
        return 0.0;
    };
    let diameter_px = 2.0 * kind.radius * px;
    let mut density = 1.0f64;
    if t.min_part_px > 0.0 && kind.foliage {
        density *= f64::from(density_for(
            diameter_px,
            kind.plant.part_px(&t),
            kind.plant.max_boost(&t),
        ));
    }
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        density *= f64::from(
            (2.0 * kind.tube_radius * level.widen * px / kind.plant.twig_px(&t))
                .clamp(1.0 / kind.plant.twig_cap(&t).max(1.0), 1.0),
        );
    }
    f64::from(level.triangles) * density
}

/// A piece of a prototype as the cook reads it.
struct PlacedPiece<'a> {
    chain: &'a [Rep],
    shape: &'a PieceShape,
    transform: &'a Affine,
    /// Largest scale of `transform`.
    scale: f32,
    /// Its axis in the prototype's space (zeros: none).
    axis: [f32; 3],
    /// `MP_KIND_*`.
    kind: u32,
}

impl PlacedPiece<'_> {
    /// `rep`'s triangles as the piece's placement draws them: a mirror image turns the winding
    /// round, so the front face stays the side the source's is (as `merged_prototype` does).
    fn triangles(&self, rep: &Rep) -> Vec<[u32; 3]> {
        let mirrored = det3(self.transform) < 0.0;
        rep.proto
            .tris
            .iter()
            .map(|&[a, b, c]| if mirrored { [a, c, b] } else { [a, b, c] })
            .collect()
    }

    /// The vertices of `rep` as drawn, in the prototype's space.
    fn vertices(&self, rep: &Rep) -> Result<Vec<Vertex>, String> {
        let drawn = drawn_positions(&rep.proto, self.shape, rep.grow, rep.widen);
        if drawn.len() != rep.proto.verts.len() {
            return Err("drawn vertices differ from the level's".to_string());
        }
        let nm = normal_matrix(self.transform);
        // The cofactors turn a mirrored piece's normals inward.
        let side = det3(self.transform).signum();
        Ok(drawn
            .iter()
            .zip(&rep.proto.verts)
            .map(|(p, v)| Vertex {
                p: apply(self.transform, *p),
                n: normalized(std::array::from_fn(|r| {
                    (nm[r][0] * v.n[0] + nm[r][1] * v.n[1] + nm[r][2] * v.n[2]) * side
                })),
                uv: v.uv,
            })
            .collect())
    }
}

/// An asset's part table: `rows` as the cook numbered them, `parts` one a level of a piece (then the
/// merged levels'), in its input's order. A cluster's own row is made from the parts' after it.
fn part_table(rows: &[helio_vg_build::PartRow], parts: &[ComposedPart]) -> Vec<ComposedPart> {
    use helio_vg_build::PartRow;
    let part = |row: &PartRow| match *row {
        PartRow::Part(row) => Some(parts[row as usize]),
        PartRow::Cluster { .. } => None,
    };
    rows.iter()
        .enumerate()
        .map(|(at, row)| match *row {
            PartRow::Part(row) => parts[row as usize],
            PartRow::Cluster { parts: count } => {
                let members: Vec<ComposedPart> = rows[at + 1..]
                    .iter()
                    .take(count as usize)
                    .filter_map(part)
                    .collect();
                ComposedPart::cluster(&members)
            }
        })
        .collect()
}

/// The plant's composed form (module doc), and what its hierarchy above the pieces came to.
pub fn cook(plant: &Clade) -> Result<(ComposedPlant, HierarchyReport), String> {
    // The source's base colours and cut-outs: every comparison draws both sides alike.
    let materials: Vec<Material> =
        helio_clade_build::source::from_mesh::gate_materials(&plant.materials);
    let masks = helio_clade_build::picture::Cutout::of(&materials);
    let two_sided: Vec<bool> = plant.materials.iter().map(|m| m.two_sided).collect();
    let foliage: Vec<bool> = plant
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    let (pieces, cooked) = from_asset(plant, materials.clone());
    let mut report = HierarchyReport::default();
    let mut prototypes = Vec::with_capacity(plant.prototypes.len());
    // Per prototype: its bounds and coarsest error (its own space), and itself with every piece at
    // its level 0.
    let mut bounds: Vec<([f32; 4], f32)> = Vec::with_capacity(plant.prototypes.len());
    let mut fulls: Vec<Proto> = Vec::with_capacity(plant.prototypes.len());
    let mut skies: Vec<SkyPrototype> = Vec::with_capacity(plant.prototypes.len());
    for (index, prototype) in plant.prototypes.iter().enumerate() {
        let mut full = Proto::default();
        let mut placed_pieces: Vec<PlacedPiece<'_>> = Vec::with_capacity(prototype.pieces.len());
        // Per piece: its levels and kind as its rules read them, and its scale in the prototype.
        let mut rules: Vec<(Vec<PieceLevel>, PieceKind, f32)> =
            Vec::with_capacity(prototype.pieces.len());
        for (piece_index, piece) in prototype.pieces.iter().enumerate() {
            let mesh = piece.mesh as usize;
            let (Some(chain), Some(shape)) = (cooked.chains.get(mesh), cooked.shapes.get(mesh))
            else {
                return Err(format!(
                    "prototype {index}: piece {piece_index} names mesh {mesh}, which the plant does not hold"
                ));
            };
            let t = &piece.transform;
            let scale = largest_scale(t);
            let leafy = plant.meshes[mesh].levels[0]
                .triangle_material
                .iter()
                .any(|&k| {
                    plant
                        .materials
                        .get(k as usize)
                        .is_some_and(|m| m.role == MaterialRole::Foliage)
                });
            let solid = !leafy;
            let axis = match (shape.needle_axis, shape.tube_radius > 0.0) {
                (Some(axis), _) => normalized(apply_dir(t, axis)),
                (None, true) => {
                    let l0 = &chain[0].proto;
                    normalized(apply_dir(t, principal_axis(l0).0))
                }
                _ => [0.0; 3],
            };
            let all_foliage = leafy
                && !plant.meshes[mesh].levels[0]
                    .triangle_material
                    .iter()
                    .any(|&k| {
                        plant
                            .materials
                            .get(k as usize)
                            .is_some_and(|m| m.role != MaterialRole::Foliage)
                    });
            let kind = if shape.needle_axis.is_some() {
                KIND_NEEDLE
            } else {
                0
            } | if solid { KIND_SOLID } else { 0 }
                | if all_foliage { KIND_FOLIAGE } else { 0 };
            // What the piece's own rules read of it (`drawn_by_pieces` below).
            rules.push((
                chain
                    .iter()
                    .map(|r| PieceLevel {
                        error: r.error,
                        triangles: r.proto.tris.len() as u32,
                        widen: r.widen,
                    })
                    .collect(),
                PieceKind {
                    radius: shape.radius,
                    tube_radius: shape.tube_radius,
                    needle: shape.needle_axis.is_some(),
                    solid,
                    foliage: all_foliage,
                    plant: plant.tuning,
                },
                scale,
            ));
            let placed = PlacedPiece {
                chain,
                shape,
                transform: t,
                scale,
                axis,
                kind,
            };
            if let Some(finest) = chain.first() {
                let at = full.verts.len() as u32;
                full.verts.extend(
                    placed
                        .vertices(finest)
                        .map_err(|e| format!("prototype {index}: piece {piece_index}: {e}"))?,
                );
                full.tris.extend(
                    placed
                        .triangles(finest)
                        .into_iter()
                        .map(|tri| tri.map(|i| at + i)),
                );
                full.tri_material
                    .extend_from_slice(&finest.proto.tri_material);
            }
            placed_pieces.push(placed);
        }
        // The levels above the bundles, made from the full prototype. A piece's own levels reach only
        // as far as the first of them: its coarser ones would never be the better choice, and would
        // raise the merged levels' errors past their own.
        let drawn_by_pieces = |px: f32| -> f64 {
            rules
                .iter()
                .map(|(levels, kind, scale)| drawn_by_piece(levels, kind, px * scale))
                .sum()
        };
        let (merged, tried) = coarse::prototype_levels(
            &full,
            &drawn_by_pieces,
            &foliage,
            &masks,
            &MergeOptions::DEFAULT,
        );
        let first_merged = merged.first().map(|level| level.error);

        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut attributes: Vec<u8> = Vec::new();
        let mut indices: Vec<Vec<u32>> = Vec::new();
        let mut level_materials: Vec<&[u32]> = Vec::new();
        let mut errors: Vec<f32> = Vec::new();
        // Per piece: its chain's length and its bundling class (`helio_vg_build::PartChain::class`).
        let mut chain_lengths: Vec<(usize, u32)> = Vec::with_capacity(placed_pieces.len());
        let mut parts = Vec::new();
        // The pieces' coarsest levels kept.
        let (mut base_triangles, mut base_error) = (0u32, 0.0f32);
        for (piece_index, piece) in placed_pieces.iter().enumerate() {
            let (shape, scale) = (piece.shape, piece.scale);
            let of_piece: Vec<f32> = piece.chain.iter().map(|r| r.error * scale).collect();
            let kept = coarse::pieces_below(&of_piece, first_merged);
            // Pieces that thin and enlarge alike bundle together: the same kind, tube or not.
            chain_lengths.push((kept, piece.kind | u32::from(shape.tube_radius > 0.0) << 8));
            for (level, rep) in piece.chain[..kept].iter().enumerate() {
                let verts = piece
                    .vertices(rep)
                    .map_err(|e| format!("prototype {index}: piece {piece_index}: {e}"))?;
                indices.push(append_level(
                    &mut positions,
                    &mut attributes,
                    &verts,
                    &piece.triangles(rep),
                ));
                level_materials.push(&rep.proto.tri_material);
                errors.push(of_piece[level]);
                if level + 1 == kept {
                    base_triangles += rep.proto.tris.len() as u32;
                    base_error = base_error.max(of_piece[level]);
                }
                parts.push(ComposedPart {
                    centre: apply(piece.transform, shape.centre),
                    radius: shape.radius * scale,
                    axis: piece.axis,
                    tube_radius: shape.tube_radius * scale,
                    piece: piece_index as u32,
                    kind: piece.kind
                        | (level as u32) << helio_vg_format::composed::KIND_LEVEL_SHIFT,
                    level_widen: rep.widen,
                    exponents: plant.kind_word(),
                });
            }
        }
        // The merged levels, on vertices of their own after the pieces'.
        let mut merged_indices: Vec<Vec<u32>> = Vec::with_capacity(merged.len());
        for level in &merged {
            merged_indices.push(append_level(
                &mut positions,
                &mut attributes,
                &level.proto.verts,
                &level.proto.tris,
            ));
        }
        // A merged level's part row: the whole prototype as one part that no rule thins or
        // enlarges (bark that is not a tube), its level after the pieces' deepest.
        let (centre, radius) = bounds_of(&full);
        let deepest = chain_lengths.iter().map(|c| c.0).max().unwrap_or(0) as u32;
        for k in 0..merged.len() as u32 {
            parts.push(ComposedPart {
                centre,
                radius,
                axis: [0.0; 3],
                tube_radius: 0.0,
                piece: 0,
                kind: KIND_SOLID | (deepest + k) << helio_vg_format::composed::KIND_LEVEL_SHIFT,
                level_widen: 1.0,
                exponents: plant.kind_word(),
            });
        }
        let mut level = 0usize;
        let chains: Vec<helio_vg_build::PartChain<'_>> = chain_lengths
            .iter()
            .enumerate()
            .map(|(piece, &(n, class))| {
                let levels = (level..level + n)
                    .map(|l| helio_vg_build::PartLevel {
                        indices: &indices[l],
                        tri_material: level_materials[l],
                        error: errors[l],
                    })
                    .collect();
                level += n;
                helio_vg_build::PartChain {
                    levels,
                    class,
                    rank: rank_of(piece as u32),
                }
            })
            .collect();
        let merged_levels: Vec<helio_vg_build::PartLevel<'_>> = merged
            .iter()
            .zip(&merged_indices)
            .map(|(level, indices)| helio_vg_build::PartLevel {
                indices,
                tri_material: &level.proto.tri_material,
                error: level.error,
            })
            .collect();
        let content = prototype_content(plant.source_hash, plant.cook_revision, index);
        let input = helio_vg_build::PartChainsInput {
            positions: &positions,
            attributes: &attributes,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &chains,
            merged: &merged_levels,
        };
        // Resident from the start: the merged levels and, as before them, every bundle's coarsest
        // level (a prototype first seen from near is drawn as its pieces, never as a merged level
        // while its pages arrive), as far as the root page bound allows.
        let options = helio_vg_build::BuildOptions {
            content_id: [content as u64, (content >> 64) as u64],
            resident_levels: 1 + merged_levels.len() as u32,
        };
        let asset = helio_vg_build::build_part_chains(&input, &options)
            .map_err(|e| format!("prototype {index}: {e}"))?;
        let triangles = indices
            .iter()
            .chain(&merged_indices)
            .map(|i| i.len() as u64 / 3)
            .sum();
        let parts = part_table(&asset.rows, &parts);
        let sphere = helio_vg_build::VgeoReader::parse(&asset.vgeo)
            .map_err(|e| format!("prototype {index}: {e}"))?
            .header
            .asset
            .bounds;
        report.prototypes.push(PrototypeHierarchy {
            base_triangles,
            base_error,
            levels: tried,
            root_clusters: asset.root_clusters,
            root_error: asset.root_error,
        });
        bounds.push((sphere, asset.root_error));
        skies.push(SkyPrototype::new(&full, &masks, &two_sided));
        prototypes.push(PrototypeAsset {
            content,
            vgeo: asset.vgeo,
            parts,
            triangles,
            root_clusters: asset.root_clusters,
        });
        fulls.push(full);
    }
    let mut placements = Vec::with_capacity(plant.placements.len());
    let mut first_piece = 0u32;
    for placement in &plant.placements {
        // The prototype's bounds placed, and its coarsest level's error at the placement's scale.
        // The sphere bounds the geometry as cooked; a thinned piece's survivors are enlarged past
        // it by what `vg_composed_growth_px` bounds, which a reader adds.
        let (sphere, root_error) = bounds
            .get(placement.prototype as usize)
            .copied()
            .unwrap_or(([0.0; 4], 0.0));
        let scale = largest_scale(&placement.transform);
        let centre = apply(&placement.transform, [sphere[0], sphere[1], sphere[2]]);
        placements.push(ComposedPlacement {
            prototype: placement.prototype,
            transform: placement.transform,
            rank_base: placement_offset(first_piece),
            sphere: [centre[0], centre[1], centre[2], sphere[3] * scale],
            max_error: root_error * scale,
            sky: 0,
        });
        first_piece += plant
            .prototypes
            .get(placement.prototype as usize)
            .map_or(0, |p| p.pieces.len() as u32);
    }

    let sky = plant_sky(&skies, &placements, pieces.sphere());
    for (placement, word) in placements.iter_mut().zip(&sky.placements) {
        placement.sky = *word;
    }

    // The mean look: the full plant from the gate's views.
    let look = coarse::mean_look(&pieces);
    report.mean_look = look.is_some();
    let mean_look = look.map_or_else(MeanLook::default, |l| {
        let coherence =
            (l.normal[0] * l.normal[0] + l.normal[1] * l.normal[1] + l.normal[2] * l.normal[2])
                .sqrt();
        MeanLook {
            mean: ImpostorMeanRow {
                // w marks a row with a mean: never 0 for a plant that covers a pixel.
                albedo: [
                    l.albedo[0],
                    l.albedo[1],
                    l.albedo[2],
                    l.coverage.max(f32::MIN_POSITIVE),
                ],
                normal: [l.normal[0], l.normal[1], l.normal[2], l.visibility],
                // Normal spread from the mean normal's length. A plant source holds no roughness,
                // metallic or transmission: written rough, non-metal and opaque (the host that
                // publishes the row holds the materials and may write theirs).
                surface: [(1.0 - coherence).clamp(0.0, 1.0), 1.0, 0.0, 0.0],
                views: [0; 4],
            },
            profile: l.profile,
        }
    });

    // The proxy: the finest level of the whole plant that is within the gate from some width down.
    // Its `.vgeo` simplifies it further for narrower ones.
    let placed: Vec<Placed> = plant
        .placements
        .iter()
        .map(|p| Placed {
            proto: p.prototype,
            m: p.transform,
        })
        .collect();
    let own = coarse::proxy_levels(
        &fulls,
        &placed,
        &foliage,
        &materials,
        &MergeOptions::DEFAULT,
    );
    report.proxy.tries = own.gates;
    let built = own
        .levels
        .into_iter()
        .next()
        .ok_or_else(|| {
            format!(
                "none of the {} levels tried is within the gate at any width",
                own.tried.len()
            )
        })
        .and_then(|level| {
            let proto = &level.proto;
            let (mut positions, mut attributes) = (Vec::new(), Vec::new());
            let indices = append_level(&mut positions, &mut attributes, &proto.verts, &proto.tris);
            let content = proxy_content(plant.source_hash, plant.cook_revision);
            let mesh = helio_vg_build::MeshInput {
                positions: &positions,
                attributes: &attributes,
                attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
                indices: &indices,
                tri_material: &proto.tri_material,
            };
            let options = helio_vg_build::BuildOptions {
                content_id: [content as u64, (content >> 64) as u64],
                resident_levels: 1,
            };
            let vgeo = helio_vg_build::build_vgeo(&mesh, &options)
                .map_err(|e| format!("its virtual geometry could not be built ({e})"))?;
            let pixels = coarse::pixels_within_error(pieces.sphere().1, level.error);
            Ok(PlantProxy {
                content,
                vgeo,
                triangles: proto.tris.len() as u64,
                error: level.error,
                pixels,
                sky: sky.plant,
            })
        });
    let proxy = match built {
        Ok(proxy) => {
            report.proxy.triangles = proxy.triangles;
            report.proxy.error = proxy.error;
            report.proxy.pixels = proxy.pixels;
            Some(proxy)
        }
        Err(reason) => {
            report.proxy.refused = Some(reason);
            None
        }
    };
    let composed = ComposedPlant {
        source_hash: plant.source_hash,
        clade_cook: plant.cook_revision,
        vg_cook: helio_vg_build::COOK_REVISION,
        options_hash: plant.options_hash,
        // The layer's, which the caller has (`crate::clade_prepare`).
        section_overrides: Vec::new(),
        material_foliage: foliage,
        prototypes,
        placements,
        proxy,
        mean_look,
        // Counted by the caller, which reports it (`crate::clade_prepare`).
        hand_over: None,
    };
    Ok((composed, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_build::report::MergedVerdict;
    use helio_clade_format::source::{
        IDENTITY, Piece, Placement, PlantSource, Prototype, SourceMaterial, SourceMesh,
        SourceVertex,
    };
    use helio_clade_format::thinning::PlantTuning;

    /// A bark tube along y: `sides` around, `rings` along, of `radius` and `height`.
    fn tube(sides: u32, rings: u32, radius: f32, height: f32) -> SourceMesh {
        let mut mesh = SourceMesh::default();
        for r in 0..=rings {
            for s in 0..sides {
                let a = s as f32 / sides as f32 * std::f32::consts::TAU;
                let (x, z) = (a.cos(), a.sin());
                mesh.vertices.push(SourceVertex {
                    position: [x * radius, height * r as f32 / rings as f32, z * radius],
                    normal: [x, 0.0, z],
                    uv: [s as f32 / sides as f32, r as f32 / rings as f32],
                });
            }
        }
        for r in 0..rings {
            for s in 0..sides {
                let at = |rr: u32, ss: u32| rr * sides + ss % sides;
                mesh.triangles.push([at(r, s), at(r + 1, s), at(r, s + 1)]);
                mesh.triangles
                    .push([at(r, s + 1), at(r + 1, s), at(r + 1, s + 1)]);
            }
        }
        mesh.triangle_material = vec![0; mesh.triangles.len()];
        mesh
    }

    fn materials() -> Vec<SourceMaterial> {
        vec![
            SourceMaterial {
                name: "bark".into(),
                role: MaterialRole::Solid,
                albedo: String::new(),
                base_color: [0.4; 3],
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

    /// A leaf quad of side `size` in the xy plane, its corner at the origin.
    fn leaf(size: f32) -> SourceMesh {
        SourceMesh {
            vertices: (0..4)
                .map(|i| SourceVertex {
                    position: [(i & 1) as f32 * size, (i >> 1) as f32 * size, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [(i & 1) as f32, (i >> 1) as f32],
                })
                .collect(),
            triangles: vec![[0, 1, 3], [0, 3, 2]],
            triangle_material: vec![1, 1],
        }
    }

    /// A trunk (a bark tube 10 m tall, 0.3 m in radius) with a leaf quad at its top: a plant whose
    /// bark is its own prototype, as a cooked tree's trunk is.
    fn tree() -> PlantSource {
        let mut top = leaf(0.1);
        for v in &mut top.vertices {
            v.position[1] += 10.0;
        }
        PlantSource {
            materials: materials(),
            meshes: vec![tube(16, 24, 0.3, 10.0), top],
            prototypes: vec![
                Prototype {
                    pieces: vec![Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    }],
                },
                Prototype {
                    pieces: vec![Piece {
                        mesh: 1,
                        transform: IDENTITY,
                    }],
                },
            ],
            placements: vec![
                Placement {
                    prototype: 0,
                    transform: IDENTITY,
                },
                Placement {
                    prototype: 1,
                    transform: IDENTITY,
                },
            ],
        }
    }

    /// A small tree: a trunk prototype placed once, and a branch prototype (a twig with 24 leaves
    /// along it) placed 12 times around and up the trunk, at two sizes.
    fn bush() -> PlantSource {
        let mut branch = vec![Piece {
            mesh: 1,
            transform: IDENTITY,
        }];
        for i in 0..24 {
            let (y, side) = (0.05 + i as f32 * 0.04, if i % 2 == 0 { 1.0 } else { -1.0 });
            branch.push(Piece {
                mesh: 2,
                transform: [
                    [side, 0.0, 0.0, side * 0.01],
                    [0.0, 1.0, 0.0, y],
                    [0.0, 0.0, 1.0, 0.002 * (i % 3) as f32],
                ],
            });
        }
        let mut placements = vec![Placement {
            prototype: 0,
            transform: IDENTITY,
        }];
        for k in 0..12 {
            // Lying outward from the trunk: the branch's y axis turned to a horizontal direction.
            let a = k as f32 / 12.0 * std::f32::consts::TAU;
            let (c, s, size) = (a.cos(), a.sin(), if k % 2 == 0 { 1.0 } else { 0.7 });
            placements.push(Placement {
                prototype: 1,
                transform: [
                    [-s * size, c * size, 0.0, c * 0.1],
                    [0.0, 0.0, size, 1.0 + k as f32 * 0.15],
                    [c * size, s * size, 0.0, s * 0.1],
                ],
            });
        }
        PlantSource {
            materials: materials(),
            meshes: vec![tube(12, 16, 0.1, 3.0), tube(6, 8, 0.008, 1.0), leaf(0.06)],
            prototypes: vec![
                Prototype {
                    pieces: vec![Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    }],
                },
                Prototype { pieces: branch },
            ],
            placements,
        }
    }

    /// A cooked plant's bark exists and the cut draws it: from 7 m and 30 m (1440 px, 60 degrees,
    /// tau 1) the trunk prototype's selected clusters are bark (material 0), every bark part draws,
    /// and what they draw is the trunk's full width, not a line (the CPU twin of the cull's rule,
    /// over the clusters and part rows the editor uploads).
    #[test]
    fn a_cooked_plants_bark_clusters_exist_and_are_drawn() {
        let src = tree();
        let plant = helio_clade_build::cook::cook_asset(&src, 1);
        let (composed, _) = cook(&plant).expect("cooks");
        let trunk = composed
            .placements
            .iter()
            .find(|p| p.transform == IDENTITY && p.prototype == 0)
            .map(|p| p.prototype)
            .expect("the trunk is placed");
        let asset = &composed.prototypes[trunk as usize];
        assert!(
            asset.parts.iter().all(|p| p.kind & KIND_SOLID != 0),
            "the trunk's part rows are solid"
        );
        let reader = helio_vg_build::VgeoReader::parse(&asset.vgeo).expect("parses");
        let scale = 1440.0 / (2.0 * 30f32.to_radians().tan());
        for distance in [7.0f32, 30.0] {
            let selected = reader
                .select_clusters(
                    1.0,
                    &helio_vg_build::Projection {
                        eye: [distance, 5.0, 0.0],
                        scale,
                    },
                )
                .expect("selects");
            assert!(!selected.is_empty(), "the trunk draws at {distance} m");
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            let mut drawn = vec![false; asset.parts.len()];
            for s in &selected {
                assert_eq!(
                    s.cluster.counts_material >> 16,
                    0,
                    "a trunk cluster is bark"
                );
                let page = reader.page(s.page_id).expect("page");
                let first = s.cluster.flags >> 8;
                for v in page.vertex_parts(s.cluster_index).expect("parts") {
                    drawn[(first + u32::from(v)) as usize] = true;
                }
                for p in page
                    .decode_cluster(s.cluster_index)
                    .expect("decodes")
                    .positions
                {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            // Every piece draws at one level: each piece has a drawn row.
            let pieces: std::collections::BTreeSet<u32> = asset
                .parts
                .iter()
                .filter(|p| !p.is_cluster())
                .map(|p| p.piece)
                .collect();
            for piece in pieces {
                assert!(
                    asset
                        .parts
                        .iter()
                        .zip(&drawn)
                        .any(|(p, &d)| d && !p.is_cluster() && p.piece == piece),
                    "bark piece {piece} draws at {distance} m"
                );
            }
            let (width, depth, tall) = (hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]);
            assert!(
                width > 0.5 && depth > 0.5 && tall > 9.5,
                "the trunk is drawn whole at {distance} m: {width} x {depth} x {tall}"
            );
        }
    }

    /// The silhouette the skeleton keeps under virtual geometry (Plugin_Meshes#60's gate): the least
    /// IoU of a bark prototype's cut at one pixel of error against all its bark.
    const SKELETON_IOU: f64 = 0.989;
    /// A view whose bark covers fewer pixels than this is not judged: silhouette IoU says nothing of
    /// a thing about a pixel wide.
    const SKELETON_JUDGED_PIXELS: f64 = 500.0;

    /// The triangles the cut of `vgeo` draws from `cam`, `height` pixels tall, at one pixel of error.
    fn skeleton_cut(vgeo: &[u8], cam: &helio_clade_build::fidelity::Camera, height: u32) -> Proto {
        let reader = helio_vg_build::VgeoReader::parse(vgeo).expect("parses");
        let projection = helio_vg_build::Projection {
            eye: cam.eye,
            scale: height as f32 / (2.0 * (cam.fov_y * 0.5).tan()),
        };
        let mut cut = Proto::default();
        for selected in reader.select_clusters(1.0, &projection).expect("selects") {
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

    /// Every bark prototype of the plants named: its cut against its full bark, silhouettes only, from
    /// eight sides level and from below, with the prototype 512, 256 and 128 pixels wide. No device.
    /// `CLADE_SKELETON_SOURCE` is one or more `.plantsrc` paths, separated by `;`.
    #[test]
    #[ignore = "reads plants outside the repository: CLADE_SKELETON_SOURCE"]
    fn the_skeleton_keeps_its_silhouette_under_virtual_geometry() {
        use helio_clade_build::fidelity::{Light, Plant, camera_for, compare, render};
        const SIZE: u32 = 512;
        let paths = std::env::var("CLADE_SKELETON_SOURCE").expect("CLADE_SKELETON_SOURCE");
        let mut failed = Vec::new();
        for path in paths.split(';').filter(|p| !p.is_empty()) {
            let source =
                PlantSource::decode(&std::fs::read(path).expect("reads")).expect("decodes");
            let plant = helio_clade_build::cook::cook_asset(&source, 1);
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
                        .map(|piece| Placed {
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
                            let at =
                                m[k][0] * v.p[0] + m[k][1] * v.p[1] + m[k][2] * v.p[2] + m[k][3];
                            lo[k] = lo[k].min(at);
                            hi[k] = hi[k].max(at);
                        }
                    }
                }
                let centre: [f32; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
                let radius = 0.5 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt();
                let (mut worst, mut sum, mut judged) = (1.0f64, 0.0f64, 0usize);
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
                            let cut = Plant::single(
                                skeleton_cut(&asset.vgeo, &cam, SIZE),
                                materials.clone(),
                            );
                            let want = render(&full, &cam, SIZE, SIZE, 4, &Light::default());
                            let covered: f64 = want.coverage.iter().map(|&c| f64::from(c)).sum();
                            if covered < SKELETON_JUDGED_PIXELS {
                                continue;
                            }
                            let got = render(&cut, &cam, SIZE, SIZE, 4, &Light::default());
                            let iou = compare(&got, &want).iou;
                            worst = worst.min(iou);
                            sum += iou;
                            judged += 1;
                        }
                    }
                }
                if judged == 0 {
                    continue;
                }
                judged_prototypes += 1;
                let mean = sum / judged as f64;
                println!(
                    "{path}: bark prototype {index}: IoU mean {mean:.4}, worst {worst:.4} over {judged} views"
                );
                if worst < SKELETON_IOU {
                    failed.push(format!("{path} prototype {index}: worst {worst:.4}"));
                }
            }
            assert!(
                judged_prototypes > 0,
                "{path}: no bark prototype was judged"
            );
        }
        assert!(
            failed.is_empty(),
            "under {SKELETON_IOU}: {}",
            failed.join(", ")
        );
    }

    /// The composed plant holds what the hierarchy above the pieces came to, and the report says
    /// the same: root clusters a prototype, a merged level's own part row that no rule thins, a
    /// placement's bounds and coarsest error, the mean look, and a proxy exactly when its gate
    /// passed (an ordinary asset: no cluster of it carries parts). The cook is deterministic and
    /// its file reads back.
    #[test]
    fn the_composed_plant_holds_its_hierarchy_and_the_report_agrees() {
        let plant = helio_clade_build::cook::cook_asset(&bush(), 7);
        let (composed, report) = cook(&plant).expect("cooks");
        assert_eq!(
            (composed.clade_cook, composed.vg_cook),
            (
                helio_clade_build::cook::COOK_REVISION,
                helio_vg_build::COOK_REVISION
            )
        );
        assert_eq!(report.prototypes.len(), composed.prototypes.len());
        for (asset, said) in composed.prototypes.iter().zip(&report.prototypes) {
            assert!(
                asset.root_clusters >= 1 && asset.root_clusters == said.root_clusters,
                "{said:?}"
            );
            assert!(
                said.root_error >= said.base_error,
                "a merged level's error is over every piece level kept: {said:?}"
            );
            // The accepted merged levels' rows are the asset's last: one part, never thinned.
            let accepted = said
                .levels
                .iter()
                .filter(|l| matches!(l.verdict, MergedVerdict::Accepted(_)))
                .count();
            let reader = helio_vg_build::VgeoReader::parse(&asset.vgeo).expect("parses");
            let merged_rows = &asset.parts[asset.parts.len() - accepted..];
            assert!(
                merged_rows.iter().all(|p| p.kind & 0xff == KIND_SOLID
                    && p.tube_radius == 0.0
                    && p.level_widen == 1.0
                    && p.radius > 0.0),
                "{merged_rows:?}"
            );
            // Every root is one of them when there is one; its vertices name the row itself.
            let mut roots = 0;
            for page in 0..reader.page_dir.len() as u32 {
                let view = reader.page(page).expect("page");
                for i in 0..view.header.cluster_count {
                    let c = view.cluster(i).expect("cluster");
                    assert!((c.part_index() as usize) < asset.parts.len());
                    if c.flags & helio_vg_format::GpuCluster::FLAG_ROOT != 0 {
                        roots += 1;
                        if accepted > 0 {
                            assert_eq!(
                                c.part_index() as usize,
                                asset.parts.len() - 1,
                                "a root is of the last merged level"
                            );
                            assert!(view.vertex_parts(i).expect("parts").iter().all(|&v| v == 0));
                        }
                    }
                }
            }
            assert_eq!(roots, asset.root_clusters);
        }
        // Each placement's sphere holds its prototype's bounds placed, its error is the
        // prototype's coarsest at its scale, and its rank offset is its first piece's.
        let mut first_piece = 0u32;
        for placement in &composed.placements {
            assert_eq!(placement.rank_base, placement_offset(first_piece));
            first_piece += plant.prototypes[placement.prototype as usize].pieces.len() as u32;
            let asset = &composed.prototypes[placement.prototype as usize];
            let said = &report.prototypes[placement.prototype as usize];
            let bounds = helio_vg_build::VgeoReader::parse(&asset.vgeo)
                .expect("parses")
                .header
                .asset
                .bounds;
            let scale = largest_scale(&placement.transform);
            let centre = apply(&placement.transform, [bounds[0], bounds[1], bounds[2]]);
            assert_eq!(
                placement.sphere,
                [centre[0], centre[1], centre[2], bounds[3] * scale]
            );
            assert!(placement.sphere[3] > 0.0);
            assert_eq!(placement.max_error, said.root_error * scale);
        }
        // The trunk and the branches hide sky from each other.
        assert!(
            composed.placements[1..].iter().all(|p| p.sky != 0),
            "{:?}",
            composed
                .placements
                .iter()
                .map(|p| p.sky)
                .collect::<Vec<_>>()
        );
        let look = &composed.mean_look;
        assert!(
            report.mean_look && look.mean.albedo[3] > 0.0 && look.mean.albedo[3] < 1.0,
            "{look:?}"
        );
        assert!(
            look.mean.albedo[1] > 0.0
                && look.mean.normal[3] > 0.0
                && look.mean.normal[3] <= 1.0
                && look.mean.views == [0; 4],
            "{look:?}"
        );
        assert!(
            look.profile.iter().all(|&p| (0.0..=1.0).contains(&p))
                && look.profile.iter().any(|&p| p > 0.0),
            "{look:?}"
        );
        // A proxy exactly when the gate passed; nothing that failed is written.
        assert_eq!(
            composed.proxy.is_some(),
            report.proxy.refused.is_none(),
            "{:?}",
            report.proxy
        );
        assert!(!report.proxy.tries.is_empty() || report.proxy.refused.is_some());
        if let Some(proxy) = &composed.proxy {
            assert!(
                report
                    .proxy
                    .tries
                    .iter()
                    .any(|t| t.passed() && (t.pixels / proxy.pixels - 1.0).abs() < 1e-3),
                "{:?} at {} px",
                report.proxy,
                proxy.pixels
            );
            assert_eq!(
                (proxy.triangles, proxy.error, proxy.pixels),
                (
                    report.proxy.triangles,
                    report.proxy.error,
                    report.proxy.pixels
                )
            );
            assert!(
                proxy.pixels > 0.0
                    && proxy.pixels <= coarse::GATE_MAX_PIXELS
                    && proxy.triangles > 0
                    && proxy.triangles <= coarse::PROXY_TRIANGLES as u64
            );
            // Its error projects under half a pixel at the width it takes over at.
            let radius = helio_clade_build::cook::from_asset(&plant, Vec::new())
                .0
                .sphere()
                .1;
            assert!(
                proxy.error * proxy.pixels / (2.0 * radius) <= coarse::PROXY_PIXEL_ERROR * 1.0001,
                "{} at {} px",
                proxy.error,
                proxy.pixels
            );
            assert!(proxy.sky.iter().any(|&x| x != 0.0));
            assert_eq!(
                proxy.content,
                proxy_content(plant.source_hash, plant.cook_revision)
            );
            assert!(
                composed
                    .prototypes
                    .iter()
                    .all(|p| p.content != proxy.content)
            );
            let reader = helio_vg_build::VgeoReader::parse(&proxy.vgeo).expect("parses");
            for page in 0..reader.page_dir.len() as u32 {
                for c in reader
                    .page(page)
                    .expect("page")
                    .clusters()
                    .expect("clusters")
                {
                    assert_eq!(
                        c.flags & helio_vg_format::GpuCluster::FLAG_PARTS,
                        0,
                        "a proxy's clusters carry no parts"
                    );
                    assert!((c.counts_material >> 16) < plant.materials.len() as u32);
                }
            }
        } else {
            assert!(report.failures().iter().any(|f| f.key == "proxy"));
        }
        assert_eq!(report.passed(), report.failures().is_empty());
        let bytes = composed.encode();
        assert_eq!(ComposedPlant::decode(&bytes).expect("reads back"), composed);
        assert_eq!(
            cook(&plant).expect("cooks again").0.encode(),
            bytes,
            "deterministic"
        );
    }

    /// A prototype of 1,200 leaves under 64 placements' rank offsets. Every cluster has a row of its
    /// own, which no vertex names, and from any distance no cluster is refused that holds a drawn
    /// leaf. Where the leaves are thinned to one in nine, the clusters kept are near that share, and
    /// nearly every one of them holds a drawn leaf.
    #[test]
    fn at_one_leaf_in_nine_few_clusters_are_kept_and_none_with_a_drawn_leaf_is_lost() {
        use helio_vg_format::composed::{
            ComposedHeader, TEMPORAL, cluster_survives, part_survives,
        };
        let mut src = bush();
        let pieces = (0..1200)
            .map(|i| {
                let (x, y, z) = (
                    (i % 12) as f32 * 0.08,
                    (i / 12 % 10) as f32 * 0.08,
                    (i / 120) as f32 * 0.08,
                );
                Piece {
                    mesh: 2,
                    transform: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z]],
                }
            })
            .collect();
        src.prototypes = vec![Prototype { pieces }];
        src.placements = vec![Placement {
            prototype: 0,
            transform: IDENTITY,
        }];
        let plant = helio_clade_build::cook::cook_asset(&src, 3);
        let (composed, _) = cook(&plant).expect("cooks");
        let asset = &composed.prototypes[0];
        // (error, first row, the rows its vertices name) of every cluster with a row of its own.
        let reader = helio_vg_build::VgeoReader::parse(&asset.vgeo).expect("parses");
        let mut clusters: Vec<(f32, ComposedPart, Vec<ComposedPart>)> = Vec::new();
        for page in 0..reader.page_dir.len() as u32 {
            let view = reader.page(page).expect("page");
            for i in 0..view.header.cluster_count {
                let cluster = view.cluster(i).expect("cluster");
                let first = cluster.part_index() as usize;
                let named: std::collections::BTreeSet<u8> =
                    view.vertex_parts(i).expect("parts").into_iter().collect();
                if asset.parts[first].is_cluster() {
                    assert!(!named.contains(&0), "no vertex names the cluster's own row");
                    clusters.push((
                        cluster.self_error,
                        asset.parts[first],
                        named
                            .iter()
                            .map(|&k| asset.parts[first + usize::from(k)])
                            .collect(),
                    ));
                }
            }
        }
        // What draws the leaves from far away: the packs, all of one error (the leaves are alike).
        let largest = clusters.iter().map(|c| c.0).fold(0.0, f32::max);
        let coarsest: Vec<_> = clusters.iter().filter(|c| c.0 == largest).collect();
        let leaves: usize = coarsest.iter().map(|c| c.2.len()).sum();
        assert_eq!(leaves, 1200, "each leaf once");
        let height = 1440.0;
        let cot = 1.0 / 30f32.to_radians().tan();
        for distance in [5.0f32, 40.0, 80.0, 2000.0] {
            let (mut kept, mut wanted, mut all) = (0usize, 0usize, 0usize);
            let m = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            for frame in 0..64u32 {
                let header = ComposedHeader {
                    tuning: Tuning::DEFAULT.to_gpu(),
                    frame,
                    flags: TEMPORAL,
                    ..Default::default()
                };
                let offset = placement_offset(frame * 1200);
                // Looking along -z from `distance` in front of the leaves.
                let vp = [
                    [cot, 0.0, 0.0, 0.0],
                    [0.0, cot, 0.0, 0.0],
                    [0.0, 0.0, 0.0, -1.0],
                    [0.0, 0.0, 0.1, distance],
                ];
                for (_, row, parts) in &coarsest {
                    let any = parts
                        .iter()
                        .any(|p| part_survives(&header, offset, p, &m, &vp, height));
                    let keeps = cluster_survives(&header, offset, row, &m, &vp, height);
                    assert!(
                        keeps || !any,
                        "a cluster with a drawn leaf is dropped at {distance} m: {row:?}"
                    );
                    kept += usize::from(keeps);
                    wanted += usize::from(any);
                    all += 1;
                }
            }
            println!("{distance} m: {kept} of {all} clusters kept, {wanted} hold a drawn leaf");
            if distance > 1000.0 {
                assert!(
                    kept * 100 <= all * 30,
                    "{kept} of {all} clusters kept at one leaf in nine"
                );
                assert!(
                    kept * 100 <= wanted * 115,
                    "{kept} kept, {wanted} hold a drawn leaf"
                );
            }
        }
    }

    /// What a merged level is compared with: a leaf draws its finest level seen from no
    /// distance, one piece in `max_boost^2` of its coarsest from far away, and never more as it
    /// shrinks; a tube thins to one in the twig cap; bark that is no tube is always whole.
    #[test]
    fn the_pieces_draw_fewer_triangles_as_they_shrink_down_to_their_floor() {
        let t = Tuning::DEFAULT;
        let levels = [
            PieceLevel {
                error: 0.0,
                triangles: 40,
                widen: 1.0,
            },
            PieceLevel {
                error: 0.004,
                triangles: 8,
                widen: 1.0,
            },
        ];
        let kind = |foliage: bool, tube_radius: f32| PieceKind {
            radius: 0.05,
            tube_radius,
            needle: false,
            solid: !foliage,
            foliage,
            plant: PlantTuning::NONE,
        };
        let leaf = kind(true, 0.0);
        assert_eq!(drawn_by_piece(&levels, &leaf, f32::INFINITY), 40.0);
        assert!(
            (drawn_by_piece(&levels, &leaf, 0.0) - 8.0 / f64::from(t.max_boost * t.max_boost))
                .abs()
                < 1e-6
        );
        let mut last = f64::MAX;
        for px in [4000.0f32, 400.0, 100.0, 40.0, 15.0, 5.0, 1.0, 0.1] {
            let drawn = drawn_by_piece(&levels, &leaf, px);
            assert!(drawn <= last, "{drawn} at {px} px after {last}");
            last = drawn;
        }
        let twig = kind(false, 0.004);
        assert!(
            (drawn_by_piece(&levels, &twig, 0.0) - 8.0 / f64::from(t.max_twig_widen)).abs() < 1e-6
        );
        assert_eq!(drawn_by_piece(&levels, &twig, f32::INFINITY), 40.0);
        let limb = kind(false, 0.0);
        assert_eq!(
            (
                drawn_by_piece(&levels, &limb, 0.0),
                drawn_by_piece(&levels, &limb, f32::INFINITY)
            ),
            (8.0, 40.0)
        );
        assert_eq!(drawn_by_piece(&[], &limb, 1.0), 0.0);
    }

    /// A mirrored piece of a prototype draws the side its source does, and every vertex's tangent
    /// frame follows its uvs, in every cluster of every level of the leaves. The plant is a leaf facing +z,
    /// u along +x and v along +y (so the engine's bitangent is -y), placed once as it is and once
    /// mirrored in x. Failed before: the mirrored leaf faced -z, and every tangent ran along y.
    #[test]
    fn a_mirrored_piece_keeps_its_front_face_and_tangents_follow_the_uvs() {
        let mirrored: Affine = [
            [-1.0, 0.0, 0.0, -0.2],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let src = PlantSource {
            materials: materials(),
            meshes: vec![leaf(0.1)],
            prototypes: vec![Prototype {
                pieces: vec![
                    Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    },
                    Piece {
                        mesh: 0,
                        transform: mirrored,
                    },
                ],
            }],
            placements: vec![Placement {
                prototype: 0,
                transform: IDENTITY,
            }],
        };
        let (composed, _) = cook(&helio_clade_build::cook::cook_asset(&src, 1)).expect("cooks");
        let asset = &composed.prototypes[0];
        let reader = helio_vg_build::VgeoReader::parse(&asset.vgeo).expect("parses");
        let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| a[k] - b[k]) };
        let dot = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f32>();
        let (mut seen, mut left) = (0u32, 0u32);
        for page_id in 0..reader.page_dir.len() as u32 {
            let page = reader.page(page_id).expect("page");
            for cluster in 0..page.header.cluster_count {
                let decoded = page.decode_cluster(cluster).expect("decodes");
                let first = page.cluster(cluster).expect("cluster").part_index() as usize;
                let named = page.vertex_parts(cluster).expect("parts");
                let attribute = |i: usize| {
                    let at = i * helio_vg_format::ATTR_STRIDE as usize;
                    helio_vg_format::VertexAttr::decode(&decoded.attributes[at..])
                        .expect("a record")
                };
                for tri in &decoded.tris {
                    let [a, b, c] = tri.map(usize::from);
                    // A merged level's stand-ins are not the leaves' own triangles.
                    if asset.parts[first + usize::from(named[a])].kind & KIND_FOLIAGE == 0 {
                        continue;
                    }
                    let (p, uv) = (
                        [a, b, c].map(|i| decoded.positions[i]),
                        [a, b, c].map(|i| attribute(i).uv0),
                    );
                    let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
                    let face = e1[0] * e2[1] - e1[1] * e2[0];
                    if face.abs() < 1e-8 {
                        continue;
                    }
                    assert!(
                        face > 0.0,
                        "a triangle faces away from its leaf's front: {p:?}"
                    );
                    let (d1, d2) = (
                        [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]],
                        [uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]],
                    );
                    let det = d1[0] * d2[1] - d1[1] * d2[0];
                    // A triangle of no uv area has no direction of u to hold a tangent against.
                    if det.abs() < 1e-6 {
                        continue;
                    }
                    let along_u = normalized(std::array::from_fn(|k| {
                        (e1[k] * d2[1] - e2[k] * d1[1]) / det
                    }));
                    let along_v = normalized(std::array::from_fn(|k| {
                        (e2[k] * d1[0] - e1[k] * d2[0]) / det
                    }));
                    for i in [a, b, c] {
                        let at = attribute(i);
                        let (n, t) = (at.normal, at.tangent);
                        assert!(n[2] > 0.99, "{n:?}");
                        assert!(
                            dot(t, along_u) > 0.95,
                            "the tangent {t:?} is not along u {along_u:?}"
                        );
                        let bitangent: [f32; 3] = std::array::from_fn(|k| {
                            (n[(k + 1) % 3] * t[(k + 2) % 3] - n[(k + 2) % 3] * t[(k + 1) % 3])
                                * at.bitangent_sign
                        });
                        assert!(
                            dot(bitangent, along_v) < -0.95,
                            "the bitangent {bitangent:?} does not point up the image"
                        );
                    }
                    seen += 1;
                    left += u32::from(p[0][0] < -0.05);
                }
            }
        }
        assert!(
            left > 0 && seen > left,
            "both the leaf and its mirror image are in the asset: {left} of {seen}"
        );
    }

    /// The inverse of an affine transform (rows of 3x4).
    fn inverse(m: &Affine) -> Affine {
        let co = normal_matrix(m);
        let det = m[0][0] * co[0][0] + m[0][1] * co[0][1] + m[0][2] * co[0][2];
        // inverse = cofactor^T / det.
        let inv: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| co[c][r] / det));
        std::array::from_fn(|r| {
            let t = -(inv[r][0] * m[0][3] + inv[r][1] * m[1][3] + inv[r][2] * m[2][3]);
            [inv[r][0], inv[r][1], inv[r][2], t]
        })
    }

    #[test]
    fn the_inverse_undoes_a_placement() {
        let m: Affine = [
            [0.0, -2.0, 0.0, 3.0],
            [2.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 2.0, 0.5],
        ];
        let p = [0.3, -0.7, 1.1];
        let back = apply(&inverse(&m), apply(&m, p));
        assert!((0..3).all(|k| (back[k] - p[k]).abs() < 1e-5), "{back:?}");
    }

    /// The clusters and triangles the CPU cut draws of a composed plant's placements (1440 px high,
    /// 60 degrees) at four distances and two pixel errors.
    fn print_cut(name: &str, composed: &ComposedPlant) {
        let scale = 1440.0 / (2.0 * 30f32.to_radians().tan());
        let readers: Vec<helio_vg_build::VgeoReader<'_>> = composed
            .prototypes
            .iter()
            .map(|p| helio_vg_build::VgeoReader::parse(&p.vgeo).expect("parses"))
            .collect();
        println!(
            "{name}: root clusters {:?}",
            composed
                .prototypes
                .iter()
                .map(|p| p.root_clusters)
                .collect::<Vec<_>>()
        );
        let centre: [f32; 3] = std::array::from_fn(|k| {
            composed.placements.iter().map(|p| p.sphere[k]).sum::<f32>()
                / composed.placements.len().max(1) as f32
        });
        for tau in [0.5f32, 8.0] {
            for distance in [15.0f32, 30.0, 60.0, 120.0] {
                let eye = [centre[0] + distance, centre[1], centre[2]];
                let (mut clusters, mut triangles) = (0u64, 0u64);
                for placement in &composed.placements {
                    let projection = helio_vg_build::Projection {
                        eye: apply(&inverse(&placement.transform), eye),
                        scale,
                    };
                    let selected = readers[placement.prototype as usize]
                        .select_clusters(tau, &projection)
                        .expect("selects");
                    clusters += selected.len() as u64;
                    triangles += selected
                        .iter()
                        .map(|s| u64::from(s.cluster.tri_count()))
                        .sum::<u64>();
                }
                println!(
                    "  {tau} px at {distance:>3} m: {clusters:>7} clusters, {triangles:>8} triangles, {:.0} a cluster",
                    triangles as f64 / clusters.max(1) as f64
                );
            }
        }
    }

    /// Compares the composed file on disk with what the current code cooks from the same `.clade`
    /// (`--ignored`; a measurement, it writes nothing). `CLADE_COOKED` names the `.clade`; its
    /// `.cladevg` is read from beside it.
    #[test]
    #[ignore = "a measurement; needs a .clade file from outside the repository"]
    fn compare_a_cooked_plant_with_the_file_on_disk() {
        let Some(path) = std::env::var_os("CLADE_COOKED").map(std::path::PathBuf::from) else {
            eprintln!("CLADE_COOKED is not set");
            return;
        };
        let before = ComposedPlant::decode(
            &std::fs::read(path.with_extension("cladevg")).expect("reads the composed file"),
        )
        .expect("decodes it");
        print_cut("on disk", &before);
        let plant =
            Clade::decode(&std::fs::read(&path).expect("reads the plant")).expect("decodes it");
        let (after, report) = cook(&plant).expect("cooks");
        print_cut("now", &after);
        for line in report.lines(64) {
            println!("{line}");
        }
    }

    /// Cooks the plant source named by `CLADE_SOURCE` into its composed form and prints what it
    /// holds (`--ignored`; a measurement, not a gate): the hierarchy's report, then the clusters
    /// and triangles on the CPU cut (1440 px, 60 degrees, tau 1) at 15, 30, 60 and 120 m, as
    /// placements and as the proxy. With `CLADE_OUT` set, writes the `.cladevg`.
    #[test]
    #[ignore = "a measurement; needs a .clade file from outside the repository"]
    fn cook_a_source_and_report() {
        let Some(path) = std::env::var_os("CLADE_SOURCE") else {
            eprintln!("CLADE_SOURCE is not set");
            return;
        };
        let bytes = std::fs::read(&path).expect("reads the source");
        let source = helio_clade_format::source::PlantSource::decode(&bytes).expect("decodes");
        let started = std::time::Instant::now();
        let plant =
            helio_clade_build::cook::cook_asset(&source, helio_clade_format::fnv1a64(&bytes));
        let cooked = started.elapsed();
        let started = std::time::Instant::now();
        let (composed, report) = cook(&plant).expect("cooks");
        let encoded = composed.encode();
        println!(
            "cook {:.1} s, composed {:.1} s: {} prototypes, {} placements, {} part rows, {} triangles in the assets, {:.1} MB",
            cooked.as_secs_f32(),
            started.elapsed().as_secs_f32(),
            composed.prototypes.len(),
            composed.placements.len(),
            composed
                .prototypes
                .iter()
                .map(|p| p.parts.len())
                .sum::<usize>(),
            composed.prototypes.iter().map(|p| p.triangles).sum::<u64>(),
            encoded.len() as f64 / 1e6
        );
        for (i, p) in composed.prototypes.iter().enumerate() {
            println!(
                "  prototype {i}: {} part rows, {} triangles, {} root clusters, vgeo {:.2} MB",
                p.parts.len(),
                p.triangles,
                p.root_clusters,
                p.vgeo.len() as f64 / 1e6
            );
        }
        for line in report.lines(64) {
            println!("{line}");
        }
        let radius = helio_clade_build::cook::from_asset(&plant, Vec::new())
            .0
            .sphere();
        let scale = 1440.0 / (2.0 * 30f32.to_radians().tan());
        let readers: Vec<helio_vg_build::VgeoReader<'_>> = composed
            .prototypes
            .iter()
            .map(|p| helio_vg_build::VgeoReader::parse(&p.vgeo).expect("parses"))
            .collect();
        let proxy = composed
            .proxy
            .as_ref()
            .map(|p| helio_vg_build::VgeoReader::parse(&p.vgeo).expect("parses"));
        for distance in [15.0f32, 30.0, 60.0, 120.0] {
            let eye = [radius.0[0] + distance, radius.0[1], radius.0[2]];
            let (mut clusters, mut triangles) = (0u64, 0u64);
            for placement in &composed.placements {
                let local = apply(&inverse(&placement.transform), eye);
                let selected = readers[placement.prototype as usize]
                    .select_clusters(1.0, &helio_vg_build::Projection { eye: local, scale })
                    .expect("selects");
                clusters += selected.len() as u64;
                triangles += selected
                    .iter()
                    .map(|s| u64::from(s.cluster.tri_count()))
                    .sum::<u64>();
            }
            let as_proxy = proxy.as_ref().map(|reader| {
                let selected = reader
                    .select_clusters(1.0, &helio_vg_build::Projection { eye, scale })
                    .expect("selects");
                (
                    selected.len(),
                    selected
                        .iter()
                        .map(|s| u64::from(s.cluster.tri_count()))
                        .sum::<u64>(),
                )
            });
            let width = 2.0 * radius.1 * scale / distance;
            println!(
                "  cut at {distance} m ({width:.0} px wide): placements {clusters} clusters, {triangles} triangles; proxy {as_proxy:?}"
            );
        }
        assert_eq!(
            ComposedPlant::decode(&encoded)
                .expect("reads back")
                .encode(),
            encoded
        );
        if let Some(out) = std::env::var_os("CLADE_OUT") {
            std::fs::write(out, &encoded).expect("writes");
        }
    }
}
