//! The cook of a plant's composed form (`crate::clade_vg`): the editor's and the packager's
//! side, never a game's (feature `prepare`).

use helio_clade_build::cook::{drawn_positions, from_asset, principal_axis};
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::{Affine, MaterialRole};
use helio_vg_format::composed::ComposedPart;

use crate::clade_vg::{ComposedPlacement, ComposedPlant, PrototypeAsset};

/// `MP_KIND_*` of the part rules (`helio_clade_format::thinning`, `thinning.wgsl`).
const KIND_NEEDLE: u32 = 1;
const KIND_SOLID: u32 = 2;
const KIND_FOLIAGE: u32 = 4;

/// The content id of prototype `prototype` of the plant cooked from the source whose hash is
/// `source_hash` (stable: the VG runtime's asset identity and the cache key; a new composed format
/// is a new identity).
pub fn prototype_content(source_hash: u64, cook_revision: u32, prototype: usize) -> u128 {
    let words = [source_hash, u64::from(cook_revision), prototype as u64, u64::from(helio_vg_build::COOK_REVISION), u64::from(crate::clade_vg::VERSION)];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let lo = helio_clade_format::fnv1a64(&bytes);
    let hi = helio_clade_format::fnv1a64(&[&bytes[..], b"composed"].concat());
    (u128::from(hi) << 64 | u128::from(lo)).max(1)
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
    (0..3).map(|c| (m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]).sqrt()).fold(0.0, f32::max)
}

/// Any unit vector orthogonal to `n` (a tangent where the source has none).
fn orthogonal(n: [f32; 3]) -> [f32; 3] {
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    normalized([a[1] * n[2] - a[2] * n[1], a[2] * n[0] - a[0] * n[2], a[0] * n[1] - a[1] * n[0]])
}

/// The plant's prototypes as composed assets (module doc).
pub fn cook(plant: &Clade) -> Result<ComposedPlant, String> {
    let (_, cooked) = from_asset(plant, Vec::new());
    let mut prototypes = Vec::with_capacity(plant.prototypes.len());
    for (index, prototype) in plant.prototypes.iter().enumerate() {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut attributes: Vec<u8> = Vec::new();
        let mut indices: Vec<Vec<u32>> = Vec::new();
        let mut materials: Vec<Vec<u32>> = Vec::new();
        let mut errors: Vec<f32> = Vec::new();
        // Per piece: its chain's length and its bundling class (`helio_vg_build::PartChain::class`).
        let mut chain_lengths: Vec<(usize, u32)> = Vec::new();
        let mut parts = Vec::new();
        for (piece_index, piece) in prototype.pieces.iter().enumerate() {
            let mesh = piece.mesh as usize;
            let (Some(chain), Some(shape)) = (cooked.chains.get(mesh), cooked.shapes.get(mesh)) else {
                return Err(format!("prototype {index}: piece {piece_index} names mesh {mesh}, which the plant does not hold"));
            };
            let t = &piece.transform;
            let scale = largest_scale(t);
            let nm = normal_matrix(t);
            let leafy = plant.meshes[mesh].levels[0]
                .triangle_material
                .iter()
                .any(|&k| plant.materials.get(k as usize).is_some_and(|m| m.role == MaterialRole::Foliage));
            let solid = !leafy;
            let axis = match (shape.needle_axis, shape.tube_radius > 0.0) {
                (Some(axis), _) => normalized(apply_dir(t, axis)),
                (None, true) => {
                    let l0 = &chain[0].proto;
                    normalized(apply_dir(t, principal_axis(l0).0))
                }
                _ => [0.0; 3],
            };
            let kind = if shape.needle_axis.is_some() { KIND_NEEDLE } else { 0 }
                | if solid { KIND_SOLID } else { 0 }
                | if leafy && !plant.meshes[mesh].levels[0].triangle_material.iter().any(|&k| {
                    plant.materials.get(k as usize).is_some_and(|m| m.role != MaterialRole::Foliage)
                }) {
                    KIND_FOLIAGE
                } else {
                    0
                };
            // Pieces that thin and enlarge alike bundle together: the same kind, tube or not.
            chain_lengths.push((chain.len(), kind | u32::from(shape.tube_radius > 0.0) << 8));
            for (level, rep) in chain.iter().enumerate() {
                let drawn = drawn_positions(&rep.proto, shape, rep.grow, rep.widen);
                if drawn.len() != rep.proto.verts.len() {
                    return Err(format!("prototype {index}: piece {piece_index}: drawn vertices differ from the level's"));
                }
                let base = positions.len() as u32;
                for (p, v) in drawn.iter().zip(&rep.proto.verts) {
                    positions.push(apply(t, *p));
                    let n = normalized(std::array::from_fn(|r| nm[r][0] * v.n[0] + nm[r][1] * v.n[1] + nm[r][2] * v.n[2]));
                    attributes.extend_from_slice(
                        &helio_vg_format::VertexAttr { normal: n, tangent: orthogonal(n), bitangent_sign: 1.0, uv0: v.uv, uv1: [0.0; 2] }
                            .encode(),
                    );
                }
                indices.push(rep.proto.tris.iter().flat_map(|tri| tri.map(|i| base + i)).collect());
                materials.push(rep.proto.tri_material.clone());
                errors.push(rep.error * scale);
                parts.push(ComposedPart {
                    centre: apply(t, shape.centre),
                    radius: shape.radius * scale,
                    axis,
                    tube_radius: shape.tube_radius * scale,
                    piece: piece_index as u32,
                    kind: kind | (level as u32) << helio_vg_format::composed::KIND_LEVEL_SHIFT,
                    level_widen: rep.widen,
                    exponents: plant.kind_word(),
                });
            }
        }
        let mut level = 0usize;
        let chains: Vec<helio_vg_build::PartChain<'_>> = chain_lengths
            .iter()
            .map(|&(n, class)| {
                let levels = (level..level + n)
                    .map(|l| helio_vg_build::PartLevel { indices: &indices[l], tri_material: &materials[l], error: errors[l] })
                    .collect();
                level += n;
                helio_vg_build::PartChain { levels, class }
            })
            .collect();
        let content = prototype_content(plant.source_hash, plant.cook_revision, index);
        let input = helio_vg_build::PartChainsInput {
            positions: &positions,
            attributes: &attributes,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &chains,
        };
        let options = helio_vg_build::BuildOptions { content_id: [content as u64, (content >> 64) as u64], resident_levels: 1 };
        let asset = helio_vg_build::build_part_chains(&input, &options).map_err(|e| format!("prototype {index}: {e}"))?;
        let triangles = indices.iter().map(|i| i.len() as u64 / 3).sum();
        // The part table in the asset's row order (a bundle's rows consecutive).
        let parts = asset.rows.iter().map(|&row| parts[row as usize]).collect();
        prototypes.push(PrototypeAsset { content, vgeo: asset.vgeo, parts, triangles });
    }
    let mut placements = Vec::with_capacity(plant.placements.len());
    let mut rank = 0u32;
    for placement in &plant.placements {
        placements.push(ComposedPlacement { prototype: placement.prototype, transform: placement.transform, rank_base: rank });
        rank += plant.prototypes.get(placement.prototype as usize).map_or(0, |p| p.pieces.len() as u32);
    }
    Ok(ComposedPlant {
        source_hash: plant.source_hash,
        clade_cook: plant.cook_revision,
        vg_cook: helio_vg_build::COOK_REVISION,
        material_foliage: plant.materials.iter().map(|m| m.role == MaterialRole::Foliage).collect(),
        prototypes,
        placements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_format::source::{Piece, PlantSource, Placement, Prototype, SourceMaterial, SourceMesh, SourceVertex, IDENTITY};

    /// A trunk (a bark tube 10 m tall, 0.3 m in radius) with a leaf quad at its top: a plant whose
    /// bark is its own prototype, as a cooked tree's trunk is.
    fn tree() -> PlantSource {
        let (sides, rings, radius, height) = (16u32, 24u32, 0.3f32, 10.0f32);
        let mut trunk = SourceMesh::default();
        for r in 0..=rings {
            for s in 0..sides {
                let a = s as f32 / sides as f32 * std::f32::consts::TAU;
                let (x, z) = (a.cos(), a.sin());
                trunk.vertices.push(SourceVertex { position: [x * radius, height * r as f32 / rings as f32, z * radius], normal: [x, 0.0, z], uv: [s as f32 / sides as f32, r as f32 / rings as f32] });
            }
        }
        for r in 0..rings {
            for s in 0..sides {
                let at = |rr: u32, ss: u32| rr * sides + ss % sides;
                trunk.triangles.push([at(r, s), at(r + 1, s), at(r, s + 1)]);
                trunk.triangles.push([at(r, s + 1), at(r + 1, s), at(r + 1, s + 1)]);
            }
        }
        trunk.triangle_material = vec![0; trunk.triangles.len()];
        let leaf = SourceMesh {
            vertices: (0..4).map(|i| SourceVertex { position: [(i & 1) as f32 * 0.1, height + (i >> 1) as f32 * 0.1, 0.0], normal: [0.0, 0.0, 1.0], uv: [(i & 1) as f32, (i >> 1) as f32] }).collect(),
            triangles: vec![[0, 1, 3], [0, 3, 2]],
            triangle_material: vec![1, 1],
        };
        PlantSource {
            materials: vec![
                SourceMaterial { name: "bark".into(), role: MaterialRole::Solid, albedo: String::new(), base_color: [0.4; 3], alpha_cutoff: None, two_sided: false },
                SourceMaterial { name: "leaf".into(), role: MaterialRole::Foliage, albedo: String::new(), base_color: [0.2, 0.5, 0.1], alpha_cutoff: Some(0.5), two_sided: true },
            ],
            meshes: vec![trunk, leaf],
            prototypes: vec![Prototype { pieces: vec![Piece { mesh: 0, transform: IDENTITY }] }, Prototype { pieces: vec![Piece { mesh: 1, transform: IDENTITY }] }],
            placements: vec![Placement { prototype: 0, transform: IDENTITY }, Placement { prototype: 1, transform: IDENTITY }],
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
        let composed = cook(&plant).expect("cooks");
        let trunk = composed.placements.iter().find(|p| p.transform == IDENTITY && p.prototype == 0).map(|p| p.prototype).expect("the trunk is placed");
        let asset = &composed.prototypes[trunk as usize];
        assert!(asset.parts.iter().all(|p| p.kind & KIND_SOLID != 0), "the trunk's part rows are solid");
        let reader = helio_vg_build::VgeoReader::parse(&asset.vgeo).expect("parses");
        let scale = 1440.0 / (2.0 * 30f32.to_radians().tan());
        for distance in [7.0f32, 30.0] {
            let selected = reader.select_clusters(1.0, &helio_vg_build::Projection { eye: [distance, 5.0, 0.0], scale }).expect("selects");
            assert!(!selected.is_empty(), "the trunk draws at {distance} m");
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            let mut drawn = vec![false; asset.parts.len()];
            for s in &selected {
                assert_eq!(s.cluster.counts_material >> 16, 0, "a trunk cluster is bark");
                let page = reader.page(s.page_id).expect("page");
                let first = s.cluster.flags >> 8;
                for v in page.vertex_parts(s.cluster_index).expect("parts") {
                    drawn[(first + u32::from(v)) as usize] = true;
                }
                for p in page.decode_cluster(s.cluster_index).expect("decodes").positions {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            // Every piece draws at one level: each piece has a drawn row.
            let pieces: std::collections::BTreeSet<u32> = asset.parts.iter().map(|p| p.piece).collect();
            for piece in pieces {
                assert!(asset.parts.iter().zip(&drawn).any(|(p, &d)| d && p.piece == piece), "bark piece {piece} draws at {distance} m");
            }
            let (width, depth, tall) = (hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]);
            assert!(width > 0.5 && depth > 0.5 && tall > 9.5, "the trunk is drawn whole at {distance} m: {width} x {depth} x {tall}");
        }
    }

    /// Cooks the plant source named by `CLADE_SOURCE` into its composed form and prints what it
    /// holds (`--ignored`; a measurement, not a gate). With `CLADE_OUT` set, writes the `.cladevg`.
    #[test]
    #[ignore]
    fn cook_a_source_and_report() {
        let Some(path) = std::env::var_os("CLADE_SOURCE") else {
            eprintln!("CLADE_SOURCE is not set");
            return;
        };
        let bytes = std::fs::read(&path).expect("reads the source");
        let source = helio_clade_format::source::PlantSource::decode(&bytes).expect("decodes");
        let started = std::time::Instant::now();
        let plant = helio_clade_build::cook::cook_asset(&source, helio_clade_format::fnv1a64(&bytes));
        let cooked = started.elapsed();
        let started = std::time::Instant::now();
        let composed = cook(&plant).expect("cooks");
        let encoded = composed.encode();
        println!(
            "cook {:.1} s, composed {:.1} s: {} prototypes, {} placements, {} part rows, {} triangles in the assets, {:.1} MB",
            cooked.as_secs_f32(),
            started.elapsed().as_secs_f32(),
            composed.prototypes.len(),
            composed.placements.len(),
            composed.prototypes.iter().map(|p| p.parts.len()).sum::<usize>(),
            composed.prototypes.iter().map(|p| p.triangles).sum::<u64>(),
            encoded.len() as f64 / 1e6
        );
        for (i, p) in composed.prototypes.iter().enumerate() {
            println!("  prototype {i}: {} part rows, {} triangles, vgeo {:.2} MB", p.parts.len(), p.triangles, p.vgeo.len() as f64 / 1e6);
        }
        assert_eq!(ComposedPlant::decode(&encoded).expect("reads back").encode(), encoded);
        if let Some(out) = std::env::var_os("CLADE_OUT") {
            std::fs::write(out, &encoded).expect("writes");
        }
    }
}
