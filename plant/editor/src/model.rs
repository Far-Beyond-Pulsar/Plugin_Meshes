//! What the Clade editor shows, as plain data: the plant's building blocks and pieces, what each draws at a
//! distance, how the plant compares with its original mesh, and what needs attention. Built in an editor task from
//! the open [`Document`] and read by every view; no UI and no GPU here, so it is tested without a window.

use std::path::PathBuf;

use helio_clade_build::cook::{DEFAULT_PIXEL_ERROR, Rep, largest_scale};
use helio_clade_build::fidelity::{Material, Plant};
use helio_clade_build::raster::{self, Look};

use crate::composed::{self, Cut};
use crate::document::{Document, Freshness, group};
use crate::drawn::{self, Drawn};
use crate::original;

pub use crate::pictures::Pictures;

/// The distances the editor compares at, in metres.
pub const DISTANCES: [f32; 4] = [10.0, 25.0, 60.0, 150.0];

/// The sides the plant is compared from, 45 degrees apart: `Picture::Difference::side` is below this, and
/// [`Match`] averages over all of them.
pub const SIDES: u32 = 8;

/// One detail level of a block or a piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// Triangles of one copy.
    pub triangles: u64,
    /// The distance from which the plant draws it, in metres (0: from close up).
    pub used_from: f32,
}

/// A distinct mesh of the plant.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    /// Its index among the plant's meshes.
    pub mesh: u32,
    /// The index in [`Model::blocks`] of the block that uses it.
    pub block: usize,
    pub leaf: bool,
    /// "Leaf 12", "Twig 3".
    pub name: String,
    /// Copies in the whole plant.
    pub copies: u64,
    /// Its longest side in metres, as large as its copies are on average.
    pub size: f32,
    /// Finest first; never empty.
    pub levels: Vec<Level>,
}

/// A prototype: a branch with its twigs and leaves, or the trunk.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub prototype: u32,
    /// "Leafy branch A", "Trunk and limbs".
    pub name: String,
    pub copies: u32,
    /// As [`Piece::size`].
    pub size: f32,
    /// Pieces placed in one copy, and how many of them are leaves.
    pub placed: u32,
    pub leaves: u32,
    /// Indices in [`Model::pieces`], leaves first, larger first.
    pub pieces: Vec<usize>,
    /// Finest first: as the renderer has them, where the plant is built (the branch merged into one mesh among them),
    /// else every piece at its level `n` (or its coarsest).
    pub levels: Vec<Level>,
}

/// What the plant draws at one of [`DISTANCES`], per block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtDistance {
    pub triangles: Vec<u64>,
    pub leaves_drawn: Vec<u64>,
    pub leaves: Vec<u64>,
    /// The level (index in [`Block::levels`]) most of the block's triangles come from.
    pub level: Vec<usize>,
    /// Copies of each block drawn as one merged mesh instead of its pieces.
    pub merged: Vec<u32>,
    /// The triangles of the whole plant drawn as one mesh, with no blocks in it.
    pub whole: Option<u64>,
}

impl AtDistance {
    pub fn total(&self) -> u64 {
        self.whole.unwrap_or_else(|| self.triangles.iter().sum())
    }
}

/// How the plant's picture compares with the original's at one distance, averaged over eight sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    /// Covered by both, over covered by either (0 to 1).
    pub outline: f32,
    /// The plant's covered area over the original's.
    pub area: f32,
}

/// The mesh the plant stands for.
#[derive(Clone, Debug, PartialEq)]
pub struct Original {
    pub path: PathBuf,
    pub triangles: u64,
}

/// What clicking a [`Concern`] shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Show {
    /// An index in [`DISTANCES`].
    Distance(usize),
    Block(usize),
}

/// Something wrong with the plant, in plain words.
#[derive(Clone, Debug, PartialEq)]
pub struct Concern {
    pub serious: bool,
    pub title: String,
    pub detail: String,
    pub show: Show,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub blocks: Vec<Block>,
    pub pieces: Vec<Piece>,
    pub at: [AtDistance; DISTANCES.len()],
    /// `None`: the plant has no original mesh beside it.
    pub original: Option<Original>,
    /// `None` until it is measured (it draws pictures: slower than the rest), or without an original.
    pub matches: [Option<Match>; DISTANCES.len()],
    pub concerns: Vec<Concern>,
}

/// The model of an open plant; `None` when neither of its files reads. [`Model::matches`] is not measured here.
/// Reads files (the original's geometry too when its format does not say its triangles): in an editor task.
pub fn build(doc: &Document) -> Option<Model> {
    let drawn = Drawn::of(doc)?;
    let blocks_of = drawn.prototypes();
    // Per prototype: its copies, and the sum of their scales.
    let mut placed = vec![0u32; blocks_of.len()];
    let mut scales = vec![0.0f32; blocks_of.len()];
    for (prototype, m) in doc.placements() {
        placed[prototype as usize] += 1;
        scales[prototype as usize] += largest_scale(&m);
    }
    // Per mesh: copies in the plant, its largest scale there (what decides its levels) and the sum of its scales.
    let mut uses: Vec<Option<(u64, f32, f32)>> = vec![None; drawn.mesh_count()];
    for (p, pieces) in blocks_of.iter().enumerate() {
        for piece in pieces {
            let scale = largest_scale(&piece.m);
            let (copies, most, sum) = uses[piece.proto as usize].get_or_insert((0, 0.0, 0.0));
            *copies += u64::from(placed[p]);
            *most = most.max(scale * drawn.placed_scale[p]);
            *sum += scale * scales[p];
        }
    }
    let boxes: Vec<f32> = (0..uses.len())
        .map(|m| {
            drawn
                .piece(m as u32, 0)
                .map_or(0.0, |piece| longest_side(&piece))
        })
        .collect();

    let at = DISTANCES.map(|d| at_distance(&drawn, blocks_of.len(), d));
    let mut blocks: Vec<Block> = (0..blocks_of.len())
        .filter(|&p| placed[p] > 0 && !blocks_of[p].is_empty())
        .map(|p| {
            let count = drawn.block_levels(p as u32);
            let own = || {
                (0..count)
                    .map(|n| Level {
                        triangles: blocks_of[p]
                            .iter()
                            .map(|pl| {
                                at_level(drawn.levels(pl.proto as usize), n)
                                    .map_or(0, |l| l.proto.tris.len() as u64)
                            })
                            .sum(),
                        used_from: blocks_of[p]
                            .iter()
                            .map(|pl| {
                                used_from(
                                    at_level(drawn.levels(pl.proto as usize), n),
                                    n,
                                    largest_scale(&pl.m) * drawn.placed_scale[p],
                                )
                            })
                            .fold(0.0, f32::max),
                    })
                    .collect()
            };
            let levels = match drawn.merged_levels(p as u32) {
                Some(levels) => levels
                    .into_iter()
                    .map(|(triangles, error)| Level {
                        triangles,
                        used_from: composed::used_from(
                            error,
                            drawn.placed_scale[p],
                            drawn::px_per_metre_at_one(),
                        ),
                    })
                    .collect(),
                None => own(),
            };
            Block {
                prototype: p as u32,
                name: String::new(),
                copies: placed[p],
                size: drawn.block(p as u32, 0).map_or(0.0, |b| longest_side(&b)) * scales[p]
                    / placed[p] as f32,
                placed: blocks_of[p].len() as u32,
                leaves: blocks_of[p]
                    .iter()
                    .filter(|pl| drawn.is_leaf(pl.proto as usize))
                    .count() as u32,
                pieces: Vec::new(),
                levels,
            }
        })
        .collect();
    name_blocks(&mut blocks, doc.bounds.map_or(0.0, |b| b.height()));

    // Pieces, block after block: leaves first, larger first.
    let mut pieces: Vec<Piece> = Vec::new();
    let mut piece_of: Vec<Option<usize>> = vec![None; uses.len()];
    let (mut leaves, mut twigs) = (0, 0);
    for b in 0..blocks.len() {
        let mut meshes: Vec<u32> = blocks_of[blocks[b].prototype as usize]
            .iter()
            .map(|pl| pl.proto)
            .collect();
        meshes.sort_unstable();
        meshes.dedup();
        let size = |m: u32| {
            boxes[m as usize]
                * uses[m as usize].map_or(1.0, |(copies, _, sum)| sum / copies.max(1) as f32)
        };
        meshes.sort_by(|&x, &y| {
            drawn
                .is_leaf(y as usize)
                .cmp(&drawn.is_leaf(x as usize))
                .then(size(y).total_cmp(&size(x)))
        });
        for mesh in meshes {
            let index = *piece_of[mesh as usize].get_or_insert_with(|| {
                let leaf = drawn.is_leaf(mesh as usize);
                let number = if leaf { &mut leaves } else { &mut twigs };
                *number += 1;
                let (copies, scale, _) = uses[mesh as usize].unwrap_or((0, 1.0, 1.0));
                let chain = drawn.levels(mesh as usize);
                pieces.push(Piece {
                    mesh,
                    block: b,
                    leaf,
                    name: if leaf {
                        rust_i18n::t!("Clade.Name.Leaf", number = number).to_string()
                    } else {
                        rust_i18n::t!("Clade.Name.Twig", number = number).to_string()
                    },
                    copies,
                    size: size(mesh),
                    levels: chain
                        .iter()
                        .enumerate()
                        .map(|(n, l)| Level {
                            triangles: l.proto.tris.len() as u64,
                            used_from: used_from(Some(l), n, scale),
                        })
                        .collect(),
                });
                pieces.len() - 1
            });
            blocks[b].pieces.push(index);
        }
    }
    let at = at.map(|by_prototype| {
        let of = |v: &[u64]| blocks.iter().map(|b| v[b.prototype as usize]).collect();
        AtDistance {
            triangles: of(&by_prototype.triangles),
            leaves_drawn: of(&by_prototype.leaves_drawn),
            leaves: of(&by_prototype.leaves),
            level: blocks
                .iter()
                .map(|b| by_prototype.level[b.prototype as usize])
                .collect(),
            merged: blocks
                .iter()
                .map(|b| by_prototype.merged[b.prototype as usize])
                .collect(),
            whole: by_prototype.whole,
        }
    });
    let mut model = Model {
        name: doc
            .path
            .file_stem()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        blocks,
        pieces,
        at,
        original: original::count(doc).map(|(path, triangles)| Original { path, triangles }),
        matches: [None; DISTANCES.len()],
        concerns: Vec::new(),
    };
    model.concerns = concerns(&model, doc, &[]);
    Some(model)
}

/// Level `n` of a chain, or its coarsest.
fn at_level(chain: &[Rep], n: usize) -> Option<&Rep> {
    chain.get(n).or(chain.last())
}

/// The distance from which level `n`, its error over a piece enlarged `scale` times, is small enough to be drawn.
fn used_from(level: Option<&Rep>, n: usize, scale: f32) -> f32 {
    if n == 0 {
        0.0
    } else {
        level.map_or(0.0, |l| {
            l.error * scale * drawn::px_per_metre_at_one() / DEFAULT_PIXEL_ERROR
        })
    }
}

/// The longest side of the box around a part, metres.
fn longest_side(part: &Plant) -> f32 {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for pl in &part.placements {
        // The corners in use: the levels of a piece share their vertices.
        let proto = &part.protos[pl.proto as usize];
        for v in proto
            .tris
            .iter()
            .flatten()
            .map(|&i| &proto.verts[i as usize])
        {
            for r in 0..3 {
                let x =
                    pl.m[r][0] * v.p[0] + pl.m[r][1] * v.p[1] + pl.m[r][2] * v.p[2] + pl.m[r][3];
                lo[r] = lo[r].min(x);
                hi[r] = hi[r].max(x);
            }
        }
    }
    (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max)
}

/// What each prototype draws at `distance`, by prototype.
fn at_distance(drawn: &Drawn, prototypes: usize, distance: f32) -> AtDistance {
    let mut out = AtDistance {
        triangles: vec![0; prototypes],
        leaves_drawn: vec![0; prototypes],
        leaves: vec![0; prototypes],
        level: vec![0; prototypes],
        merged: vec![0; prototypes],
        whole: None,
    };
    let chosen = drawn.at(distance);
    for &(prototype, mesh, _) in &chosen {
        out.leaves[prototype as usize] += u64::from(drawn.is_leaf(mesh as usize));
    }
    match drawn.cut(distance) {
        Some(Cut::Whole(triangles)) => {
            out.whole = Some(triangles);
            return out;
        }
        Some(Cut::Copies(copies)) => {
            let mut count = vec![0u64; prototypes];
            for c in copies {
                let p = c.prototype as usize;
                count[p] += 1;
                out.triangles[p] += c.triangles;
                out.leaves_drawn[p] += c.leaves;
                out.merged[p] += u32::from(c.merged);
            }
            for p in 0..prototypes {
                // The level a copy is nearest to in triangles.
                let each = (out.triangles[p] / count[p].max(1)).max(1) as f32;
                let levels = drawn.merged_levels(p as u32).unwrap_or_default();
                let off = |n: usize| (levels[n].0.max(1) as f32 / each).ln().abs();
                out.level[p] = (0..levels.len())
                    .min_by(|&a, &b| off(a).total_cmp(&off(b)))
                    .unwrap_or(0);
            }
            return out;
        }
        None => {}
    }
    let mut by_level: Vec<Vec<u64>> = (0..prototypes)
        .map(|p| vec![0; drawn.block_levels(p as u32)])
        .collect();
    for (prototype, mesh, choice) in chosen {
        let (p, leaf) = (prototype as usize, drawn.is_leaf(mesh as usize));
        if choice.scale > 0.0 {
            let triangles = drawn.levels(mesh as usize)[choice.rep].proto.tris.len() as u64;
            out.leaves_drawn[p] += u64::from(leaf);
            out.triangles[p] += triangles;
            by_level[p][choice.rep] += triangles;
        }
    }
    for (level, sums) in out.level.iter_mut().zip(&by_level) {
        // The finest of equals.
        *level = (0..sums.len()).rev().max_by_key(|&n| sums[n]).unwrap_or(0);
    }
    out
}

/// A, B, ... Z, AA, AB, ...
fn letter(mut n: usize) -> String {
    let mut out = String::new();
    loop {
        out.insert(0, (b'A' + (n % 26) as u8) as char);
        if n < 26 {
            return out;
        }
        n = n / 26 - 1;
    }
}

/// Orders and names the blocks: branches with leaves by triangles, then bare ones, then the trunk: the block placed
/// once that spans the plant (at least half its height).
fn name_blocks(blocks: &mut [Block], height: f32) {
    let trunk = blocks
        .iter()
        .filter(|b| b.copies == 1 && b.size >= 0.5 * height)
        .max_by(|a, b| a.size.total_cmp(&b.size))
        .map(|b| b.prototype);
    let kind = |b: &Block| {
        if Some(b.prototype) == trunk {
            2
        } else {
            u32::from(b.leaves == 0)
        }
    };
    let triangles = |b: &Block| b.levels.first().map_or(0, |l| l.triangles);
    blocks.sort_by(|a, b| {
        kind(a)
            .cmp(&kind(b))
            .then(triangles(b).cmp(&triangles(a)))
            .then(a.prototype.cmp(&b.prototype))
    });
    let mut seen = [0; 2];
    for b in blocks {
        b.name = match kind(b) {
            2 => rust_i18n::t!("Clade.Name.Trunk").to_string(),
            k => {
                seen[k as usize] += 1;
                let letter = letter(seen[k as usize] - 1);
                if k == 0 {
                    rust_i18n::t!("Clade.Name.LeafyBranch", letter = letter).to_string()
                } else {
                    rust_i18n::t!("Clade.Name.BareBranch", letter = letter).to_string()
                }
            }
        };
    }
}

/// The longer side of the pictures the comparison is drawn at. Each distance is compared at the size the plant has on
/// screen from there: a difference smaller than a pixel is none.
const MEASURED_PX: u32 = 760;

/// Measures [`Model::matches`] and the concerns that follow from them. Slow (seconds): in an editor task.
pub fn measure(model: &Model, doc: &Document) -> Model {
    measure_unless(model, doc, &|| false).unwrap_or_else(|| model.clone())
}

/// [`measure`], given up between two pictures once `cancelled` says so: `None` then.
pub fn measure_unless(
    model: &Model,
    doc: &Document,
    cancelled: &dyn Fn() -> bool,
) -> Option<Model> {
    let mut out = model.clone();
    let Some(drawn) = Drawn::of(doc) else {
        return Some(out);
    };
    let paint = drawn::materials(doc);
    if let Some(original) = original::load(doc) {
        let plain = original.materials(doc, &paint);
        let (view, w, h) = drawn.frame(0, MEASURED_PX);
        let from = |plant: &Plant, materials: &[&Material], side: u32| {
            raster::draw(
                plant,
                materials,
                &drawn.frame(side, MEASURED_PX).0,
                w,
                h,
                2,
                &Look::default(),
            )
        };
        let mut sides = Vec::with_capacity(SIDES as usize);
        for side in 0..SIDES {
            if cancelled() {
                return None;
            }
            sides.push(from(&original.plant, &plain, side));
        }
        let materials: Vec<&Material> = paint.iter().collect();
        for (at, d) in DISTANCES.into_iter().enumerate() {
            let plant = drawn.plant(d);
            let smaller = (view.scale * d / drawn::px_per_metre_at_one()) as u32;
            let mut sum = (0.0, 0.0);
            for (side, original) in (0..SIDES).zip(&sides) {
                if cancelled() {
                    return None;
                }
                let o = from(&plant, &materials, side)
                    .smaller(smaller)
                    .outline(&original.smaller(smaller));
                sum = (sum.0 + o.same, sum.1 + o.area);
            }
            out.matches[at] = Some(Match {
                outline: sum.0 / SIDES as f32,
                area: sum.1 / SIDES as f32,
            });
        }
    }
    // The area each block's simplest form covers, in pixels of the farthest distance.
    let materials: Vec<&Material> = paint.iter().collect();
    let far = drawn::px_per_metre_at_one() / DISTANCES[DISTANCES.len() - 1];
    if cancelled() {
        return None;
    }
    let covered: Vec<f32> = out
        .blocks
        .iter()
        .map(|b| {
            drawn
                .block(b.prototype, b.levels.len().saturating_sub(1) as u32)
                .and_then(|part| drawn::covered_area(&part, &materials))
                .map_or(0.0, |area| {
                    area * (drawn.placed_scale[b.prototype as usize] * far).powi(2)
                })
        })
        .collect();
    out.concerns = concerns(&out, doc, &covered);
    Some(out)
}

/// What is wrong, most serious first. `covered`: per block, the pixels one copy's simplest form covers at the farthest
/// distance (empty: not measured).
fn concerns(model: &Model, doc: &Document, covered: &[f32]) -> Vec<Concern> {
    let last = DISTANCES.len() - 1;
    let mut out: Vec<(f32, Concern)> = Vec::new();
    let mut add = |weight: f32, serious: bool, title: String, detail: String, show: Show| {
        out.push((
            weight,
            Concern {
                serious,
                title,
                detail,
                show,
            },
        ))
    };

    let Some(cooked) = &doc.cooked else {
        add(
            1.0,
            true,
            rust_i18n::t!("Clade.Build.Missing").to_string(),
            rust_i18n::t!("Clade.Concern.NotBuilt").to_string(),
            Show::Distance(0),
        );
        return out.into_iter().map(|(_, c)| c).collect();
    };
    let stale = cooked.freshness == Freshness::Stale
        || doc
            .composed
            .as_ref()
            .is_some_and(|c| c.freshness == Freshness::Stale);
    if stale {
        add(
            f32::MAX,
            true,
            rust_i18n::t!("Clade.Build.OutOfDate").to_string(),
            rust_i18n::t!("Clade.Concern.Changed").to_string(),
            Show::Distance(0),
        );
    }
    if let Some(original) = &model.original {
        let times = |d: usize| model.at[d].total() as f32 / original.triangles.max(1) as f32;
        let worst = (0..=last)
            .max_by(|&a, &b| times(a).total_cmp(&times(b)))
            .unwrap_or(0);
        if times(worst) > 1.05 {
            let far = times(last);
            let up_to = format!("{:.1}", times(worst));
            let at = format!("{:.0}", DISTANCES[last]);
            let detail = if far > 0.95 {
                rust_i18n::t!("Clade.Concern.HeavierNoLighter", times = up_to, at = at).to_string()
            } else {
                rust_i18n::t!(
                    "Clade.Concern.HeavierFar",
                    times = up_to,
                    far = format!("{far:.1}"),
                    at = at
                )
                .to_string()
            };
            add(
                times(worst),
                times(worst) >= 1.5 || far > 0.95,
                rust_i18n::t!("Clade.Concern.Heavier").to_string(),
                detail,
                Show::Distance(worst),
            );
        }
        if let Some((d, m)) = model
            .matches
            .iter()
            .enumerate()
            .filter_map(|(d, m)| Some((d, (*m)?)))
            .min_by(|a, b| a.1.outline.total_cmp(&b.1.outline))
            && m.outline < LOW_OUTLINE
        {
            add(
                1.0 - m.outline,
                m.outline < 0.65,
                rust_i18n::t!("Clade.Concern.Shape").to_string(),
                rust_i18n::t!(
                    "Clade.Concern.ShapeDetail",
                    share = format!("{:.0}", m.outline * 100.0),
                    at = format!("{:.0}", DISTANCES[d])
                )
                .to_string(),
                Show::Distance(d),
            );
        }
        if let Some((d, m)) = model
            .matches
            .iter()
            .enumerate()
            .filter_map(|(d, m)| Some((d, (*m)?)))
            .max_by(|a, b| (a.1.area - 1.0).abs().total_cmp(&(b.1.area - 1.0).abs()))
            && (m.area - 1.0).abs() > 0.1
        {
            let share = format!("{:.0}", (m.area - 1.0).abs() * 100.0);
            let at = format!("{:.0}", DISTANCES[d]);
            let (title, detail) = if m.area > 1.0 {
                (
                    rust_i18n::t!("Clade.Concern.Fuller").to_string(),
                    rust_i18n::t!("Clade.Concern.MoreArea", share = share, at = at).to_string(),
                )
            } else {
                (
                    rust_i18n::t!("Clade.Concern.Thinner").to_string(),
                    rust_i18n::t!("Clade.Concern.LessArea", share = share, at = at).to_string(),
                )
            };
            add(
                (m.area - 1.0).abs(),
                (m.area - 1.0).abs() > 0.25,
                title,
                detail,
                Show::Distance(d),
            );
        }
    }
    if let Some(composed) = &doc.composed
        && composed.plant.proxy.is_none()
    {
        add(
            0.5,
            false,
            rust_i18n::t!("Clade.Concern.NoFar").to_string(),
            rust_i18n::t!("Clade.Concern.NoFarDetail").to_string(),
            Show::Distance(last),
        );
    }
    let far = model.at[last].total().max(1) as f32;
    for (b, (block, &pixels)) in model.blocks.iter().zip(covered).enumerate() {
        let Some(simplest) = block.levels.last() else {
            continue;
        };
        // More than two triangles for each pixel a copy covers from the farthest distance (nothing they draw can be
        // seen), in a block that is much of what the plant draws there.
        let share = model.at[last].triangles[b] as f32 / far;
        if simplest.triangles as f32 > 2.0 * pixels.max(1.0) && share >= HEAVY_SHARE {
            let detail = rust_i18n::t!(
                "Clade.Concern.SimplestDetail",
                triangles = group(simplest.triangles),
                share = format!("{:.0}", share * 100.0),
                at = format!("{:.0}", DISTANCES[last])
            )
            .to_string();
            add(
                0.4 * share,
                false,
                rust_i18n::t!("Clade.Concern.StopsEarly", name = block.name).to_string(),
                detail,
                Show::Block(b),
            );
        }
    }
    for problem in &doc.problems {
        // "file: reason". Whatever is built from the source is written again by a rebuild, which "Out of date" asks for.
        let file = problem
            .split_once(": ")
            .map_or(problem.as_str(), |(file, _)| file);
        if file.ends_with(helio_clade_format::source::EXTENSION) {
            add(
                3.0,
                true,
                rust_i18n::t!("Clade.Concern.SourceUnread").to_string(),
                problem.clone(),
                Show::Distance(0),
            );
        } else if !stale {
            add(
                1.9,
                true,
                rust_i18n::t!("Clade.Concern.BuiltUnread").to_string(),
                rust_i18n::t!("Clade.Concern.BuiltUnreadDetail", file = file).to_string(),
                Show::Distance(0),
            );
        }
    }
    out.sort_by(|a, b| b.1.serious.cmp(&a.1.serious).then(b.0.total_cmp(&a.0)));
    out.into_iter().map(|(_, c)| c).collect()
}

/// A block's part of the plant's triangles at the farthest distance from which its weight matters.
const HEAVY_SHARE: f32 = 0.25;
/// An outline match under this is seen at a glance.
const LOW_OUTLINE: f32 = 0.8;

/// A picture of a part of the plant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Picture {
    /// A piece (its mesh index) at a level.
    Piece { mesh: u32, level: u32 },
    /// A block (its prototype) at a level.
    Block { prototype: u32, level: u32 },
    /// The whole plant as drawn at `DISTANCES[distance]`.
    Plant { distance: u32 },
    /// The original mesh.
    Original,
    /// The plant at `DISTANCES[distance]` over the original, both seen from side `side` (0 to 7, 45 degrees
    /// apart; see [`SIDES`]): grey where both cover, red where the plant misses the original, blue where it
    /// adds. Transparent elsewhere. Never arrives without an original.
    Difference { distance: u32, side: u32 },
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
