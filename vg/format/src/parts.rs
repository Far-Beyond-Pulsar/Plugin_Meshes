//! Smart parts: the optional blob beside a `.vgeo` that holds a foliage mesh's instanced
//! prototypes (leaf-like pieces grouped by shape), one similarity transform per instance, and the
//! `.vgeo` of the remainder (trunk, branches, unmatched pieces). The builder writes it
//! (`helio-vg-build::parts`); this module reads it and holds the rule that decides what to draw.
//! See `.agents/VG_SHAPE_FIDELITY.md`.
//!
//! The rule ([`PartsAsset::plan`]): while a leaf is larger than `parts_leaf_px` the original
//! `.vgeo` is drawn (the plan says `use_parts == false`). Below that the remainder's cut is drawn
//! plus the planned instances: each surviving instance (stable `rank` against the density) with
//! the coarsest prototype level within `lod_tau_px`, enlarged so the covered area is kept.

pub const PARTS_MAGIC: [u8; 4] = *b"VGPT";
pub const PARTS_VERSION: u32 = 2;

type V3 = [f32; 3];

/// One placed prototype: `world = quat * (scale * p) + translation` (here `scale * quat * p`).
#[derive(Clone, Copy, Debug)]
pub struct Instance {
    pub proto: u32,
    /// Rotation quaternion (x, y, z, w).
    pub quat: [f32; 4],
    pub scale: f32,
    pub translation: V3,
    /// Stable thinning key.
    pub rank: u32,
    pub source_tris: u32,
}

/// One level of detail of a prototype: fewer triangles over the same vertices.
pub struct ProtoLod {
    /// Largest deviation from level 0 in the prototype's own units (an instance multiplies it by its scale).
    pub error: f32,
    /// Enlargement about the instance centre that restores level 0's area (coverage).
    pub grow: f32,
    pub indices: Vec<u32>,
    pub tri_material: Vec<u32>,
}

pub struct Prototype {
    pub positions: Vec<V3>,
    pub attributes: Vec<u8>,
    /// Level 0 first (the original triangles), then coarser levels.
    pub lods: Vec<ProtoLod>,
    /// Mean of the vertices (the point an instance is enlarged about).
    pub centroid: V3,
}

impl Prototype {
    /// Index of the coarsest level whose error, scaled by `scale` (an instance's), projects to at
    /// most `tau_px` pixels at `px_per_unit` (pixels per world unit at the instance's distance).
    pub fn lod_for(&self, scale: f32, px_per_unit: f32, tau_px: f32) -> usize {
        self.lods.iter().rposition(|l| l.error * scale * px_per_unit <= tau_px).unwrap_or(0)
    }
}

/// A parsed parts blob.
pub struct PartsAsset<'a> {
    pub attribute_stride: usize,
    pub tolerance: f32,
    pub median_leaf_size: f32,
    pub min_leaf_px: f32,
    pub parts_leaf_px: f32,
    pub max_boost: f32,
    pub lod_tau_px: f32,
    pub prototypes: Vec<Prototype>,
    pub instances: Vec<Instance>,
    /// The remainder's `.vgeo` (empty when every triangle was instanced).
    pub remainder: &'a [u8],
}

pub fn quat_rotate(q: [f32; 4], v: V3) -> V3 {
    let u = [q[0], q[1], q[2]];
    let w = q[3];
    let c = |a: V3, b: V3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let t = c(u, v).map(|x| x * 2.0);
    let ut = c(u, t);
    [v[0] + t[0] * w + ut[0], v[1] + t[1] * w + ut[1], v[2] + t[2] * w + ut[2]]
}

// The thinning rules' owner is Clade (`.agents/CLADE_PLAN.md`, section 7): smart parts
// reads them from there until it is deleted.
pub use helio_clade_format::thinning::{density_for, rank_of, survives, survivor_scale};

/// Per-volume runtime overrides of the thresholds the cook stored in the blob (`None` keeps the
/// cook's value). These are the settings a foliage volume exposes next to `smart_parts`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartsTuning {
    /// Parts replace the original `.vgeo` once a leaf is at most this many pixels.
    pub parts_leaf_px: Option<f32>,
    /// Thinning keeps surviving leaves at about this many pixels.
    pub min_leaf_px: Option<f32>,
    /// Survivors are enlarged by at most this factor.
    pub max_boost: Option<f32>,
    /// A prototype level is used while its error projects to at most this many pixels.
    pub lod_tau_px: Option<f32>,
}

/// What a frame needs to know about the view of one placed asset (everything in the asset's own
/// space; a placed asset divides by its own scale).
#[derive(Clone, Copy, Debug)]
pub struct PartsView {
    pub eye: V3,
    /// Pixels per unit at distance 1 (`height / (2 tan(fov/2))`).
    pub px_per_unit_at_1: f32,
    /// The asset's bounding centre (the distance the leaf size is judged at).
    pub centre: V3,
    pub tuning: PartsTuning,
}

/// One instance to draw: the final similarity transform (`scale * quat * p + translation`) with the
/// density enlargement and the level's area compensation already applied, and the prototype level.
#[derive(Clone, Copy, Debug)]
pub struct InstanceDraw {
    pub instance: u32,
    pub proto: u32,
    pub lod: u32,
    pub scale: f32,
    pub quat: [f32; 4],
    pub translation: V3,
}

#[derive(Clone, Debug, Default)]
pub struct PartsPlan {
    /// False: draw the original `.vgeo` (a leaf is still large). True: draw the remainder's cut
    /// plus `instances`.
    pub use_parts: bool,
    pub leaf_px: f32,
    pub density: f32,
    pub instances: Vec<InstanceDraw>,
}

fn dist(a: V3, b: V3) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl PartsAsset<'_> {
    /// World position of prototype vertex `p` placed by `inst`.
    pub fn place(&self, inst: &Instance, p: V3) -> V3 {
        let r = quat_rotate(inst.quat, p);
        [r[0] * inst.scale + inst.translation[0], r[1] * inst.scale + inst.translation[1], r[2] * inst.scale + inst.translation[2]]
    }

    /// Plans one frame. The instance list is empty when `use_parts` is false.
    pub fn plan(&self, view: &PartsView) -> PartsPlan {
        let p = self.plan_always(view);
        if p.use_parts {
            p
        } else {
            PartsPlan { instances: Vec::new(), ..p }
        }
    }

    /// The plan as if the switch had chosen parts (measurement: what parts would draw here).
    pub fn plan_always(&self, view: &PartsView) -> PartsPlan {
        let leaf_px = self.median_leaf_size * view.px_per_unit_at_1 / dist(view.eye, view.centre).max(1e-6);
        let t = view.tuning;
        let (min_leaf_px, max_boost) = (t.min_leaf_px.unwrap_or(self.min_leaf_px), t.max_boost.unwrap_or(self.max_boost));
        let (parts_leaf_px, lod_tau_px) = (t.parts_leaf_px.unwrap_or(self.parts_leaf_px), t.lod_tau_px.unwrap_or(self.lod_tau_px));
        let density = density_for(leaf_px, min_leaf_px, max_boost);
        let mut plan = PartsPlan { use_parts: leaf_px <= parts_leaf_px, leaf_px, density, instances: Vec::new() };
        let boost = survivor_scale(density);
        for (i, inst) in self.instances.iter().enumerate() {
            if !survives(inst.rank, density) {
                continue;
            }
            let proto = &self.prototypes[inst.proto as usize];
            let c = self.place(inst, proto.centroid);
            let px_per_unit = view.px_per_unit_at_1 / dist(c, view.eye).max(1e-6);
            let lod = proto.lod_for(inst.scale * boost, px_per_unit, lod_tau_px);
            // Enlarge about the instance's own centre: p' = g * place(p) + (1 - g) * c.
            let g = boost * proto.lods[lod].grow;
            plan.instances.push(InstanceDraw {
                instance: i as u32,
                proto: inst.proto,
                lod: lod as u32,
                scale: inst.scale * g,
                quat: inst.quat,
                translation: [
                    g * inst.translation[0] + (1.0 - g) * c[0],
                    g * inst.translation[1] + (1.0 - g) * c[1],
                    g * inst.translation[2] + (1.0 - g) * c[2],
                ],
            });
        }
        plan
    }

    pub fn parse(b: &[u8]) -> Option<PartsAsset<'_>> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(at..at + n)?;
            at += n;
            Some(s)
        };
        if take(4)? != PARTS_MAGIC {
            return None;
        }
        let u = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let f = |s: &[u8]| f32::from_le_bytes(s.try_into().unwrap());
        if u(take(4)?) != PARTS_VERSION {
            return None;
        }
        let stride = u(take(4)?) as usize;
        let tolerance = f(take(4)?);
        let median_leaf_size = f(take(4)?);
        let min_leaf_px = f(take(4)?);
        let parts_leaf_px = f(take(4)?);
        let max_boost = f(take(4)?);
        let lod_tau_px = f(take(4)?);
        let (np, ni, rl) = (u(take(4)?) as usize, u(take(4)?) as usize, u(take(4)?) as usize);
        let mut prototypes = Vec::with_capacity(np);
        for _ in 0..np {
            let (nv, nl) = (u(take(4)?) as usize, u(take(4)?) as usize);
            let positions = (0..nv).map(|_| Some([f(take(4)?), f(take(4)?), f(take(4)?)])).collect::<Option<Vec<_>>>()?;
            let attributes = take(nv * stride)?.to_vec();
            let mut lods = Vec::with_capacity(nl);
            for _ in 0..nl {
                let nt = u(take(4)?) as usize;
                let error = f(take(4)?);
                let grow = f(take(4)?);
                let indices = (0..nt * 3).map(|_| Some(u(take(4)?))).collect::<Option<Vec<_>>>()?;
                let tri_material = (0..nt).map(|_| Some(u(take(4)?))).collect::<Option<Vec<_>>>()?;
                lods.push(ProtoLod { error, grow, indices, tri_material });
            }
            let n = positions.len().max(1) as f32;
            let sum = positions.iter().fold([0.0f32; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
            prototypes.push(Prototype { positions, attributes, lods, centroid: [sum[0] / n, sum[1] / n, sum[2] / n] });
        }
        let mut instances = Vec::with_capacity(ni);
        for _ in 0..ni {
            let proto = u(take(4)?);
            let quat = [f(take(4)?), f(take(4)?), f(take(4)?), f(take(4)?)];
            let scale = f(take(4)?);
            let translation = [f(take(4)?), f(take(4)?), f(take(4)?)];
            let rank = u(take(4)?);
            let source_tris = u(take(4)?);
            if proto as usize >= np {
                return None;
            }
            instances.push(Instance { proto, quat, scale, translation, rank, source_tris });
        }
        let remainder = take(rl)?;
        Some(PartsAsset { attribute_stride: stride, tolerance, median_leaf_size, min_leaf_px, parts_leaf_px, max_boost, lod_tau_px, prototypes, instances, remainder })
    }
}
