//! CPU reference of the cull's selection rules (`shaders/vg_cull.wgsl`).
//!
//! Same formulas in `f32`, used by the hole/overlap simulation and as the
//! oracle of the GPU test. Covers the cut rule, the hierarchy entry test,
//! the residency fallback, tier binning and the instance stage's bound and size
//! test ([`instance_bound`], [`instance_too_small`], [`select_visible_clusters`]);
//! frustum/occlusion are exercised on the GPU only (the simulation uses an
//! "everything visible" view).

use std::collections::BTreeSet;

use helio_vg_format::{
    GpuCluster, GpuClusterBounds, GpuGroupRef, GpuHierarchyNode, GpuVgInstance, TierLock, VgMode,
    INST_CONE_CULL, INST_FORCE_ROOT_ONLY, NODE_INVALID, NODE_LEAF_BIT,
};

use crate::{
    hw_class, BIN_SW, INF_ERROR, MIN_LOD_ERROR_SCALE, ROOT_ONLY_TAU, SPHERE_UNION_CENTRE_SLACK,
    SPHERE_UNION_SLACK, SW_MAX_EDGE_PX,
};

/// What the error projection needs from the camera.
#[derive(Clone, Copy, Debug)]
pub struct RefView {
    /// World-to-view matrix, column-major (`GpuCameraUniforms::view`).
    pub view: [f32; 16],
    /// `proj[1][1]` = cot(fov_y / 2).
    pub proj_y: f32,
    pub near: f32,
    pub screen_height: f32,
}

impl RefView {
    /// Camera at `eye` looking down `-Z` (identity rotation).
    pub fn looking_down_neg_z(eye: [f32; 3], fov_y: f32, near: f32, screen_height: f32) -> Self {
        let mut view = [0.0; 16];
        view[0] = 1.0;
        view[5] = 1.0;
        view[10] = 1.0;
        view[15] = 1.0;
        view[12] = -eye[0];
        view[13] = -eye[1];
        view[14] = -eye[2];
        Self {
            view,
            proj_y: 1.0 / (fov_y * 0.5).tan(),
            near,
            screen_height,
        }
    }

    /// Camera position in world space (`-R^T t` of the view matrix).
    pub fn eye(&self) -> [f32; 3] {
        let v = &self.view;
        let t = [v[12], v[13], v[14]];
        let e = |i: usize| -(v[i * 4] * t[0] + v[i * 4 + 1] * t[1] + v[i * 4 + 2] * t[2]);
        [e(0), e(1), e(2)]
    }

    /// World-space unit vector the camera looks along.
    pub fn forward(&self) -> [f32; 3] {
        let v = &self.view;
        [-v[2], -v[6], -v[10]]
    }

    /// Positive distance along the view axis.
    pub fn view_depth(&self, c: [f32; 3]) -> f32 {
        let v = &self.view;
        -(v[2] * c[0] + v[6] * c[1] + v[10] * c[2] + v[14])
    }
}

/// Projected size in pixels of the object-space error `err` at a bounding
/// sphere. Mirror of `proj_err` in the shader: nearest view depth of the
/// sphere clamped to the near plane, so a sphere that contains another never
/// projects smaller.
pub fn project_error(v: &RefView, err: f32, center: [f32; 3], radius: f32) -> f32 {
    if err >= INF_ERROR {
        return 3.0e38;
    }
    let d = (v.view_depth(center) - radius).max(v.near);
    err * v.proj_y * 0.5 * v.screen_height / d
}

/// An instance as the cull sees it.
#[derive(Clone, Copy, Debug)]
pub struct RefInstance {
    /// Object-to-world, column-major.
    pub matrix: [f32; 16],
    pub inst: GpuVgInstance,
}

impl RefInstance {
    pub fn translated_scaled(t: [f32; 3], s: f32, inst: GpuVgInstance) -> Self {
        let mut m = [0.0; 16];
        m[0] = s;
        m[5] = s;
        m[10] = s;
        m[15] = 1.0;
        m[12] = t[0];
        m[13] = t[1];
        m[14] = t[2];
        Self { matrix: m, inst }
    }
    pub fn scale(&self) -> f32 {
        let col = |i: usize| {
            let m = &self.matrix;
            (m[i * 4].powi(2) + m[i * 4 + 1].powi(2) + m[i * 4 + 2].powi(2)).sqrt()
        };
        col(0).max(col(1)).max(col(2))
    }
    pub fn to_world(&self, p: [f32; 3]) -> [f32; 3] {
        let m = &self.matrix;
        [
            m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        ]
    }
    /// The error threshold this instance uses.
    pub fn tau(&self, global_tau: f32) -> f32 {
        if self.inst.flags & INST_FORCE_ROOT_ONLY != 0 {
            ROOT_ONLY_TAU
        } else {
            global_tau
        }
    }
    fn error_scale(&self) -> f32 {
        self.inst.lod_error_scale.max(MIN_LOD_ERROR_SCALE) * self.scale()
    }
}

/// Projected error of `err` at an asset-space sphere of this instance.
pub fn instance_project(v: &RefView, inst: &RefInstance, err: f32, sphere: [f32; 4]) -> f32 {
    let c = inst.to_world([sphere[0], sphere[1], sphere[2]]);
    project_error(v, err * inst.error_scale(), c, sphere[3] * inst.scale())
}

/// The per-cluster decision, identical for every cluster and independent of
/// its neighbours:
/// `project(parent) > tau && (project(self) <= tau || !children_resident)`.
/// With everything resident this is `render iff self <= tau && parent > tau`.
///
/// This is the stateless cut (no hysteresis, no overdraw valve): what the GPU
/// selects on the first frame of a view and whenever no group is held. With the
/// hysteresis memory the GPU keeps a group refined that this refines, down to
/// `tau / (1 + TAU_HYST)`; use [`cut_draws_held`] for that.
pub fn cut_draws(
    v: &RefView,
    tau: f32,
    inst: &RefInstance,
    c: &GpuCluster,
    children_resident: bool,
) -> bool {
    cut_draws_held(v, tau, inst, c, children_resident, &|_, _| false)
}

/// [`cut_draws`] with the hysteresis memory: `held(sphere, error)` says whether
/// that group was refined last frame, and a held group stays refined until its
/// projected error is at most `tau / (1 + TAU_HYST)`.
pub fn cut_draws_held(
    v: &RefView,
    tau: f32,
    inst: &RefInstance,
    c: &GpuCluster,
    children_resident: bool,
    held: &dyn Fn([f32; 4], f32) -> bool,
) -> bool {
    cut_draws_held_by(v, tau, crate::TAU_HYST, inst, c, children_resident, held)
}

/// [`cut_draws_held`] with a hysteresis other than the default
/// ([`crate::VgCullConfig::level_hysteresis`]).
pub fn cut_draws_held_by(
    v: &RefView,
    tau: f32,
    hysteresis: f32,
    inst: &RefInstance,
    c: &GpuCluster,
    children_resident: bool,
    held: &dyn Fn([f32; 4], f32) -> bool,
) -> bool {
    let tau = inst.tau(tau);
    let hold = 1.0 / (1.0 + hysteresis.max(0.0));
    cut_rule(c, children_resident, &|sphere, err| {
        let px = instance_project(v, inst, err, sphere);
        px > if held(sphere, err) { tau * hold } else { tau }
    })
}

/// The share of a level fade a projected error `px` against `tau` has turned a group refined
/// (`level_share` of the shader), in [`crate::FADE_ONE`]ths.
pub fn level_share(px: f32, tau: f32, band: f32) -> u32 {
    (((px / tau - 1.0) / band).clamp(0.0, 1.0) * crate::FADE_ONE as f32) as u32
}

/// The pixels of the fade a cluster keeps under a level cross-fade of `band`
/// ([`crate::VgCullConfig::level_fade_band`]): dither values in `[lo, hi)`, empty when it is not
/// drawn. Along a leaf-to-root path these intervals partition `[0, FADE_ONE)`.
pub fn cut_fade(
    v: &RefView,
    tau: f32,
    band: f32,
    inst: &RefInstance,
    c: &GpuCluster,
    children_resident: bool,
) -> (u32, u32) {
    let tau = inst.tau(tau);
    let share = |sphere: [f32; 4], err: f32| {
        if err >= INF_ERROR {
            crate::FADE_ONE
        } else if err > 0.0 {
            level_share(instance_project(v, inst, err, sphere), tau, band)
        } else {
            0
        }
    };
    let lo = if children_resident {
        share(c.sphere, c.self_error)
    } else {
        0
    };
    (lo, share(c.parent_sphere, c.parent_error))
}

/// The parent/child rule every cut shares, whatever projects the error: `exceeds(sphere, error)`
/// says whether that finite, positive error is over the threshold.
fn cut_rule(
    c: &GpuCluster,
    children_resident: bool,
    exceeds: &dyn Fn([f32; 4], f32) -> bool,
) -> bool {
    let refined = |sphere: [f32; 4], err: f32| -> bool {
        err >= INF_ERROR || (err > 0.0 && exceeds(sphere, err))
    };
    let self_refined = refined(c.sphere, c.self_error);
    let parent_refined = refined(c.parent_sphere, c.parent_error);
    parent_refined && (!self_refined || !children_resident)
}

/// The overdraw valve's step (`cs_tiles`): a tile's valve state this frame
/// (`scale`, `park`, `step` of the result) from last frame's state and the density
/// of last frame's estimate ([`crate::TileValve::density`]).
pub fn tile_valve_step(prev: &crate::TileValve, density: f32, limit: f32) -> crate::TileValve {
    use crate::{
        TileValve, TILE_BAND, TILE_SCALE_MAX, TILE_STEP_COARSEN, TILE_STEP_DOWN, TILE_STEP_HOLD,
        TILE_STEP_RELAX, TILE_STEP_UP,
    };
    let mut next = TileValve {
        scale: prev.scale.max(1.0),
        park: prev.park,
        step: TILE_STEP_HOLD,
        ..TileValve::default()
    };
    if limit <= 0.0 {
        next.scale = 1.0;
        next.park = 0.0;
        return next;
    }
    let (hi, lo) = (limit * (1.0 + TILE_BAND), limit / (1.0 + TILE_BAND));
    if next.park > 0.0
        && (density > hi
            || density > next.park * (1.0 + TILE_BAND)
            || density < next.park / (1.0 + TILE_BAND))
    {
        next.park = 0.0;
    }
    if next.park > 0.0 {
        // Parked: hold.
    } else if density > hi {
        next.scale = (next.scale * TILE_STEP_UP).min(TILE_SCALE_MAX);
        next.step = TILE_STEP_COARSEN;
    } else if density < lo && prev.step == TILE_STEP_COARSEN {
        next.park = density.max(1.0e-6);
    } else if density < lo {
        next.scale = (next.scale * TILE_STEP_DOWN).max(1.0);
        next.step = TILE_STEP_RELAX;
    }
    next
}

/// Raster bin of a drawn cluster that occupies `bounds`, without hysteresis.
pub fn choose_bin(
    v: &RefView,
    inst: &RefInstance,
    c: &GpuCluster,
    bounds: &GpuClusterBounds,
    mode: VgMode,
    sw_edge_px: f32,
) -> u32 {
    let hw = hw_class(c.tri_count());
    if mode == VgMode::ForceHwRaster {
        return hw;
    }
    let edge_px = bounds.max_edge * inst.scale() * RefBox::new(inst, bounds).px_per_unit(v);
    let limit = match inst.inst.tier_lock() {
        TierLock::HwRaster => return hw,
        TierLock::SwRaster => SW_MAX_EDGE_PX,
        TierLock::Auto => sw_edge_px.min(SW_MAX_EDGE_PX),
    };
    if edge_px <= limit {
        BIN_SW
    } else {
        hw
    }
}

/// A cluster's box placed in the world: its centre and three half axes. Mirror of
/// `bound_cluster` in `vg_cull_bounds.wgsl` for a cluster that nothing grows.
#[derive(Clone, Copy, Debug)]
pub struct RefBox {
    pub center: [f32; 3],
    pub axes: [[f32; 3]; 3],
}

impl RefBox {
    pub fn new(inst: &RefInstance, b: &GpuClusterBounds) -> Self {
        let m = &inst.matrix;
        Self {
            center: inst.to_world(b.center),
            axes: std::array::from_fn(|i| std::array::from_fn(|k| m[i * 4 + k] * b.half[i])),
        }
    }

    /// `bound_reach`: how far it reaches from its centre along `n`.
    pub fn reach(&self, n: [f32; 3]) -> f32 {
        self.axes
            .iter()
            .map(|a| (a[0] * n[0] + a[1] * n[1] + a[2] * n[2]).abs())
            .sum()
    }

    /// `bound_radius`: its farthest corner's distance from its centre.
    pub fn radius(&self) -> f32 {
        let [x, y, z] = self.axes;
        [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
            .map(|(b, c): (f32, f32)| {
                (0..3)
                    .map(|k| (x[k] + b * y[k] + c * z[k]).powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .into_iter()
            .fold(0.0, f32::max)
    }

    /// `bound_px_per_unit`: the most pixels a world unit inside it covers on screen.
    pub fn px_per_unit(&self, v: &RefView) -> f32 {
        let w = v.view_depth(self.center) - self.reach(v.forward());
        if w <= v.near {
            return 3.0e38;
        }
        let eye = v.eye();
        let d = (0..3)
            .map(|k| (self.center[k] - eye[k]).powi(2))
            .sum::<f32>()
            .sqrt();
        v.proj_y * 0.5 * v.screen_height / w * ((d + self.radius()) / w)
    }
}

/// Cone test (`cutoff = cos(half-angle)`, see the crate docs). `axis` is the
/// world space unit axis.
pub fn cone_culled(
    cam: [f32; 3],
    center: [f32; 3],
    radius: f32,
    axis: [f32; 3],
    cutoff: f32,
) -> bool {
    helio_vg_format::cone_culled(cam, center, radius, axis, cutoff)
}

/// Whether `INST_CONE_CULL` is set.
pub fn cone_enabled(inst: &GpuVgInstance) -> bool {
    inst.flags & INST_CONE_CULL != 0
}

/// The cull's cone test for one cluster of one instance, exactly as the
/// shader does it (world axis = `normalize(M * axis)`).
pub fn cluster_cone_culled(
    v: &RefView,
    inst: &RefInstance,
    c: &GpuCluster,
    bounds: &GpuClusterBounds,
) -> bool {
    if !cone_enabled(&inst.inst) {
        return false;
    }
    let (axis, cutoff) = helio_vg_format::unpack_cone(c.cone);
    let m = &inst.matrix;
    let a = [
        m[0] * axis[0] + m[4] * axis[1] + m[8] * axis[2],
        m[1] * axis[0] + m[5] * axis[1] + m[9] * axis[2],
        m[2] * axis[0] + m[6] * axis[1] + m[10] * axis[2],
    ];
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let a = [a[0] / l, a[1] / l, a[2] / l];
    let b = RefBox::new(inst, bounds);
    cone_culled(v.eye(), b.center, b.radius(), a, cutoff)
}

/// One asset's hierarchy + cluster pool as the cull reads it.
pub struct RefAsset<'a> {
    pub root_node: u32,
    pub nodes: &'a [GpuHierarchyNode],
    pub group_refs: &'a [GpuGroupRef],
    /// Pool slot of each asset-local page, `None` = not resident.
    pub page_slot: &'a [Option<u32>],
    /// The cluster record at `(pool_slot, local_index)`.
    pub cluster: &'a dyn Fn(u32, u32) -> GpuCluster,
    /// What that cluster occupies.
    pub bounds: &'a dyn Fn(u32, u32) -> GpuClusterBounds,
}

impl RefAsset<'_> {
    fn slot_of(&self, page: u32) -> Option<u32> {
        self.page_slot.get(page as usize).copied().flatten()
    }

    pub fn page_resident(&self, page: u32) -> bool {
        self.slot_of(page).is_some()
    }

    /// Whether the clusters `c` was simplified from are resident (leaf
    /// clusters have none, which counts as resident).
    pub fn children_resident(&self, c: &GpuCluster) -> bool {
        if c.flags & GpuCluster::FLAG_LEAF != 0 || c.group_id == NODE_INVALID {
            return true;
        }
        self.page_resident(self.group_refs[c.group_id as usize].page_id)
    }
}

/// The smallest sphere holding `a` and `b`; an `a` of negative radius is no sphere yet. Mirror of
/// `sphere_union` in the shader, slack included.
pub fn sphere_union(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    if a[3] < 0.0 {
        return b;
    }
    let delta = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    if d + b[3] <= a[3] {
        return a;
    }
    if d + a[3] <= b[3] {
        return b;
    }
    let r = (d + a[3] + b[3]) * 0.5;
    let t = (r - a[3]) / d;
    let length = |s: [f32; 4]| (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    let centre_slack = length(a).max(length(b)) * SPHERE_UNION_CENTRE_SLACK;
    [
        a[0] + delta[0] * t,
        a[1] + delta[1] * t,
        a[2] + delta[2] * t,
        r * SPHERE_UNION_SLACK + centre_slack,
    ]
}

/// The sphere of a whole instance of `asset`, in the asset's space: it holds the spheres of its
/// root node's children (`instance_bound` in the shader), and is what the size test measures.
/// `None`: the root has no child.
pub fn instance_bound(asset: &RefAsset<'_>) -> Option<[f32; 4]> {
    let node = asset.nodes.get(asset.root_node as usize)?;
    let mut bound = [0.0, 0.0, 0.0, -1.0];
    for slot in 0..4 {
        if node.children[slot] != NODE_INVALID {
            bound = sphere_union(bound, node.spheres[slot]);
        }
    }
    (bound[3] >= 0.0).then_some(bound)
}

/// The width on screen, in pixels, of an instance whose bound (asset space) is `bound`, at the
/// bound's nearest point to the eye: what the instance job compares with
/// [`crate::VgCullConfig::min_instance_px`].
pub fn instance_width_px(v: &RefView, inst: &RefInstance, bound: [f32; 4]) -> f32 {
    let c = inst.to_world([bound[0], bound[1], bound[2]]);
    let r = bound[3] * inst.scale();
    2.0 * r * project_error(v, 1.0, c, r)
}

/// Whether the instance job drops the instance for its size: it is not composed and narrower
/// than `min_instance_px` on screen. A composed instance is a piece of a plant whose parts are
/// thinned and enlarged to keep the plant's coverage, so it is never dropped for its own size.
pub fn instance_too_small(
    v: &RefView,
    inst: &RefInstance,
    bound: [f32; 4],
    min_instance_px: f32,
) -> bool {
    inst.inst.flags & helio_vg_format::INST_COMPOSED == 0
        && instance_width_px(v, inst, bound) < min_instance_px
}

/// [`select_clusters`] behind the instance stage's size test: nothing for an instance the
/// instance job drops as narrower than `min_instance_px`, the same cut for any other. (The
/// frustum test of the instance's box leaves out only what no view shows: the box holds everything
/// the instance draws.)
pub fn select_visible_clusters(
    asset: &RefAsset<'_>,
    v: &RefView,
    tau: f32,
    inst: &RefInstance,
    min_instance_px: f32,
) -> RefSelection {
    match instance_bound(asset) {
        Some(bound) if instance_too_small(v, inst, bound, min_instance_px) => {
            RefSelection::default()
        }
        _ => select_clusters(asset, v, tau, inst),
    }
}

/// Result of a reference traversal.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct RefSelection {
    /// Drawn `cluster_slot`s, ascending.
    pub drawn: Vec<u32>,
    /// Asset-local page ids requested (urgent and prefetch).
    pub requested_pages: BTreeSet<u32>,
    /// The requested pages the cut needs now; the rest are prefetches.
    pub urgent_pages: BTreeSet<u32>,
}

/// Traversal by the same rules as the GPU (entry test, residency, cut), for
/// one instance with no frustum/occlusion/cone culling. Pages are requested
/// only when the cut needs them (`prefetch_k = 1`).
pub fn select_clusters(
    asset: &RefAsset<'_>,
    v: &RefView,
    tau: f32,
    inst: &RefInstance,
) -> RefSelection {
    select_clusters_ex(asset, v, tau, inst, false)
}

/// As [`select_clusters`], optionally applying the cone cull of
/// `INST_CONE_CULL` instances.
pub fn select_clusters_ex(
    asset: &RefAsset<'_>,
    v: &RefView,
    tau: f32,
    inst: &RefInstance,
    apply_cone: bool,
) -> RefSelection {
    select_clusters_prefetch(asset, v, tau, inst, apply_cone, 1.0)
}

/// As [`select_clusters_ex`] with the prefetch band: the pages of the clusters a
/// drawn cluster was simplified from are requested while its projected error
/// times `prefetch_k` exceeds tau (and they are not resident);
/// `RefSelection::urgent_pages` are those the cut needs now (error above tau).
pub fn select_clusters_prefetch(
    asset: &RefAsset<'_>,
    v: &RefView,
    tau: f32,
    inst: &RefInstance,
    apply_cone: bool,
    prefetch_k: f32,
) -> RefSelection {
    let mut out = RefSelection::default();
    let tau_i = inst.tau(tau);
    let entered = |err: f32, sphere: [f32; 4]| instance_project(v, inst, err, sphere) > tau_i;
    walk_hierarchy(asset, &entered, &mut |visit| {
        let (pool, local) = match visit {
            Visit::Missing { page } => {
                // The entry test passed: the cut has to go through this group.
                out.requested_pages.insert(page);
                out.urgent_pages.insert(page);
                return;
            }
            Visit::Cluster { pool, local } => (pool, local),
        };
        let c = (asset.cluster)(pool, local);
        let kids = asset.children_resident(&c);
        if !kids {
            let s = instance_project(v, inst, c.self_error, c.sphere);
            if s * prefetch_k > tau_i {
                let page = asset.group_refs[c.group_id as usize].page_id;
                out.requested_pages.insert(page);
                if s > tau_i {
                    out.urgent_pages.insert(page);
                }
            }
        }
        if cut_draws(v, tau, inst, &c, kids)
            && !(apply_cone && cluster_cone_culled(v, inst, &c, &(asset.bounds)(pool, local)))
        {
            out.drawn.push(helio_vg_format::cluster_slot(pool, local));
        }
    });
    out.drawn.sort_unstable();
    out
}

/// What [`walk_hierarchy`] reaches.
enum Visit {
    /// A group the cut goes through whose page is not resident.
    Missing { page: u32 },
    /// A cluster of a resident group.
    Cluster { pool: u32, local: u32 },
}

/// The hierarchy traversal: every group whose parent error passes `entered(error, sphere)`.
fn walk_hierarchy(
    asset: &RefAsset<'_>,
    entered: &dyn Fn(f32, [f32; 4]) -> bool,
    visit: &mut dyn FnMut(Visit),
) {
    let mut stack: Vec<(u32, usize)> = Vec::new();
    for s in 0..4 {
        stack.push((asset.root_node, s));
    }
    while let Some((parent, slot)) = stack.pop() {
        let node = &asset.nodes[parent as usize];
        let child = node.children[slot];
        if child == NODE_INVALID || !entered(node.max_parent_error[slot], node.spheres[slot]) {
            continue;
        }
        if child & NODE_LEAF_BIT != 0 {
            let g = asset.group_refs[(child & !NODE_LEAF_BIT) as usize];
            let Some(pool) = asset.slot_of(g.page_id) else {
                visit(Visit::Missing { page: g.page_id });
                continue;
            };
            for i in 0..g.cluster_count() {
                visit(Visit::Cluster {
                    pool,
                    local: g.first_cluster() + i,
                });
            }
        } else {
            for s in 0..4 {
                stack.push((child, s));
            }
        }
    }
}

/// An orthographic shadow face: a box as wide as `2 * half_extent` across `right` and `down`,
/// unbounded along `forward` (a caster anywhere towards or away from the light is listed), drawn
/// into `texels` x `texels`. The CPU half of the face cull of `.agents/CLADE_PLAN.md` ("M4
/// revised"); `vg_cull.wgsl` has no orthographic mode yet, so nothing in the frame uses it.
#[derive(Clone, Copy, Debug)]
pub struct OrthoFace {
    /// Unit vector along the face's width, world space.
    pub right: [f32; 3],
    /// Unit vector along the face's height, orthogonal to `right`.
    pub down: [f32; 3],
    /// Unit vector the light travels along.
    pub forward: [f32; 3],
    /// A point the face is centred on.
    pub centre: [f32; 3],
    /// Half the face's side, world units.
    pub half_extent: f32,
    /// The face's side in texels.
    pub texels: u32,
}

impl OrthoFace {
    /// Whether the box lies wholly beyond one of the four side planes.
    pub fn excludes(&self, b: &RefBox) -> bool {
        let d: [f32; 3] = std::array::from_fn(|k| b.center[k] - self.centre[k]);
        [self.right, self.down].iter().any(|&n| {
            (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]).abs() - b.reach(n) > self.half_extent
        })
    }
}

/// Size in texels of the world-space error `err` in an orthographic face: the same at every
/// distance.
pub fn project_error_ortho(face: &OrthoFace, err: f32) -> f32 {
    if err >= INF_ERROR {
        return 3.0e38;
    }
    err * face.texels as f32 / (2.0 * face.half_extent)
}

/// The clusters of one instance a shadow face draws, as ascending `cluster_slot`s: the cut at
/// `shadow_pixel_error` texels (a root-only instance keeps its own threshold) with no hysteresis,
/// of the clusters inside the face's four side planes. There is no depth or Hi-Z test. A group
/// that is not resident is stood in for by its resident parents; the face requests no pages.
pub fn face_cut(
    face: &OrthoFace,
    inst: &RefInstance,
    asset: &RefAsset<'_>,
    shadow_pixel_error: f32,
) -> Vec<u32> {
    let tau = inst.tau(shadow_pixel_error);
    let exceeds = |_: [f32; 4], err: f32| project_error_ortho(face, err * inst.error_scale()) > tau;
    let entered = |err: f32, _: [f32; 4]| project_error_ortho(face, err * inst.error_scale()) > tau;
    let mut drawn = Vec::new();
    walk_hierarchy(asset, &entered, &mut |visit| {
        let Visit::Cluster { pool, local } = visit else {
            return;
        };
        let c = (asset.cluster)(pool, local);
        if cut_rule(&c, asset.children_resident(&c), &exceeds)
            && !face.excludes(&RefBox::new(inst, &(asset.bounds)(pool, local)))
        {
            drawn.push(helio_vg_format::cluster_slot(pool, local));
        }
    });
    drawn.sort_unstable();
    drawn
}

#[cfg(test)]
mod instance_tests {
    use super::*;

    fn contains(outer: [f32; 4], inner: [f32; 4]) -> bool {
        let d = ((outer[0] - inner[0]).powi(2)
            + (outer[1] - inner[1]).powi(2)
            + (outer[2] - inner[2]).powi(2))
        .sqrt();
        d + inner[3] <= outer[3]
    }

    #[test]
    fn a_union_holds_both_spheres_and_no_sphere_is_the_other() {
        let none = [0.0, 0.0, 0.0, -1.0];
        let a = [1.0, 2.0, 3.0, 0.5];
        assert_eq!(sphere_union(none, a), a);
        // One inside the other: the outer one, unchanged.
        let big = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(sphere_union(a, big), big);
        assert_eq!(sphere_union(big, a), big);
        // Apart, touching, overlapping, far from the origin, very unequal.
        for (p, q) in [
            ([0.0, 0.0, 0.0, 1.0], [10.0, 0.0, 0.0, 1.0]),
            ([0.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0]),
            ([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]),
            (
                [4000.0, -3000.0, 2500.0, 0.25],
                [4003.0, -3001.0, 2500.5, 2.0],
            ),
            ([0.0, 0.0, 0.0, 1.0e-3], [50.0, 50.0, 50.0, 30.0]),
        ] {
            let u = sphere_union(p, q);
            assert!(
                contains(u, p) && contains(u, q),
                "{u:?} does not hold {p:?} and {q:?}"
            );
            let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
            assert!(
                u[3] <= (d + p[3] + q[3]) * 0.5 * 1.001,
                "not the smallest: {u:?}"
            );
        }
    }

    #[test]
    fn only_an_instance_that_is_not_composed_is_dropped_for_its_size() {
        let v =
            RefView::looking_down_neg_z([0.0, 0.0, 0.0], std::f32::consts::FRAC_PI_3, 0.1, 1080.0);
        let plain = |z: f32, flags: u32| {
            RefInstance::translated_scaled(
                [0.0, 0.0, z],
                1.0,
                GpuVgInstance {
                    asset_slot: 0,
                    flags,
                    lod_error_scale: 1.0,
                    object_row: 0,
                },
            )
        };
        let bound = [0.0, 0.0, 0.0, 0.5];
        // 1 m wide: 935 px at 1 m of clear distance, under a pixel past about 935 m.
        let near = plain(-10.0, helio_vg_format::INST_ENABLED);
        let far = plain(-2000.0, helio_vg_format::INST_ENABLED);
        assert!(instance_width_px(&v, &near, bound) > 90.0);
        assert!(instance_width_px(&v, &far, bound) < 1.0);
        assert!(!instance_too_small(
            &v,
            &near,
            bound,
            crate::INSTANCE_MIN_PX
        ));
        assert!(instance_too_small(&v, &far, bound, crate::INSTANCE_MIN_PX));
        // 0 turns the test off; a composed instance is never dropped.
        assert!(!instance_too_small(&v, &far, bound, 0.0));
        let composed = plain(
            -2000.0,
            helio_vg_format::INST_ENABLED | helio_vg_format::INST_COMPOSED,
        );
        assert!(!instance_too_small(
            &v,
            &composed,
            bound,
            crate::INSTANCE_MIN_PX
        ));
        // The eye inside the bound: as wide as can be, never dropped.
        let around = plain(0.2, helio_vg_format::INST_ENABLED);
        assert!(!instance_too_small(
            &v,
            &around,
            bound,
            crate::INSTANCE_MIN_PX
        ));
    }
}

/// The longest one traversal dispatch can hold the GPU when every bound is reached, in
/// microseconds: a workgroup that spends its idle waves and its working ones, at `idle_us` and
/// `work_us` each. Workgroups wait side by side, so their number does not enter.
pub fn traversal_ceiling_us(idle_us: f64, work_us: f64) -> f64 {
    f64::from(crate::WAVE_MAX) * (idle_us + work_us)
}

/// The phase queue's cursors (`queue_reserve`, `queue_claim`, `queue_take` in the shader), one
/// atomic a step, so a test can interleave workgroups in any order between any two of them.
pub mod queue_model {
    /// The queue's shared words, and which slots have been reserved and taken.
    #[derive(Clone, Debug)]
    pub struct Queue {
        /// Slots that stand for instance rows (`queue_seeds`).
        pub seeds: u32,
        /// Stored slots (`params.queue_capacity`).
        pub capacity: u32,
        pub tail: u32,
        pub avail: i32,
        pub head: u32,
    }

    /// A share in flight.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Reserve {
        /// Read the tail.
        Look {
            n: u32,
        },
        /// Move it.
        Move {
            n: u32,
        },
        /// The jobs are written; raise `avail` by what fitted, `[first, first + got)` (`queue_offer`).
        Publish {
            first: u32,
            got: u32,
        },
        Done {
            first: u32,
            got: u32,
        },
    }

    /// A claim in flight.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Claim {
        /// Take the whole share off `avail`.
        Take {
            want: u32,
        },
        /// Put back what was not there.
        Return {
            want: u32,
            got: u32,
        },
        /// Move the head by what was granted.
        Head {
            got: u32,
        },
        Done {
            first: u32,
            got: u32,
        },
    }

    /// A workgroup's waves (`wave_plan`): whether it goes on, and what it has spent.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Waves {
        pub idle: u32,
        pub worked: u32,
        pub left: bool,
        /// It left on a bound, not because the work was done.
        pub cut: bool,
    }

    impl Waves {
        /// The next wave of a group that has `work` for it, while `outstanding` jobs are counted.
        pub fn step(&mut self, work: bool, outstanding: u32) {
            if self.worked >= crate::WAVE_MAX {
                (self.left, self.cut) = (true, true);
            } else if work {
                self.worked += 1;
            } else if outstanding == 0 {
                self.left = true;
            } else {
                self.idle += 1;
                (self.left, self.cut) =
                    (self.idle >= crate::WAVE_MAX, self.idle >= crate::WAVE_MAX);
            }
        }
    }

    impl Queue {
        /// The queue as `cs_seed_instances` leaves it for `seeds` live rows.
        pub fn seeded(seeds: u32, capacity: u32) -> Self {
            Self {
                seeds,
                capacity,
                tail: seeds,
                avail: seeds as i32,
                head: 0,
            }
        }

        /// `queue_end`.
        pub fn end(&self) -> u32 {
            self.seeds + self.capacity
        }

        /// `queue_backlog`.
        pub fn backlog(&self) -> u32 {
            self.avail.max(0) as u32
        }

        /// The next atomic of a share.
        pub fn step_reserve(&mut self, op: Reserve) -> Reserve {
            match op {
                Reserve::Look { .. } if self.tail >= self.end() => {
                    Reserve::Done { first: 0, got: 0 }
                }
                Reserve::Look { n } => Reserve::Move { n },
                Reserve::Move { n } => {
                    let first = self.tail;
                    self.tail += n;
                    let got = n.min(self.end() - first.min(self.end()));
                    Reserve::Publish { first, got }
                }
                Reserve::Publish { first, got } => {
                    self.avail += got as i32;
                    Reserve::Done { first, got }
                }
                done => done,
            }
        }

        /// The next atomic of a claim.
        pub fn step_claim(&mut self, op: Claim) -> Claim {
            match op {
                Claim::Take { want } => {
                    let had = self.avail;
                    self.avail -= want as i32;
                    Claim::Return {
                        want,
                        got: had.clamp(0, want as i32) as u32,
                    }
                }
                Claim::Return { want, got } => {
                    self.avail += (want - got) as i32;
                    Claim::Head { got }
                }
                Claim::Head { got: 0 } => Claim::Done { first: 0, got: 0 },
                Claim::Head { got } => {
                    let first = self.head;
                    self.head += got;
                    Claim::Done { first, got }
                }
                done => done,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn waves(mut work: impl FnMut(u32) -> (bool, u32)) -> (Waves, u32) {
            let mut w = Waves::default();
            let mut n = 0;
            while !w.left {
                let (has, outstanding) = work(n);
                w.step(has, outstanding);
                n += 1;
                assert!(
                    n <= 2 * crate::WAVE_MAX + 1,
                    "a workgroup that never leaves"
                );
            }
            (w, n)
        }

        /// Whatever breaks, a workgroup leaves: a job counted and never run (idle for ever), jobs
        /// that lead back to themselves (work for ever), and a little work now and then, which
        /// must not buy the waiting more time. Done work ends without a cut.
        #[test]
        fn a_workgroup_leaves_whatever_breaks() {
            assert!(waves(|_| (false, 1)).0.cut, "a lost job");
            assert!(waves(|_| (true, 1)).0.cut, "jobs without an end");
            let (w, n) = waves(|i| (i % 1000 == 0, 1));
            assert!(
                w.cut && n < crate::WAVE_MAX + crate::WAVE_MAX / 500,
                "{n} waves"
            );
            assert!(
                !waves(|i| (i < 100, u32::from(i < 200))).0.cut,
                "an ordinary frame"
            );
        }

        /// The driver resets the GPU when a dispatch holds it for two seconds. The latencies are
        /// assumed, on the slow side: every workgroup of the dispatch reading the same words.
        #[test]
        fn a_cut_traversal_ends_before_the_driver_s_watchdog() {
            let worst = crate::reference::traversal_ceiling_us(5.0, 20.0);
            assert!(worst < 1.0e6, "{worst} us");
        }

        #[derive(Clone, Copy)]
        enum Op {
            Idle,
            Share(Reserve),
            Take(Claim),
        }

        /// Workgroups share and claim with their atomics interleaved at random: every claimed slot
        /// was reserved before it was claimed, no slot is claimed twice, and once everyone is done
        /// the jobs left are exactly the ones `avail` counts. From an empty, a seeded and a full
        /// queue.
        #[test]
        fn random_interleavings_hand_out_every_reserved_slot_once() {
            for (case, (seeds, capacity)) in [(0, 64), (0, 4096), (1000, 64), (1000, 4096), (3, 1)]
                .into_iter()
                .enumerate()
            {
                for run in 0..40u32 {
                    let mut seed = 0x9e37_79b9u32 ^ (run * 7919 + case as u32 * 104_729 + 1);
                    let mut random = |below: u32| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed % below
                    };
                    let mut q = Queue::seeded(seeds, capacity);
                    let mut reserved = vec![false; q.end() as usize];
                    reserved[..seeds as usize].fill(true);
                    let mut claimed = vec![false; reserved.len()];
                    let mut groups = [Op::Idle; 24];
                    let mut steps = 0;
                    while steps < 6000 || groups.iter().any(|g| !matches!(g, Op::Idle)) {
                        steps += 1;
                        assert!(steps < 100_000, "an operation never ends");
                        let g = random(24) as usize;
                        groups[g] = match groups[g] {
                            Op::Idle if steps >= 6000 => Op::Idle,
                            Op::Idle if random(4) == 0 => {
                                Op::Share(Reserve::Look { n: 1 + random(480) })
                            }
                            Op::Idle if q.backlog() == 0 => Op::Idle,
                            Op::Idle => Op::Take(Claim::Take {
                                want: (q.backlog() / 24).clamp(1, 64),
                            }),
                            Op::Share(Reserve::Done { .. }) | Op::Take(Claim::Done { .. }) => {
                                Op::Idle
                            }
                            Op::Share(op) => {
                                let next = q.step_reserve(op);
                                if let Reserve::Publish { first, got } = next {
                                    for s in first..first + got {
                                        assert!(
                                            !std::mem::replace(&mut reserved[s as usize], true),
                                            "slot {s} reserved twice"
                                        );
                                    }
                                }
                                Op::Share(next)
                            }
                            Op::Take(op) => {
                                let next = q.step_claim(op);
                                if let Claim::Done { first, got } = next {
                                    for s in first..first + got {
                                        assert!(
                                            reserved[s as usize],
                                            "slot {s} claimed before it was reserved"
                                        );
                                        assert!(
                                            !std::mem::replace(&mut claimed[s as usize], true),
                                            "slot {s} claimed twice"
                                        );
                                    }
                                }
                                Op::Take(next)
                            }
                        };
                    }
                    let left = reserved
                        .iter()
                        .zip(&claimed)
                        .filter(|(r, c)| **r && !**c)
                        .count();
                    assert_eq!(
                        left as i32, q.avail,
                        "jobs left and not counted, or counted and gone"
                    );
                    assert_eq!(q.head as usize, claimed.iter().filter(|c| **c).count());
                    // Whoever is left takes them all.
                    while q.backlog() > 0 {
                        let mut op = Claim::Take {
                            want: q.backlog().min(64),
                        };
                        while !matches!(op, Claim::Done { .. }) {
                            op = q.step_claim(op);
                        }
                    }
                    assert_eq!(
                        q.head,
                        q.tail.min(q.end()),
                        "every reserved slot was handed out"
                    );
                }
            }
        }
    }
}
