//! A run of the virtual-geometry pipeline in a graph ([`VgRun`]): the names of
//! its passes and every graph key they share, and where its instances come
//! from.
//!
//! A frame draws every instance that stands where it is in one run
//! ([`VgRun::DIRECT`]): the scene's, and those an owner without a level object
//! per instance publishes ([`VgPublished`]). A second run draws the scene's
//! again through portal chains ([`VgRun::SECONDARY`]), after other drawers, and
//! a third the mesh instance sets ([`VgRun::SETS`]). Every VG pass takes the run
//! it belongs to, so two runs never share a key, a target or a Hi-Z.

/// Where a run's instances come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VgInstanceSource {
    /// The scene's: the VG derivation's `vg_instances` rows and the scene
    /// join's `static_objects` rows (scene buffers), then the rows of
    /// `published`, where a pass of the graph publishes them.
    Scene { published: VgPublished },
    /// Buffers a pass of the graph publishes (registry buffers): `instances`
    /// (`array<GpuVgInstance>`), `objects` (`array<StaticObjectRow>`, the rows
    /// the instances' `object_row` index); for a run drawn through another
    /// space ([`VgRun::chained`]), `remaps` (`array<u32>` per instance row: the
    /// surface remap its pixels carry,
    /// `helio_frame_api::lighting::VIEW_REMAPS`); and, where the producer counts
    /// what it wrote, `count` (as [`VgPublished::count`]; without it every row
    /// the buffer holds is read).
    Registry {
        instances: &'static str,
        objects: &'static str,
        remaps: Option<&'static str>,
        count: Option<&'static str>,
    },
}

/// Instances an owner without a level object per instance publishes into the
/// frame's own run (stored foliage: plants in a packed file), as registry
/// buffers of one pass of the graph. The run walks them after the scene's
/// rows, seeding each: they are what the owner's own cull kept, so there is no
/// tree over them.
///
/// All four are published, or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgPublished {
    /// `array<GpuVgInstance>`, copyable (`COPY_SRC`). Every row has
    /// [`crate::INST_PUBLISHED`] set, so its `object_row` indexes `objects`.
    pub instances: &'static str,
    /// `array<StaticObjectRow>`.
    pub objects: &'static str,
    /// The part table of the composed rows ([`crate::composed`];
    /// [`crate::composed::stand_in`] while none is composed).
    pub composed_parts: &'static str,
    /// How many instance rows the owner wrote this frame:
    /// [`INSTANCE_COUNT_WORDS`] `u32` words (word [`INSTANCE_COUNT_WORD`] the
    /// rows written; the others are the owner's to define and no reader of
    /// this contract reads them).
    pub count: &'static str,
}

/// A per-instance remap meaning "drawn where it is" (no remap).
pub const NO_REMAP: u32 = u32::MAX;

/// Words of an owner's instance count buffer ([`VgPublished::count`]): 16 bytes.
pub const INSTANCE_COUNT_WORDS: u32 = 4;
/// The word of the count buffer holding the instance rows written this frame (WGSL
/// `VG_INSTANCE_COUNT_WORD`). A reader clamps it to the instance buffer's length.
pub const INSTANCE_COUNT_WORD: u32 = 0;

/// The names of a run's passes (timings, membership, debugging).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgRunNames {
    pub inputs: &'static str,
    pub hiz_early: &'static str,
    pub cull_early: &'static str,
    pub raster_early: &'static str,
    pub hiz_late: &'static str,
    pub cull_late: &'static str,
    pub raster_late: &'static str,
    pub shade: &'static str,
}

/// The graph keys of a run's instance BVH (`helio-pass-vg-bvh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgRunTree {
    pub nodes: &'static str,
    pub header: &'static str,
    pub items: &'static str,
}

/// One run of the virtual-geometry pipeline ([`crate::run`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgRun {
    pub names: VgRunNames,
    /// `VgCullInputs`, published by the run's inputs pass.
    pub inputs: &'static str,
    /// The Hi-Z the early cull tests against: the frame's (last frame's
    /// depth) for the direct run, or one the run builds itself
    /// ([`Self::builds_hiz_early`]).
    pub hiz_early: &'static str,
    /// Whether the run builds [`Self::hiz_early`] from the frame's depth as it
    /// stands where the run draws (after the drawers before it).
    pub builds_hiz_early: bool,
    /// The Hi-Z of the run's own phase-0 depth (the late cull's).
    pub hiz_late: &'static str,
    /// The cull's frame data after phase 0 and after phase 1.
    pub cull_early: &'static str,
    pub cull: &'static str,
    /// The raster's frame data after each phase.
    pub raster_early: &'static str,
    pub raster: &'static str,
    /// The run's instance BVH, which its cull walks from the root; `None`
    /// for a run whose instances are already the result of a spatial query
    /// (few, every one a candidate): its cull seeds each instance, as it does
    /// the published rows of a run that has one.
    pub tree: Option<VgRunTree>,
    pub instances: VgInstanceSource,
    /// The run's per-instance contexts (`array<VgInstanceContext>`, [`crate::GpuVgInstanceContext`],
    /// indexed like the run's instances): a registry buffer the run's cull writes, one row an
    /// instance it walks, and its later stages read in place of the instance's object row
    /// ([`crate::instance_context_wgsl`]). While the cull publishes none, readers bind
    /// [`crate::instance_context_stand_in`] and the accessor builds the context from the object row.
    pub instance_context: &'static str,
}

impl VgRun {
    /// The frame's own instances, drawn where they stand: the scene's and the
    /// published ones, in one cut, one visibility buffer and one resolve.
    pub const DIRECT: VgRun = VgRun {
        names: VgRunNames {
            inputs: "VgInputs",
            hiz_early: "VgHizEarly",
            cull_early: "VgCullEarly",
            raster_early: "VgRasterEarly",
            hiz_late: "VgHizLate",
            cull_late: "VgCullLate",
            raster_late: "VgRasterLate",
            shade: "VgShade",
        },
        inputs: "vg_cull_inputs",
        hiz_early: "hiz",
        builds_hiz_early: false,
        hiz_late: "vg_hiz_late",
        cull_early: "vg_cull_early",
        cull: "vg_cull",
        raster_early: "vg_raster_early",
        raster: "vg_raster",
        tree: Some(VgRunTree {
            nodes: "vg_gcbvh_nodes",
            header: "vg_gcbvh_header",
            items: "vg_gcbvh_items",
        }),
        instances: VgInstanceSource::Scene {
            published: VgPublished {
                instances: "vg_published_instances",
                objects: "vg_published_objects",
                composed_parts: "vg_published_composed_parts",
                count: "vg_published_count",
            },
        },
        instance_context: "vg_instance_context",
    };

    /// The scene's instances again, placed through the frame's portal chains,
    /// drawn later in the frame (after the drawers before it, against the depth
    /// they left). Its
    /// instances are what a spatial query found (no tree: the cull seeds
    /// each).
    pub const SECONDARY: VgRun = VgRun {
        names: VgRunNames {
            inputs: "VgInputsSecondary",
            hiz_early: "VgHizEarlySecondary",
            cull_early: "VgCullEarlySecondary",
            raster_early: "VgRasterEarlySecondary",
            hiz_late: "VgHizLateSecondary",
            cull_late: "VgCullLateSecondary",
            raster_late: "VgRasterLateSecondary",
            shade: "VgShadeSecondary",
        },
        inputs: "vg_secondary_cull_inputs",
        hiz_early: "vg_secondary_hiz_early",
        builds_hiz_early: true,
        hiz_late: "vg_secondary_hiz_late",
        cull_early: "vg_secondary_cull_early",
        cull: "vg_secondary_cull",
        raster_early: "vg_secondary_raster_early",
        raster: "vg_secondary_raster",
        tree: None,
        instances: VgInstanceSource::Registry {
            instances: "vg_secondary_instances",
            objects: "vg_secondary_objects",
            remaps: Some("vg_secondary_remaps"),
            count: None,
        },
        instance_context: "vg_secondary_instance_context",
    };

    /// The instances of mesh instance sets (`helio_mesh_api::instance_sets`):
    /// many placements of a mesh without an object each, drawn where they stand
    /// after the frame's run, against the depth it left. The producer lists only
    /// what its own cull kept (no tree), in two halves, the second between the
    /// run's own two: what the last frame's depth hid is tested again against
    /// this run's.
    pub const SETS: VgRun = VgRun {
        names: VgRunNames {
            inputs: "VgInputsSets",
            hiz_early: "VgHizEarlySets",
            cull_early: "VgCullEarlySets",
            raster_early: "VgRasterEarlySets",
            hiz_late: "VgHizLateSets",
            cull_late: "VgCullLateSets",
            raster_late: "VgRasterLateSets",
            shade: "VgShadeSets",
        },
        inputs: "vg_sets_cull_inputs",
        hiz_early: "vg_sets_hiz_early",
        builds_hiz_early: true,
        hiz_late: "vg_sets_hiz_late",
        cull_early: "vg_sets_cull_early",
        cull: "vg_sets_cull",
        raster_early: "vg_sets_raster_early",
        raster: "vg_sets_raster",
        tree: None,
        instances: VgInstanceSource::Registry {
            instances: "vg_sets_instances",
            objects: "vg_sets_objects",
            remaps: None,
            count: Some("vg_sets_instance_count"),
        },
        instance_context: "vg_sets_instance_context",
    };

    /// Whether the run's instances are published by a pass of the graph
    /// (registry buffers) rather than the scene's: such a run is a later run
    /// (it streams nothing, registers no debug views of its own).
    pub const fn registry(&self) -> bool {
        matches!(self.instances, VgInstanceSource::Registry { .. })
    }

    /// Whether the run's instances are drawn through another space (portal
    /// chains): they carry remaps, their surfaces are tagged and every pixel
    /// is clipped to its chain.
    pub const fn chained(&self) -> bool {
        matches!(
            self.instances,
            VgInstanceSource::Registry {
                remaps: Some(_),
                ..
            }
        )
    }

    /// The keys of a registry run's instances, their object rows and their count.
    pub const fn registry_keys(
        &self,
    ) -> Option<(&'static str, &'static str, Option<&'static str>)> {
        match self.instances {
            VgInstanceSource::Registry {
                instances,
                objects,
                count,
                ..
            } => Some((instances, objects, count)),
            VgInstanceSource::Scene { .. } => None,
        }
    }

    /// The keys an owner publishes its instances under, for a run that draws
    /// them.
    pub const fn published(&self) -> Option<VgPublished> {
        match self.instances {
            VgInstanceSource::Scene { published } => Some(published),
            VgInstanceSource::Registry { .. } => None,
        }
    }

    /// [`Self::tree`] of a run that has one.
    pub const fn tree(&self) -> VgRunTree {
        match self.tree {
            Some(tree) => tree,
            None => panic!("the run seeds its instances: it has no tree"),
        }
    }
}

/// Whether a run's passes are members of this frame's graph: shared by every
/// pass of a run whose content another pass decides (a run over instances it
/// publishes: scheduled only while it publishes some). Open by default.
///
/// It also answers whether the run can draw yet ([`Self::pipelines_ready`]):
/// the run's passes compile their long pipelines on a worker and each watches
/// its compile here, so the owner draws its instances another way (its classic
/// drawer) until they land instead of not at all.
#[derive(Clone, Default)]
pub struct VgRunGate(std::sync::Arc<GateState>);

/// Whether a run has no instance to draw, asked before each frame.
pub type VgIdle = std::sync::Arc<dyn Fn() -> bool + Send + Sync>;

/// A run's pipelines: one probe per compile, true once it landed.
type ReadyProbe = Box<dyn Fn() -> bool + Send + Sync>;

struct GateState {
    open: std::sync::atomic::AtomicBool,
    probes: std::sync::Mutex<Vec<ReadyProbe>>,
}

impl Default for GateState {
    fn default() -> Self {
        Self {
            open: std::sync::atomic::AtomicBool::new(true),
            probes: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl std::fmt::Debug for VgRunGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VgRunGate")
            .field("open", &self.is_open())
            .field("pipelines_ready", &self.pipelines_ready())
            .finish()
    }
}

impl VgRunGate {
    pub fn set(&self, open: bool) {
        self.0
            .open
            .store(open, std::sync::atomic::Ordering::Release);
    }

    pub fn is_open(&self) -> bool {
        self.0.open.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Adds a compile of the run's to wait for: `ready` answers whether it
    /// landed (cheap: read every frame).
    pub fn watch(&self, ready: impl Fn() -> bool + Send + Sync + 'static) {
        self.0
            .probes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Box::new(ready));
    }

    /// Whether every pipeline the run's passes compile has landed (with none
    /// watched, yes).
    pub fn pipelines_ready(&self) -> bool {
        self.0
            .probes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .all(|ready| ready())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gate_is_ready_once_every_watched_compile_landed() {
        let gate = VgRunGate::default();
        assert!(gate.pipelines_ready(), "nothing watched: ready");
        let landed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let probe = std::sync::Arc::clone(&landed);
        gate.watch(move || probe.load(std::sync::atomic::Ordering::Acquire));
        gate.watch(|| true);
        let clone = gate.clone();
        assert!(!clone.pipelines_ready(), "one compile still running");
        landed.store(true, std::sync::atomic::Ordering::Release);
        assert!(clone.pipelines_ready());
        assert!(clone.is_open(), "readiness leaves membership alone");
    }

    fn keys(r: &VgRun) -> Vec<&'static str> {
        let mut keys = vec![
            r.inputs,
            r.hiz_early,
            r.hiz_late,
            r.cull_early,
            r.cull,
            r.raster_early,
            r.raster,
            r.instance_context,
            r.names.inputs,
            r.names.hiz_early,
            r.names.cull_early,
            r.names.raster_early,
            r.names.hiz_late,
            r.names.cull_late,
            r.names.raster_late,
            r.names.shade,
        ];
        if let Some(tree) = r.tree {
            keys.extend([tree.nodes, tree.header, tree.items]);
        }
        match r.instances {
            VgInstanceSource::Scene { published: p } => {
                keys.extend([p.instances, p.objects, p.composed_parts, p.count])
            }
            VgInstanceSource::Registry {
                instances,
                objects,
                remaps,
                count,
            } => {
                keys.extend([instances, objects].into_iter().chain(remaps).chain(count));
            }
        }
        keys
    }

    #[test]
    fn runs_share_no_key_or_pass_name() {
        // The direct run's `hiz_early` is the frame's own Hi-Z, which no other run names.
        let runs = [VgRun::DIRECT, VgRun::SECONDARY, VgRun::SETS];
        for (a, run) in runs.iter().enumerate() {
            for other in &runs[a + 1..] {
                for key in keys(run) {
                    assert!(!keys(other).contains(&key), "{key} is shared");
                }
            }
        }
    }

    /// Portals do not draw composed plants (Plugin_Meshes#54; Pulsar-Native's
    /// `docs/public/docs/engine-dev/geometry/clade.md`, "Portals (not built)"): composed instances are published rows
    /// with composed parts, and the run drawn through chains binds neither.
    #[test]
    fn composed_instances_are_not_drawn_through_portals() {
        assert!(VgRun::SECONDARY.chained() && VgRun::SECONDARY.published().is_none());
        assert!(keys(&VgRun::SECONDARY)
            .iter()
            .all(|key| !key.contains("composed")));
        assert!(keys(&VgRun::DIRECT)
            .iter()
            .any(|key| key.contains("composed")));
    }

    #[test]
    fn only_the_frame_s_run_draws_the_published_rows() {
        assert!(
            !VgRun::DIRECT.registry()
                && !VgRun::DIRECT.chained()
                && VgRun::DIRECT.published().is_some()
        );
        assert!(VgRun::DIRECT.tree.is_some() && !VgRun::DIRECT.builds_hiz_early);
        assert!(VgRun::SECONDARY.registry() && VgRun::SECONDARY.chained());
        assert!(VgRun::SETS.registry() && !VgRun::SETS.chained());
        for run in [VgRun::SECONDARY, VgRun::SETS] {
            assert!(run.published().is_none() && run.tree.is_none() && run.builds_hiz_early);
        }
        assert!(INSTANCE_COUNT_WORD < INSTANCE_COUNT_WORDS);
    }
}
