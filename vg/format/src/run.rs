//! A run of the virtual-geometry pipeline in a graph ([`VgRun`]): the names of
//! its passes and every graph key they share, and where its instances come
//! from.
//!
//! A frame can run the pipeline more than once over different instance sets,
//! each run at its own place in the frame: the frame's own instances
//! ([`VgRun::DIRECT`]), and a second set another pass publishes
//! ([`VgRun::SECONDARY`], for instances drawn after other drawers). Every VG
//! pass takes the run it belongs to, so two runs never share a key, a target
//! or a Hi-Z.

/// Where a run's instances come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VgInstanceSource {
    /// The scene's: the VG derivation's `vg_instances` rows and the scene
    /// join's `static_objects` rows (scene buffers).
    Scene,
    /// Buffers a pass of the graph publishes (registry buffers): `instances`
    /// (`array<GpuVgInstance>`), `objects` (`array<StaticObjectRow>`, the rows
    /// the instances' `object_row` index) and, for a run drawn through another
    /// space ([`VgRun::chained`]), `remaps` (`array<u32>` per instance row: the
    /// surface remap its pixels carry,
    /// `helio_frame_api::lighting::VIEW_REMAPS`; `NO_REMAP` for none). A
    /// registry run without `remaps` is drawn where its instances are.
    Registry {
        instances: &'static str,
        objects: &'static str,
        remaps: Option<&'static str>,
        /// The run's composed part table (`crate::composed`), a registry buffer of the pass that
        /// publishes the instances; `None` for a run whose instances are never composed. A
        /// composed instance of the run indexes the run's own `objects` (they are its composed
        /// rows).
        composed: Option<&'static str>,
    },
}

/// A per-instance remap meaning "drawn where it is" (no remap).
pub const NO_REMAP: u32 = u32::MAX;

/// Words of a run's instance count buffer ([`VgRun::instance_count`]): 16 bytes.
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
    pub dense: &'static str,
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
    /// (few, every one a candidate): its cull seeds each instance.
    pub tree: Option<VgRunTree>,
    /// Tier 3's frame data.
    pub dense: &'static str,
    pub instances: VgInstanceSource,
    /// The run's per-instance contexts (`array<VgInstanceContext>`, [`crate::GpuVgInstanceContext`],
    /// indexed like the run's instances): a registry buffer the run's cull writes, one row an
    /// instance it walks, and its later stages read in place of the instance's object row
    /// ([`crate::instance_context_wgsl`]). While the cull publishes none, readers bind
    /// [`crate::instance_context_stand_in`] and the accessor builds the context from the object row.
    pub instance_context: &'static str,
    /// How many instance rows the producer wrote this frame: a registry buffer of the pass that
    /// publishes the instances, [`INSTANCE_COUNT_WORDS`] `u32` words (word
    /// [`INSTANCE_COUNT_WORD`] the rows written; the others are the producer's to define and no
    /// reader of this contract reads them). `None`, or the buffer absent: the cull seeds by the
    /// instance buffer's capacity.
    pub instance_count: Option<&'static str>,
}

impl VgRun {
    /// The frame's own instances, drawn where the classic geometry is.
    pub const DIRECT: VgRun = VgRun {
        names: VgRunNames {
            inputs: "VgInputs",
            hiz_early: "VgHizEarly",
            cull_early: "VgCullEarly",
            raster_early: "VgRasterEarly",
            hiz_late: "VgHizLate",
            cull_late: "VgCullLate",
            raster_late: "VgRasterLate",
            dense: "VgDense",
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
        dense: "vg_dense",
        instances: VgInstanceSource::Scene,
        instance_context: "vg_instance_context",
        instance_count: None,
    };

    /// A second instance set another pass publishes, drawn later in the
    /// frame (after the drawers before it, against the depth they left). Its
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
            dense: "VgDenseSecondary",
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
        dense: "vg_secondary_dense",
        instances: VgInstanceSource::Registry {
            instances: "vg_secondary_instances",
            objects: "vg_secondary_objects",
            remaps: Some("vg_secondary_remaps"),
            composed: None,
        },
        instance_context: "vg_secondary_instance_context",
        instance_count: None,
    };

    /// Instances an owner without a level object per instance publishes (stored
    /// foliage: plants in a packed file), drawn after the drawers before it,
    /// against the depth they left, where they stand: no tree (the producer
    /// lists only what its own cull kept visible), no remaps, no chain clip, no
    /// Tier 3, and no streaming of its own (it reads what the frame's run
    /// streamed).
    pub const FOLIAGE: VgRun = VgRun {
        names: VgRunNames {
            inputs: "VgInputsFoliage",
            hiz_early: "VgHizEarlyFoliage",
            cull_early: "VgCullEarlyFoliage",
            raster_early: "VgRasterEarlyFoliage",
            hiz_late: "VgHizLateFoliage",
            cull_late: "VgCullLateFoliage",
            raster_late: "VgRasterLateFoliage",
            dense: "VgDenseFoliage",
            shade: "VgShadeFoliage",
        },
        inputs: "vg_foliage_cull_inputs",
        hiz_early: "vg_foliage_hiz_early",
        builds_hiz_early: true,
        hiz_late: "vg_foliage_hiz_late",
        cull_early: "vg_foliage_cull_early",
        cull: "vg_foliage_cull",
        raster_early: "vg_foliage_raster_early",
        raster: "vg_foliage_raster",
        tree: None,
        dense: "vg_foliage_dense",
        instances: VgInstanceSource::Registry {
            instances: "vg_foliage_instances",
            objects: "vg_foliage_objects",
            remaps: None,
            composed: Some("vg_foliage_composed_parts"),
        },
        instance_context: "vg_foliage_instance_context",
        instance_count: Some("vg_foliage_instance_count"),
    };

    /// The instances of mesh instance sets (`helio_mesh_api::instance_sets`):
    /// many placements of a mesh without an object each. As the foliage's, but
    /// the producer lists in two halves, the second between the run's own two:
    /// what the last frame's depth hid is tested again against this run's.
    pub const SETS: VgRun = VgRun {
        names: VgRunNames {
            inputs: "VgInputsSets",
            hiz_early: "VgHizEarlySets",
            cull_early: "VgCullEarlySets",
            raster_early: "VgRasterEarlySets",
            hiz_late: "VgHizLateSets",
            cull_late: "VgCullLateSets",
            raster_late: "VgRasterLateSets",
            dense: "VgDenseSets",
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
        dense: "vg_sets_dense",
        instances: VgInstanceSource::Registry {
            instances: "vg_sets_instances",
            objects: "vg_sets_objects",
            remaps: None,
            composed: None,
        },
        instance_context: "vg_sets_instance_context",
        instance_count: Some("vg_sets_instance_count"),
    };

    /// Whether the run's instances are published by a pass of the graph
    /// (registry buffers) rather than the scene's: such a run is a later run
    /// (it streams nothing, has no Tier 3, registers no debug views of its own).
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

    /// The registry keys of a run over published instances: `(instances,
    /// objects, remaps)`; `None` for the scene's.
    pub const fn registry_keys(&self) -> Option<(&'static str, &'static str, Option<&'static str>)> {
        match self.instances {
            VgInstanceSource::Registry {
                instances,
                objects,
                remaps,
                ..
            } => Some((instances, objects, remaps)),
            VgInstanceSource::Scene => None,
        }
    }

    /// The registry key of the run's composed part table ([`VgInstanceSource::Registry`]'s
    /// `composed`), if its instances may be composed.
    pub const fn composed_parts(&self) -> Option<&'static str> {
        match self.instances {
            VgInstanceSource::Registry { composed, .. } => composed,
            VgInstanceSource::Scene => None,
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
        self.0.open.store(open, std::sync::atomic::Ordering::Release);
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
            r.dense,
            r.instance_context,
            r.names.inputs,
            r.names.hiz_early,
            r.names.cull_early,
            r.names.raster_early,
            r.names.hiz_late,
            r.names.cull_late,
            r.names.raster_late,
            r.names.dense,
            r.names.shade,
        ];
        if let Some(tree) = r.tree {
            keys.extend([tree.nodes, tree.header, tree.items]);
        }
        if let Some((instances, objects, remaps)) = r.registry_keys() {
            keys.extend([instances, objects]);
            keys.extend(remaps);
        }
        keys.extend(r.instance_count);
        keys
    }

    #[test]
    fn runs_share_no_key_or_pass_name() {
        // The direct run's `hiz_early` is the frame's own Hi-Z, which no other run names.
        let runs = [VgRun::DIRECT, VgRun::SECONDARY, VgRun::FOLIAGE, VgRun::SETS];
        for (a, run) in runs.iter().enumerate() {
            for other in &runs[a + 1..] {
                for key in keys(run) {
                    assert!(!keys(other).contains(&key), "{key} is shared");
                }
            }
        }
        assert!(VgRun::SECONDARY.tree.is_none() && VgRun::FOLIAGE.tree.is_none());
    }

    #[test]
    fn a_run_is_chained_only_when_it_carries_remaps() {
        assert!(!VgRun::DIRECT.registry() && !VgRun::DIRECT.chained());
        assert!(VgRun::SECONDARY.registry() && VgRun::SECONDARY.chained());
        // The foliage run is published like the secondary one but drawn where it stands.
        assert!(VgRun::FOLIAGE.registry() && !VgRun::FOLIAGE.chained());
        assert!(VgRun::FOLIAGE.builds_hiz_early);
        assert!(VgRun::SETS.registry() && !VgRun::SETS.chained() && VgRun::SETS.builds_hiz_early);
    }

    #[test]
    fn only_the_runs_of_an_owners_list_count_their_instances() {
        assert!(VgRun::DIRECT.instance_count.is_none() && VgRun::SECONDARY.instance_count.is_none());
        assert_eq!(VgRun::FOLIAGE.instance_count, Some("vg_foliage_instance_count"));
        assert_eq!(VgRun::SETS.instance_count, Some("vg_sets_instance_count"));
        assert!(INSTANCE_COUNT_WORD < INSTANCE_COUNT_WORDS);
    }
}
