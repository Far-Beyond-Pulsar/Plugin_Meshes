//! Mesh objects drawn as composed plants (Clades): the contracts between the
//! meshes' host, which names the objects whose plant is ready, their scene
//! derivation, which takes those objects out of the other draws and lists them,
//! and the virtual-geometry feature, which expands the list into the instances
//! of a run of its own ([`VG_PLANTS`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use helio_core::graph::ports::{Buffer, Contract, Layout};
use helio_vg_format::{VgInstanceSource, VgRun, VgRunGate, VgRunNames};

/// The run of the mesh objects drawn as plants: instances a graph pass publishes, composed and
/// published (`INST_COMPOSED`, `INST_PUBLISHED`), so their object rows and parts are read as an
/// owner's are.
pub const VG_PLANTS: VgRun = VgRun {
    names: VgRunNames {
        inputs: "VgInputsPlants",
        hiz_early: "VgHizEarlyPlants",
        cull_early: "VgCullEarlyPlants",
        raster_early: "VgRasterEarlyPlants",
        hiz_late: "VgHizLatePlants",
        cull_late: "VgCullLatePlants",
        raster_late: "VgRasterLatePlants",
        shade: "VgShadePlants",
    },
    inputs: "vg_plants_cull_inputs",
    hiz_early: "vg_plants_hiz_early",
    builds_hiz_early: true,
    hiz_late: "vg_plants_hiz_late",
    cull_early: "vg_plants_cull_early",
    cull: "vg_plants_cull",
    raster_early: "vg_plants_raster_early",
    raster: "vg_plants_raster",
    tree: None,
    instances: VgInstanceSource::Registry {
        instances: "vg_plants_instances",
        objects: "vg_plants_objects",
        remaps: None,
        count: Some("vg_plants_instance_count"),
    },
    instance_context: "vg_plants_instance_context",
};

/// The composed part table of `run`'s instances, for a run a pass publishes composed instances
/// into; `None` for every other run.
pub fn vg_run_composed_parts(run: &VgRun) -> Option<Contract<Buffer>> {
    (*run == VG_PLANTS).then(|| {
        Contract::buffer(
            "vg_plants_composed_parts",
            Layout {
                id: "helio.meshes.vg_composed_part",
                stride: std::mem::size_of::<helio_vg_format::composed::ComposedPart>() as u64,
            },
        )
    })
}

/// One mesh object drawn as a plant: its sections' object rows and the key of its owned geometry
/// ([`crate::owned_geometry_key`], low word first). 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshPlantRow {
    /// The first of `section_count` rows in the scene's object rows.
    pub object_row: u32,
    pub section_count: u32,
    pub _pad: [u32; 2],
    pub key: [u32; 4],
}

/// The mesh objects drawn as plants this frame ([`MeshPlantRow`]); the first
/// [`MESH_PLANT_COUNT`] word 0 rows are live.
pub const MESH_PLANT_LIST: helio_core::BufferContract<MeshPlantRow> =
    helio_core::BufferContract::new("mesh_plant_list");

/// One row; word 0 counts [`MESH_PLANT_LIST`].
pub const MESH_PLANT_COUNT: helio_core::BufferContract<[u32; 4]> =
    helio_core::BufferContract::new("mesh_plant_count");

/// The clade form rule (`//!use mesh_clade_form`).
pub const CLADE_FORM_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_clade_form", "shaders/clade_form.wgsl");

/// The link between the meshes' host and the run's passes. Clones share it.
#[derive(Clone, Debug, Default)]
pub struct MeshPlantRun(Arc<PlantRunState>);

#[derive(Debug, Default)]
struct PlantRunState {
    gate: VgRunGate,
    wanted: AtomicBool,
    built: AtomicBool,
    listed: AtomicBool,
}

impl MeshPlantRun {
    /// The run's gate: its passes are members while it is open.
    pub fn gate(&self) -> VgRunGate {
        self.0.gate.clone()
    }

    /// The host: whether the project asks for mesh objects to draw as plants. Returns whether
    /// that changed, so the graph has to be built again.
    pub fn set_wanted(&self, wanted: bool) -> bool {
        let changed = self.0.wanted.swap(wanted, Ordering::AcqRel) != wanted;
        if changed {
            self.0.built.store(false, Ordering::Release);
        }
        changed
    }

    pub fn wanted(&self) -> bool {
        self.0.wanted.load(Ordering::Acquire)
    }

    /// The feature: the graph holds the run's passes.
    pub fn set_built(&self) {
        self.0.built.store(true, Ordering::Release);
    }

    /// Whether the run can draw: its passes are in the graph and their pipelines landed. Until
    /// then the objects draw as they do without it.
    pub fn ready(&self) -> bool {
        self.wanted() && self.0.built.load(Ordering::Acquire) && self.0.gate.pipelines_ready()
    }

    /// The host: whether any object is listed.
    pub fn set_listed(&self, listed: bool) {
        self.0.listed.store(listed, Ordering::Release);
    }

    pub fn listed(&self) -> bool {
        self.0.listed.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_run_is_off_until_wanted_and_built() {
        let run = MeshPlantRun::default();
        assert!(!run.ready());
        assert!(run.set_wanted(true));
        assert!(!run.set_wanted(true));
        assert!(!run.ready(), "no passes yet");
        run.set_built();
        assert!(run.ready());
        assert!(run.set_wanted(false));
        assert!(!run.ready());
    }

    #[test]
    fn the_run_has_composed_parts_and_the_others_none() {
        assert!(vg_run_composed_parts(&VG_PLANTS).is_some());
        for run in [VgRun::DIRECT, VgRun::SECONDARY, VgRun::SETS] {
            assert!(vg_run_composed_parts(&run).is_none());
        }
        assert_eq!(std::mem::size_of::<MeshPlantRow>(), 32);
    }
}
