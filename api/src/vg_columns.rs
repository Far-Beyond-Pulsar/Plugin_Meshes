//! The columns of a virtual-geometry run whose instances a pass publishes
//! ([`VgRun`]): the owner (stored foliage, mesh instance sets) writes them, the
//! run's cull and shading passes read them. The names are the run's own, so
//! two runs never share a column.

use helio_core::graph::ports::{Buffer, Contract, Layout};
use helio_vg_format::{VgInstanceSource, VgRun};

use crate::{GpuVgInstance, StaticObjectRow};

/// One published run's instance columns.
#[derive(Clone, Copy)]
pub struct VgRunInstances {
    /// [`GpuVgInstance`] rows.
    pub instances: Contract<Buffer>,
    /// [`StaticObjectRow`]s the instances' `object_row` indexes (a composed
    /// instance's are its composed rows).
    pub objects: Contract<Buffer>,
    /// One `u32` surface remap an instance row, for a chained run.
    pub remaps: Option<Contract<Buffer>>,
    /// The run's composed part table.
    pub composed: Option<Contract<Buffer>>,
    /// [`helio_vg_format::INSTANCE_COUNT_WORDS`] words: the rows written.
    pub count: Option<Contract<Buffer>>,
}

/// `run`'s published columns; `None` for the scene's run.
pub const fn vg_run_instances(run: &VgRun) -> Option<VgRunInstances> {
    let VgInstanceSource::Registry {
        instances,
        objects,
        remaps,
        composed,
    } = run.instances
    else {
        return None;
    };
    Some(VgRunInstances {
        instances: rows(instances, "helio.meshes.vg_instance", std::mem::size_of::<GpuVgInstance>() as u64),
        objects: rows(objects, "helio.meshes.static_object", std::mem::size_of::<StaticObjectRow>() as u64),
        remaps: match remaps {
            Some(name) => Some(rows(name, "helio.u32", 4)),
            None => None,
        },
        composed: match composed {
            Some(name) => Some(rows(
                name,
                "helio.vg.composed_part",
                std::mem::size_of::<helio_vg_format::composed::ComposedPart>() as u64,
            )),
            None => None,
        },
        count: match run.instance_count {
            Some(name) => Some(rows(
                name,
                "helio.meshes.vg_instance_count",
                helio_vg_format::INSTANCE_COUNT_WORDS as u64 * 4,
            )),
            None => None,
        },
    })
}

const fn rows(name: &'static str, id: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id, stride })
}
