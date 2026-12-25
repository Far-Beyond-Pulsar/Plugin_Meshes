//! The columns instances reach a virtual-geometry run on when a pass publishes
//! them ([`VgRun`]): the owner (stored foliage, mesh instance sets, the portal
//! chains) writes them, the run's cull and shading passes read them. The names
//! are the run's own, so two runs never share a column.

use helio_core::graph::ports::{Buffer, Contract, Layout};
use helio_vg_format::{VgInstanceSource, VgRun};

use crate::{GpuVgInstance, StaticObjectRow};

/// The instance columns of a run whose every instance a pass publishes.
#[derive(Clone, Copy)]
pub struct VgRunInstances {
    /// [`GpuVgInstance`] rows.
    pub instances: Contract<Buffer>,
    /// [`StaticObjectRow`]s the instances' `object_row` indexes.
    pub objects: Contract<Buffer>,
    /// One `u32` surface remap an instance row, for a chained run.
    pub remaps: Option<Contract<Buffer>>,
    /// [`helio_vg_format::INSTANCE_COUNT_WORDS`] words: the rows written.
    pub count: Option<Contract<Buffer>>,
}

/// `run`'s published columns; `None` for the scene's run.
pub const fn vg_run_instances(run: &VgRun) -> Option<VgRunInstances> {
    let VgInstanceSource::Registry {
        instances,
        objects,
        remaps,
        count: counted,
    } = run.instances
    else {
        return None;
    };
    Some(VgRunInstances {
        instances: instance_rows(instances),
        objects: object_rows(objects),
        remaps: match remaps {
            Some(name) => Some(rows(name, "helio.u32", 4)),
            None => None,
        },
        count: match counted {
            Some(name) => Some(count(name)),
            None => None,
        },
    })
}

/// The columns of the instances an owner publishes beside the scene's
/// ([`helio_vg_format::VgPublished`]): all of them, or none.
#[derive(Clone, Copy)]
pub struct VgPublishedInstances {
    /// [`GpuVgInstance`] rows, copyable (`COPY_SRC`).
    pub instances: Contract<Buffer>,
    /// [`StaticObjectRow`]s the instances' `object_row` indexes.
    pub objects: Contract<Buffer>,
    /// The part table of the composed rows.
    pub composed_parts: Contract<Buffer>,
    /// [`helio_vg_format::INSTANCE_COUNT_WORDS`] words: the rows written.
    pub count: Contract<Buffer>,
}

/// What an owner publishes into `run`; `None` for a run that draws no owner's
/// instances beside its own.
pub const fn vg_published_instances(run: &VgRun) -> Option<VgPublishedInstances> {
    let Some(published) = run.published() else {
        return None;
    };
    Some(VgPublishedInstances {
        instances: instance_rows(published.instances),
        objects: object_rows(published.objects),
        composed_parts: rows(
            published.composed_parts,
            "helio.vg.composed_part",
            std::mem::size_of::<helio_vg_format::composed::ComposedPart>() as u64,
        ),
        count: count(published.count),
    })
}

const fn instance_rows(name: &'static str) -> Contract<Buffer> {
    rows(
        name,
        "helio.meshes.vg_instance",
        std::mem::size_of::<GpuVgInstance>() as u64,
    )
}

const fn object_rows(name: &'static str) -> Contract<Buffer> {
    rows(
        name,
        "helio.meshes.static_object",
        std::mem::size_of::<StaticObjectRow>() as u64,
    )
}

const fn count(name: &'static str) -> Contract<Buffer> {
    rows(
        name,
        "helio.meshes.vg_instance_count",
        helio_vg_format::INSTANCE_COUNT_WORDS as u64 * 4,
    )
}

const fn rows(name: &'static str, id: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id, stride })
}
