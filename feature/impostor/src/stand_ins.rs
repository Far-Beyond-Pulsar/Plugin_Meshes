//! Impostors with no object behind them: what is drawn of a streamed level's
//! meshes while their cells are out of the world.
//!
//! The host holds one row a mesh, in the layout the object batch has
//! ([`StandInBuffers`]), so the cull that lists the batch's impostors
//! (`impostor_cull.wgsl`) lists these too, in the same pass. The lists go to
//! the drawer as any other owner's ([`ImpostorInstanceSource`]). Whether a row
//! is drawn, and from which atlas, is its one word of `representation`.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use helio_core::PrepareContext;
use helio_mesh_api::{
    GpuDrawCall, ImpostorInstanceSource, ImpostorSourceBuffers, ImpostorSources, ImpostorSwitch,
};

use crate::pass::{cull_uniforms, CullUniforms, ARGS_BYTES};
use crate::MAX_SLOTS;

/// The rows one workgroup of the cull reads, unless there are too many rows.
const ROWS_A_GROUP: u32 = 256;
/// The most workgroups of one dispatch.
const MAX_GROUPS: u32 = 65_535;

/// A level's stand-ins on the device.
#[derive(Clone)]
pub struct StandInBuffers {
    /// [`helio_mesh_api::GpuInstanceData`]; each row's `object_row` is its own
    /// index.
    pub instances: wgpu::Buffer,
    /// [`stand_in_groups`] of the rows.
    pub groups: wgpu::Buffer,
    /// A word a row: `REPRESENTATION_IMPOSTOR_FIRST` and the atlas slot, or 0
    /// for one that is not drawn.
    pub representation: wgpu::Buffer,
}

/// The rows as the draw groups the cull walks, a workgroup each.
pub fn stand_in_groups(rows: u32) -> Vec<GpuDrawCall> {
    let size = ROWS_A_GROUP.max(rows.div_ceil(MAX_GROUPS));
    (0..rows)
        .step_by(size as usize)
        .map(|first| GpuDrawCall {
            index_count: 0,
            first_index: 0,
            vertex_offset: 0,
            first_instance: first,
            instance_count: size.min(rows - first),
        })
        .collect()
}

/// Between the host that holds the stand-ins and the passes that draw them.
/// Clones share it.
#[derive(Clone, Default)]
pub struct StandIns(Arc<Mutex<Option<StandInBuffers>>>);

impl StandIns {
    /// What is drawn from now on; `None`: nothing.
    pub fn publish(&self, buffers: Option<StandInBuffers>) {
        *lock(&self.0) = buffers;
    }
}

fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The lists of the view, from their cull to the drawer.
#[derive(Default)]
struct Listed(Mutex<Option<ImpostorSourceBuffers>>);

impl ImpostorInstanceSource for Listed {
    fn buffers(&self) -> Option<ImpostorSourceBuffers> {
        lock(&self.0).clone()
    }
}

/// One frame's cull of the stand-ins.
pub(crate) struct StandInWork {
    pub(crate) group: wgpu::BindGroup,
    pub(crate) args: wgpu::Buffer,
    pub(crate) workgroups: u32,
}

/// The stand-ins' part of a view's impostor cull.
pub(crate) struct StandInCull {
    stand_ins: StandIns,
    listed: Arc<Listed>,
    uniforms: wgpu::Buffer,
    args: wgpu::Buffer,
    visible: Option<wgpu::Buffer>,
}

impl StandInCull {
    /// Culls `stand_ins` and offers the lists to the drawer of `sources`.
    pub(crate) fn new(
        device: &wgpu::Device,
        stand_ins: StandIns,
        sources: &ImpostorSources,
    ) -> Self {
        let listed = Arc::<Listed>::default();
        sources.offer("meshes.stand_ins", listed.clone());
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            stand_ins,
            listed,
            uniforms: buffer(
                "Impostor Stand-In Cull Uniforms",
                std::mem::size_of::<CullUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            args: buffer(
                "Impostor Stand-In Draws",
                u64::from(MAX_SLOTS) * ARGS_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            visible: None,
        }
    }

    /// Until [`Self::list`], nothing is listed. No geometry takes over from a
    /// stand-in, so it is drawn however wide it is, and inside its bounding
    /// sphere, where the cull takes it for wider than any switch (1e30 times).
    pub(crate) fn prepare(&self, ctx: &PrepareContext, slots: u32) {
        *lock(&self.listed.0) = None;
        if slots == 0 || lock(&self.stand_ins.0).is_none() {
            return;
        }
        let always = ImpostorSwitch {
            size: helio_core::DisplayPixels(1e30),
            dissolve_band: f32::MAX,
        };
        let uniforms = cull_uniforms(ctx, always, slots);
        ctx.queue
            .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
    }

    /// What to record for this frame's stand-ins. `bind` makes the cull's bind
    /// group of its uniforms, instances, groups, representation, draws and list.
    pub(crate) fn list(
        &mut self,
        device: &wgpu::Device,
        slots: u32,
        bind: impl FnOnce([&wgpu::Buffer; 6]) -> wgpu::BindGroup,
    ) -> Option<StandInWork> {
        let held = lock(&self.stand_ins.0).clone()?;
        // An index a row: as long as the words are.
        let size = held.representation.size();
        let visible = match self.visible.take().filter(|b| b.size() == size) {
            Some(visible) => visible,
            None => device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor Stand-In Visible"),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        };
        let group = bind([
            &self.uniforms,
            &held.instances,
            &held.groups,
            &held.representation,
            &self.args,
            &visible,
        ]);
        *lock(&self.listed.0) = Some(ImpostorSourceBuffers {
            instances: held.instances,
            visible: visible.clone(),
            args: self.args.clone(),
            slots,
            bands: 1,
            near_bands: 1,
        });
        self.visible = Some(visible);
        Some(StandInWork {
            group,
            args: self.args.clone(),
            workgroups: (held.groups.size() / std::mem::size_of::<GpuDrawCall>() as u64) as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_cover_every_row_once_in_one_dispatch() {
        for rows in [1, 256, 257, 100_000, 20_000_000] {
            let groups = stand_in_groups(rows);
            assert!(groups.len() as u32 <= MAX_GROUPS);
            let mut next = 0;
            for group in groups {
                assert_eq!(group.first_instance, next);
                next += group.instance_count;
            }
            assert_eq!(next, rows);
        }
    }
}
