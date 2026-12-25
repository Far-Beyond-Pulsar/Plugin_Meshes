//! The columns a run's passes hand each other ([`VgRun`] names them), built
//! from the run so two runs never share one.

use helio_core::graph::ports::{Buffer, Contract, Layout, Texture, TextureType, Value};
use helio_vg_format::{GpuVgInstanceContext, VgRun};

use crate::{VgCullFrameData, VgCullHandle, VgCullInputsData};

/// One run's cull columns.
#[derive(Clone, Copy)]
pub struct VgRunColumns {
    /// What the run's inputs pass gathers for the cull and the raster.
    pub inputs: Contract<Value<VgCullInputsData>>,
    /// The cull's result after phase 0 and after phase 1.
    pub cull_early: Contract<Value<VgCullFrameData>>,
    pub cull: Contract<Value<VgCullFrameData>>,
    /// `array<VgInstanceContext>`, indexed like the run's instances.
    pub instance_context: Contract<Buffer>,
    /// The pyramid the early cull tests against: the frame's
    /// (`helio_frame_api::depth::HIZ`) for the direct run, else the run's own.
    pub hiz_early: Contract<Texture>,
    /// The frame's pyramid (last frame's depth), for a run that culls two-pass
    /// over this frame's.
    pub hiz_last: Contract<Texture>,
    /// The pyramid of the run's phase-0 depth.
    pub hiz_late: Contract<Texture>,
    /// The early cull's host handle, offered by the graph.
    pub handle: Contract<Value<VgCullHandle>>,
}

/// A full-mip `R32Float` pyramid, the type of the frame's Hi-Z.
pub const fn pyramid(name: &'static str) -> Contract<Texture> {
    let mut ty = TextureType::internal(wgpu::TextureFormat::R32Float);
    ty.mips = TextureType::FULL_MIPS;
    Contract::texture(name, ty)
}

/// `run`'s columns.
pub const fn run_columns(run: &VgRun) -> VgRunColumns {
    VgRunColumns {
        inputs: Contract::<Value<VgCullInputsData>>::value(run.inputs, "helio.vg.cull_inputs"),
        cull_early: Contract::<Value<VgCullFrameData>>::value(
            run.cull_early,
            "helio.vg.cull_frame",
        ),
        cull: Contract::<Value<VgCullFrameData>>::value(run.cull, "helio.vg.cull_frame"),
        instance_context: Contract::buffer(
            run.instance_context,
            Layout {
                id: "helio.vg.instance_context",
                stride: std::mem::size_of::<GpuVgInstanceContext>() as u64,
            },
        ),
        hiz_early: pyramid(run.hiz_early),
        hiz_last: pyramid(VgRun::DIRECT.hiz_early),
        hiz_late: pyramid(run.hiz_late),
        handle: Contract::<Value<VgCullHandle>>::value(
            run.names.cull_early,
            "helio.vg.cull_handle",
        ),
    }
}
