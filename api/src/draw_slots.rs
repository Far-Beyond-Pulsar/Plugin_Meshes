//! The draw slot and the pool vertex a GPU-driven vertex shader reads, the same
//! on every backend.
//!
//! A GPU-driven draw puts the slot of its first instance in the indirect
//! args' `first_instance`, and its vertex shader used `@builtin(instance_index)`
//! to find it. On DX12 that builtin is `SV_InstanceID` (which starts at 0 for
//! every draw) plus a root constant wgpu writes per draw, and wgpu writes it
//! only for single indirect draws with indirect-call validation on. A
//! `multi_draw_indexed_indirect_count` draw, or any indirect draw with
//! validation off (Helio's release default), gets 0: every draw reads slot 0
//! onward, so copies collapse onto one object and shadows vanish.
//!
//! Per-instance vertex data, by contrast, is offset by `first_instance` on
//! every backend (`StartInstanceLocation` on DX12). So these shaders take
//! their slot as a per-instance vertex attribute at [`DRAW_SLOT_LOCATION`],
//! read from an identity buffer (`[0, 1, 2, …]`) that [`DrawSlots`] keeps
//! large enough for the array the slot indexes.
//!
//! The rule for every GPU-driven draw: an indirect draw whose vertex shader
//! indexes data with `@builtin(instance_index)` and whose args carry a nonzero
//! `first_instance` reads the wrong rows on DX12 without indirect-call
//! validation (the editor's `InstanceFlags::empty()`). Take the slot from this
//! module, or write `first_instance = 0` and bind the base as a stride-0
//! instance-rate attribute (as `helio-pass-vg-raster` does with each bin's
//! range word). A test of such a draw creates its instance with
//! `InstanceFlags::empty()`; the default flags hide the bug.
//!
//! `@builtin(vertex_index)` has the same trap with the args' `base_vertex`:
//! DX12's `SV_VertexID` leaves it out, so a skinned body read the skin cache
//! before its own vertices and lost its legs or took another's. A shader that
//! needs its mesh-pool vertex takes it as a per-vertex attribute at
//! [`DRAW_VERTEX_LOCATION`], which every backend offsets by `base_vertex`, from
//! the identity buffer the skin cache publishes ([`crate::MESH_POOL_VERTICES`],
//! bound with [`draw_vertices`]).

/// Bytes per `GpuInstanceData` (helio-pass-object-batch), for passes whose
/// slot indexes the instance buffer itself.
pub const INSTANCE_BYTES: u64 = std::mem::size_of::<crate::GpuInstanceData>() as u64;

/// The vertex location every GPU-driven vertex shader reads its slot from.
pub const DRAW_SLOT_LOCATION: u32 = 15;

const DRAW_SLOT_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Uint32,
    offset: 0,
    shader_location: DRAW_SLOT_LOCATION,
}];

/// The per-instance vertex buffer layout of [`DrawSlots::buffer`].
pub const DRAW_SLOT_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: 4,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &DRAW_SLOT_ATTRIBUTES,
};

/// The vertex location a skinning vertex shader reads its mesh-pool vertex from.
pub const DRAW_VERTEX_LOCATION: u32 = 14;

const DRAW_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Uint32,
    offset: 0,
    shader_location: DRAW_VERTEX_LOCATION,
}];

/// The per-vertex buffer layout of [`draw_vertices`].
pub const DRAW_VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: 4,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &DRAW_VERTEX_ATTRIBUTES,
};

/// The vertex location a drawer through portals reads the instance's chain from.
pub const DRAW_CHAIN_LOCATION: u32 = 13;

const DRAW_CHAIN_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Uint32,
    offset: 0,
    shader_location: DRAW_CHAIN_LOCATION,
}];

/// The per-instance vertex buffer layout of the portal chain each instance is
/// drawn through: [`crate::PortalOccurrenceFrameData::chains`], with its
/// `instances` as the slots, or [`DrawSlots::no_chains`]. One pipeline draws
/// both.
pub const DRAW_CHAIN_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: 4,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &DRAW_CHAIN_ATTRIBUTES,
};

/// The buffer a drawer binds as [`DRAW_VERTEX_LAYOUT`]: `skin_vertices`, the
/// rows of the drawer's [`crate::MESH_POOL_VERTICES`] port
/// (`ctx.rows(port).map(|r| &r.buffer)`). With no skin cache no vertex is looked
/// up, and `slots`, an identity buffer as well, stands in.
pub fn draw_vertices<'a>(
    skin_vertices: Option<&'a wgpu::Buffer>,
    slots: &'a wgpu::Buffer,
) -> &'a wgpu::Buffer {
    skin_vertices.unwrap_or(slots)
}

/// An identity buffer of `len` numbers, `[0, 1, 2, …]`, for vertex attributes.
pub fn identity_buffer(device: &wgpu::Device, label: &str, len: u32) -> wgpu::Buffer {
    let numbers: Vec<u32> = (0..len).collect();
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&numbers),
            usage: wgpu::BufferUsages::VERTEX,
        },
    )
}

/// An identity `u32` buffer, `[0, 1, 2, …]`, bound as [`DRAW_SLOT_LAYOUT`].
#[derive(Default)]
pub struct DrawSlots {
    buffer: Option<wgpu::Buffer>,
    no_chains: Option<wgpu::Buffer>,
}

impl DrawSlots {
    /// The buffer, holding at least `len` slots (and at least one, so it can
    /// always be bound). It grows by doubling and is never shrunk.
    pub fn buffer(&mut self, device: &wgpu::Device, len: u32) -> &wgpu::Buffer {
        let len = len.max(1);
        let current = self.buffer.as_ref().map_or(0, |b| (b.size() / 4) as u32);
        if current < len {
            let len = len.next_power_of_two().max(64);
            self.buffer = Some(identity_buffer(device, "Draw slots", len));
        }
        self.buffer.as_ref().expect("allocated above")
    }

    /// As long as [`Self::buffer`]'s last, all bits set: instances drawn where
    /// they are, through no chain ([`DRAW_CHAIN_LAYOUT`]).
    pub fn no_chains(&mut self, device: &wgpu::Device) -> &wgpu::Buffer {
        let bytes = self.buffer.as_ref().map_or(4, wgpu::Buffer::size);
        if self.no_chains.as_ref().is_none_or(|b| b.size() < bytes) {
            self.no_chains = Some(wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("Draw slots: no chains"),
                    contents: &vec![u8::MAX; bytes as usize],
                    usage: wgpu::BufferUsages::VERTEX,
                },
            ));
        }
        self.no_chains.as_ref().expect("allocated above")
    }

    /// The slots an array of `bytes` bytes with `stride`-byte elements holds.
    pub fn len_of(bytes: u64, stride: u64) -> u32 {
        (bytes / stride.max(1)).min(u32::MAX as u64) as u32
    }
}
