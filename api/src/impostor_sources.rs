//! A second source of instances for the impostor G-buffer drawer. The drawer
//! marches an atlas for each instance of the object batch; a plugin that holds
//! instances of its own (stored foliage: plants in a packed file, with no
//! entity each) offers an [`ImpostorInstanceSource`] and the drawer issues its
//! draws after the batch's, binding the same atlases, the same pipeline and the
//! same shader. The source lists its instances per atlas slot, as the drawer's
//! own cull does: an `instances` buffer of [`crate::GpuInstanceData`], a
//! `visible` list of indices into it (what a draw's first instance indexes) and
//! one [`IMPOSTOR_ARGS_BYTES`] draw per slot. A graph without an offer draws the
//! batch alone.
//!
//! Sun shadows of the offered instances are not part of this seam: the shadow
//! drawer and the traced shadows read the object batch.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Atlas slots a renderer holds: the length of the drawer's slot table, and of
/// a source's draw table.
pub const IMPOSTOR_MAX_SLOTS: u32 = 1024;

/// Depth bands a source may split its draws into: nearest first. The drawer issues the
/// bands in order, each band's slots after the one before, so the depth test (early where the
/// device allows it) rejects the proxies of what a nearer band already covered before their
/// atlas is marched. The source owns what a band is; the drawer only keeps the order.
pub const IMPOSTOR_MAX_BANDS: u32 = 8;

/// Bytes of a slot's indirect draw (`wgpu::util::DrawIndirectArgs`): the proxy
/// box's vertex count, the instance count, the first vertex and the first
/// instance (the slot's first entry in [`ImpostorSourceBuffers::visible`]).
pub const IMPOSTOR_ARGS_BYTES: u64 = 16;

/// Vertices of the far proxy: a rectangle of two triangles, in place of the box's
/// twelve ([`ImpostorSourceBuffers::near_bands`]).
pub const IMPOSTOR_FAR_VERTICES: u32 = 6;

/// What a source lists this frame.
#[derive(Clone)]
pub struct ImpostorSourceBuffers {
    /// [`crate::GpuInstanceData`] rows, with [`crate::INSTANCE_FLAG_IMPOSTOR`] and
    /// [`crate::INSTANCE_FLAG_IMPOSTOR_READY`] set.
    pub instances: wgpu::Buffer,
    /// `u32` indices into `instances`; a slot's draw reads from its first instance on.
    pub visible: wgpu::Buffer,
    /// One draw a slot and band ([`IMPOSTOR_ARGS_BYTES`] each): band `b`'s draw of slot `n` is at
    /// `(b * IMPOSTOR_MAX_SLOTS + n) * IMPOSTOR_ARGS_BYTES`. One band is the slots' draws from the
    /// start of the buffer.
    pub args: wgpu::Buffer,
    /// Slots `args` holds a draw for, at most [`IMPOSTOR_MAX_SLOTS`].
    pub slots: u32,
    /// Bands `args` holds (1..=[`IMPOSTOR_MAX_BANDS`]), drawn nearest first.
    pub bands: u32,
    /// Bands before this one draw the box proxy; this one and the bands after it draw the far
    /// rectangle ([`IMPOSTOR_FAR_VERTICES`] vertices an instance, written into `args`). `bands` or
    /// more: every band draws boxes.
    pub near_bands: u32,
}

/// An owner of instances the impostor drawer may draw.
pub trait ImpostorInstanceSource: Send + Sync {
    /// The lists this frame's passes before the drawer wrote, or `None` when
    /// there is nothing to draw (no layer, or the lists are not built yet).
    /// Called while the drawer records, so the buffers may be the ones this
    /// frame made.
    fn buffers(&self) -> Option<ImpostorSourceBuffers>;
}

/// The offers, in the order they were made, each under its name.
type ImpostorOffers = Vec<(&'static str, Arc<dyn ImpostorInstanceSource>)>;

/// The graph's offers of impostor instance sources: owners offer, the
/// impostor drawer reads. Clones share them.
#[derive(Clone, Default)]
pub struct ImpostorSources(Arc<Mutex<ImpostorOffers>>, Arc<AtomicU32>);

impl ImpostorSources {
    /// Offers `source` under `name`, replacing the offer of that name (a
    /// graph rebuilt offers again).
    pub fn offer(&self, name: &'static str, source: Arc<dyn ImpostorInstanceSource>) {
        let mut offers = self.0.lock().unwrap_or_else(|p| p.into_inner());
        match offers.iter_mut().find(|(offered, _)| *offered == name) {
            Some(held) => held.1 = source,
            None => offers.push((name, source)),
        }
    }

    /// The offered sources, in the order they were first offered.
    pub fn sources(&self) -> Vec<Arc<dyn ImpostorInstanceSource>> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|(_, source)| Arc::clone(source))
            .collect()
    }

    /// The distance in metres past which a source may ask for the far rectangle instead of the box
    /// (`f32` bits; 0: boxes everywhere). Set by the drawer's owner from its setting, read by the
    /// sources that cut their draws by distance.
    pub fn far_quad_distance(&self) -> f32 {
        f32::from_bits(self.1.load(Ordering::Relaxed))
    }

    /// Sets [`Self::far_quad_distance`].
    pub fn set_far_quad_distance(&self, metres: f32) {
        self.1.store(metres.max(0.0).to_bits(), Ordering::Relaxed);
    }

    /// Whether anything is offered.
    pub fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).is_empty()
    }
}

/// A resident atlas as `impostor_ready` lists it: the key of the mesh it was
/// baked from (low word first) and the slot a renderer binds it at.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpostorReadyRow {
    pub key: [u32; 4],
    pub slot: u32,
    pub _pad: [u32; 3],
}

/// Bytes of an [`ImpostorReadyRow`].
pub const IMPOSTOR_READY_ROW_BYTES: u64 = 32;

const _: () = assert!(std::mem::size_of::<ImpostorReadyRow>() as u64 == IMPOSTOR_READY_ROW_BYTES);

/// The resident atlases, sorted ascending by key ([`ImpostorReadyRow`]), published by the
/// meshes' host.
pub const IMPOSTOR_READY: helio_core::BufferContract<ImpostorReadyRow> =
    helio_core::BufferContract::new("impostor_ready");

/// `ImpostorReady` and `content_less` (`//!use mesh_impostor_ready`): the row
/// and its order, for a reader that finds an atlas's slot from a key.
pub const IMPOSTOR_READY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_impostor_ready", "shaders/impostor_ready.wgsl");

impl ImpostorReadyRow {
    /// Past the last atlas: sorts last and matches nothing.
    pub const PADDING: Self = Self {
        key: [u32::MAX; 4],
        slot: 0,
        _pad: [0; 3],
    };

    /// The row of the atlas of `key` at `slot`.
    pub fn new(key: u128, slot: u32) -> Self {
        Self {
            key: [
                key as u32,
                (key >> 32) as u32,
                (key >> 64) as u32,
                (key >> 96) as u32,
            ],
            slot,
            _pad: [0; 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_holds_its_key_low_word_first() {
        let row = ImpostorReadyRow::new(0x0000_0004_0000_0003_0000_0002_0000_0001, 9);
        assert_eq!(row.key, [1, 2, 3, 4]);
        assert_eq!(row.slot, 9);
    }

    struct Nothing;
    impl ImpostorInstanceSource for Nothing {
        fn buffers(&self) -> Option<ImpostorSourceBuffers> {
            None
        }
    }

    #[test]
    fn an_offer_of_a_name_replaces_the_one_before_it() {
        let sources = ImpostorSources::default();
        assert!(sources.is_empty());
        sources.offer("a", Arc::new(Nothing));
        sources.offer("b", Arc::new(Nothing));
        let first = Arc::new(Nothing);
        sources.offer("a", first);
        assert_eq!(sources.sources().len(), 2);
    }
}
