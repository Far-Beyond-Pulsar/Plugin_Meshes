//! Whether a run that only moved objects mirrored one (or unmirrored it).
//!
//! A mirroring transform draws with the opposite front face, so it is part of
//! a draw's group and its range's raster state, not only of its placement. The
//! scene join cannot tell: the sign comes out of the composed transform, on the
//! GPU. The placement gather compares each row's winding with the one it was
//! last gathered with and raises a flag (`object_batch.wgsl`, `gather_one`);
//! this reads the flag back without blocking, and the pass then sorts and
//! groups again.

use std::sync::{Arc, Mutex};

type MapResult = Result<(), wgpu::BufferAsyncError>;

pub(crate) struct WindingWatch {
    staging: wgpu::Buffer,
    /// The copy in flight, filled by its map callback.
    pending: Option<Arc<Mutex<Option<MapResult>>>>,
    /// A placement run was recorded since the last copy.
    unread: bool,
}

impl WindingWatch {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ObjBatch Winding Flag"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            pending: None,
            unread: false,
        }
    }

    /// This frame records a run that only moves objects.
    pub(crate) fn placements_recorded(&mut self) {
        self.unread = true;
    }

    /// Whether an answer is still to come.
    pub(crate) fn busy(&self) -> bool {
        self.unread || self.pending.is_some()
    }

    /// Harvests the copy in flight and takes the next one from the word at
    /// `offset` of `flag`, after the runs recorded so far were submitted.
    /// Returns whether a winding changed. The GPU flag stays raised until a
    /// full run clears it, so a skipped copy loses nothing.
    pub(crate) fn poll(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        flag: &wgpu::Buffer,
        offset: u64,
    ) -> bool {
        let mut changed = false;
        if let Some(slot) = &self.pending {
            let answer = slot.lock().expect("map slot mutex poisoned").take();
            match answer {
                Some(Ok(())) => {
                    changed = self
                        .staging
                        .slice(..)
                        .get_mapped_range()
                        .is_ok_and(|bytes| bytes.iter().any(|&byte| byte != 0));
                    self.staging.unmap();
                    self.pending = None;
                }
                Some(Err(error)) => {
                    log::warn!("object batch: mapping the winding flag failed ({error})");
                    self.pending = None;
                    self.unread = true;
                }
                None => {}
            }
        }
        if self.unread && self.pending.is_none() {
            self.unread = false;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ObjBatch Winding Copy"),
            });
            encoder.copy_buffer_to_buffer(flag, offset, &self.staging, 0, 4);
            queue.submit([encoder.finish()]);
            let slot = Arc::new(Mutex::new(None));
            let filled = Arc::clone(&slot);
            self.staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    *filled.lock().expect("map slot mutex poisoned") = Some(result);
                });
            self.pending = Some(slot);
        }
        changed
    }
}
