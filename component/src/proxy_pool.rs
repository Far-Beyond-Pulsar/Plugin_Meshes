//! The frame's proxy pool as the ray scene holds it (`helio_mesh_api::RAY_PROXY_VERTICES`,
//! `RAY_PROXY_INDICES`): the vertices and words of what it traces that is no mesh's geometry. There is one
//! pair of buffers a frame, so everything that needs it takes ranges of this one pool: the plants' corners and
//! pictures ([`crate::plant_scene`]) and the stand-ins' bricks ([`crate::ray_standins`]).

use helio_mesh_api::RAY_PROXY_VERTEX_BYTES;
use helio_vg_stream::ranges::{Range, RangeAlloc};

/// A proxy pool vertex: a position, then a UV.
pub(crate) type Vertex = [f32; 5];
const _: () = assert!(std::mem::size_of::<Vertex>() as u64 == RAY_PROXY_VERTEX_BYTES);

/// Bytes of a word: an index, or a texel's.
const WORD: u64 = 4;

/// A growable buffer and what of it is taken.
pub(crate) struct Buffer {
    pub(crate) buffer: wgpu::Buffer,
    taken: RangeAlloc,
    unit: u64,
    /// The largest a binding of it may be on this device.
    most: u64,
    label: &'static str,
}

impl Buffer {
    fn new(device: &wgpu::Device, label: &'static str, unit: u64) -> Self {
        let limits = device.limits();
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let taken = RangeAlloc::new(1 << 12);
        let buffer = Self::make(device, label, u64::from(taken.capacity()) * unit);
        Self {
            buffer,
            taken,
            unit,
            most: most / unit * unit,
            label,
        }
    }

    fn make(device: &wgpu::Device, label: &'static str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::BLAS_INPUT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Room for `data`, written; none past what the device can bind.
    pub(crate) fn put(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
    ) -> Option<Range> {
        let range = self.taken.alloc((data.len() as u64 / self.unit) as u32);
        if u64::from(range.end()) * self.unit > self.most {
            self.taken.free(range);
            return None;
        }
        let size = (u64::from(self.taken.capacity()) * self.unit).min(self.most);
        if size > self.buffer.size() {
            // Submitted now, so what is written next into the new buffer comes after the copy.
            let grown = Self::make(device, self.label, size);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(self.label),
            });
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &grown, 0, self.buffer.size());
            queue.submit([encoder.finish()]);
            self.buffer = grown;
        }
        queue.write_buffer(&self.buffer, u64::from(range.start) * self.unit, data);
        Some(range)
    }

    pub(crate) fn free(&mut self, range: Range) {
        self.taken.free(range);
    }

    /// Bytes of `range`.
    pub(crate) fn bytes(&self, range: &Range) -> u64 {
        u64::from(range.len) * self.unit
    }
}

/// The pool's vertices and words.
pub(crate) struct ProxyBuffers {
    pub(crate) vertices: Buffer,
    pub(crate) words: Buffer,
}

/// The pool: no buffer before its first use.
#[derive(Default)]
pub(crate) struct ProxyPool(Option<ProxyBuffers>);

impl ProxyPool {
    pub(crate) fn open(&mut self, device: &wgpu::Device) -> &mut ProxyBuffers {
        self.0.get_or_insert_with(|| ProxyBuffers {
            vertices: Buffer::new(device, "World RT proxy vertices", RAY_PROXY_VERTEX_BYTES),
            words: Buffer::new(device, "World RT proxy words", WORD),
        })
    }

    /// The buffers, once anything used them.
    pub(crate) fn buffers(&self) -> Option<&ProxyBuffers> {
        self.0.as_ref()
    }

    pub(crate) fn buffers_mut(&mut self) -> Option<&mut ProxyBuffers> {
        self.0.as_mut()
    }
}
