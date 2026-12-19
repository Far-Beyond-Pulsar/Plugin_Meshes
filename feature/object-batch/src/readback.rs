//! Small, bounded, async CPU readback of the GPU-computed range tables and
//! draw/shadow counts.
//!
//! Draw passes pick a pipeline per `(material_class, graph_hash)`, so the
//! CPU has to know which material keys exist. This table tells
//! `helio-pass-occlusion-cull` which keys to give a draw segment (see
//! `helio_mesh_api::DrawSegments`); the draws themselves use the GPU's
//! current tables, so the range `start`/`count` read back here are never used
//! as draw offsets. Every OTHER byte this pipeline produces
//! (`instances`/`aabbs`/`draw_calls`/the shadow-partitioned indirect lists)
//! is read by later passes entirely on the GPU with zero CPU involvement --
//! only this one small, already-bounded table (`#ranges <= #groups <=
//! #objects`, and a real scene's distinct material combinations stay far
//! below even that) and the counts reach the CPU, through an async,
//! non-blocking `map_async`, read whenever its callback has actually fired
//! (never stalling the frame to wait for it). The copy made in frame N's
//! `prepare()` holds frame N-1's results and is harvested in frame N+1's, so
//! the CPU's view trails the GPU by two frames or more.
//!
//! The counts don't size the main view's culling: the frustum and occlusion
//! culls dispatch one workgroup per live group from a size the GPU writes the
//! same frame (`ObjectBatchFrameData::group_dispatch`), and draws read the GPU
//! count; the shadow and portal passes read the GPU counts too. The read-back
//! counts remain for what has no GPU count or is a CPU decision: Hi-Z warm-up,
//! the shadow pass's static-layer cache invalidation
//! (`shadow_static_generation`), and draws on devices without
//! `MULTI_DRAW_INDIRECT_COUNT`.
//!
//! This is emphatically NOT a readback of per-instance data: `instances`/
//! `aabbs` (the only per-object-sized buffers) never touch the CPU.
//!
//! The staging copies are sized to the number of ranges actually observed
//! (at least one per distinct `(material_class, graph_hash)` pipeline; the
//! sort can split a key into several ranges), not to the object capacity, so
//! the per-frame copy and map cost does not grow with scene size. A harvested
//! generation whose range count exceeds its staging capacity is discarded
//! (the previous tables stay current), the staging grows, and the copy is
//! *owed*: taken again on the next call whether or not the batch runs again.
//! A copy lost any other way (a failed map, staging rebuilt under a map in
//! flight) is owed the same way, and so is the copy of every run that
//! rebuilt the tables: whatever the next frame does (the same run again, a
//! placements run, nothing), it copies them. A truncated table is never
//! published, and a copy older than the published one never replaces it.
//!
//! A rebuilt graph's batch takes over the published tables of the one it
//! replaces ([`RangeReadback::inherit`]), so its first frames draw every key
//! the scene had.
//!
//! The draw segments are built from these tables, and the GPU skips the
//! draws of a key that has no segment, so tables that stop catching up hide
//! materials. That is logged as an error ([`STALE_TABLES_ERROR_CALLS`]).
//!
//! # Ordering (why this is correct, not racy)
//!
//! [`RangeReadback::poll_and_kick_off`] is called from `ObjectBatchPass::
//! prepare()`, which the render graph runs BEFORE this same pass's
//! `execute()` each frame (the same ordering every other pass's `prepare()`-
//! side uniform upload already relies on). So at the moment this runs for
//! frame N, `scratch`'s buffers still hold whatever the last run before it
//! wrote -- copying them now is copying valid, complete data, and it is
//! submitted (hence GPU-ordered) strictly before frame N's own `execute()`
//! dispatch overwrites them. Frame N's own run is not in them yet: it is
//! noted after this call ([`RangeReadback::run_recorded`]) and copied by the
//! next one. A new batch, or one whose scratch buffers were just replaced,
//! has no run to copy.

use std::sync::{Arc, Mutex};

use super::{RangeTuple, ScratchBuffers};

type MapResult = Result<(), wgpu::BufferAsyncError>;
/// `map_async`'s callback can fire from a driver/polling thread, so its
/// slot needs `Send + Sync` -- an `mpsc::Receiver` isn't `Sync` (and
/// `ObjectBatchPass` must be, to be stored as a graph pass), so each
/// pending map is a shared slot the callback fills and `try_recv`-style
/// polling below drains with a non-blocking `lock()` + `take()`.
type MapSlot = Arc<Mutex<Option<MapResult>>>;

fn new_map_slot() -> MapSlot {
    Arc::new(Mutex::new(None))
}

fn try_recv(slot: &MapSlot) -> Option<MapResult> {
    slot.lock().expect("map slot mutex poisoned").take()
}

/// One staging "generation": a copy of last-known counts + range tables,
/// with up to four independent `map_async` calls in flight (or already
/// resolved) against it.
struct Generation {
    counts_staging: wgpu::Buffer,
    opaque_staging: wgpu::Buffer,
    transparent_staging: wgpu::Buffer,
    forward_staging: wgpu::Buffer,
    pending: Option<PendingMaps>,
}

struct PendingMaps {
    /// Which copy this is ([`RangeReadback::copies`] when it was taken).
    copy: u64,
    counts_slot: MapSlot,
    opaque_slot: MapSlot,
    transparent_slot: MapSlot,
    forward_slot: MapSlot,
    counts_ready: bool,
    opaque_ready: bool,
    transparent_ready: bool,
    forward_ready: bool,
}

impl PendingMaps {
    fn all_ready(&self) -> bool {
        self.counts_ready && self.opaque_ready && self.transparent_ready && self.forward_ready
    }
}

impl Generation {
    fn new(device: &wgpu::Device, range_capacity: u32) -> Self {
        let range_bytes = (range_capacity.max(1) as u64) * super::RANGE_BYTES;
        let make = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            // [group_count, bucket_opaque, bucket_transparent, bucket_forward, shadow_static, shadow_movable, instance_count, shadow_transmissive] -- 8 u32s.
            counts_staging: make("ObjBatch Counts Staging", 10 * 4),
            opaque_staging: make("ObjBatch Opaque Staging", range_bytes),
            transparent_staging: make("ObjBatch Transparent Staging", range_bytes),
            forward_staging: make("ObjBatch Forward Staging", range_bytes),
            pending: None,
        }
    }

    fn range_capacity_bytes(&self) -> u64 {
        self.opaque_staging.size()
    }

    fn range_capacity(&self) -> u32 {
        (self.range_capacity_bytes() / super::RANGE_BYTES) as u32
    }
}

const GENERATIONS: usize = 2;
/// Initial per-table staging size in ranges. Real scenes have a few distinct
/// pipelines; staging grows to the next power of two when exceeded.
const MIN_RANGE_CAPACITY: u32 = 64;
/// Calls (frames) the published tables may trail a newer copy before that is
/// reported as an error. The CPU's view normally trails by two or three
/// frames; while it trails, draws of a material key it has not seen yet are
/// skipped (`helio_mesh_api::DrawSegments`), so a readback that stops
/// catching up would make materials vanish without a word.
const STALE_TABLES_ERROR_CALLS: u64 = 120;

pub struct RangeReadback {
    gens: Vec<Generation>,
    next: usize,
    /// Ranges per table each staging generation can hold.
    range_capacity: u32,
    /// Copies taken so far; each pending generation knows which it holds.
    copies: u64,
    /// The copy the published tables came from: an older copy resolving
    /// later never replaces them.
    published: u64,
    /// The scratch buffers hold tables no copy has: a run rebuilt them since
    /// the last one, or a copy was dropped before it was published (its
    /// tables did not fit the staging, its map failed, or its staging was
    /// rebuilt). The next call copies, whether or not the batch runs again:
    /// nothing else would ever copy them.
    owed: bool,
    /// Calls so far, and the call that last published tables.
    calls: u64,
    last_publish: u64,
    /// Whether the current stretch of stale tables was reported.
    stale_reported: bool,

    opaque: Vec<RangeTuple>,
    transparent: Vec<RangeTuple>,
    forward: Vec<RangeTuple>,
    draw_count: u32,
    shadow_static: u32,
    shadow_movable: u32,
    shadow_transmissive: u32,
    shadow_membership_fingerprint: (u32, u32),
    instance_count: u32,
    /// Bumped whenever a freshly-harvested generation's static caster (its
    /// row and the geometry it draws, `shadow_caster_identity`)
    /// membership fingerprint changes. Counts alone are insufficient: a
    /// same-frame static/movable swap can preserve counts while changing the
    /// cached shadow atlas contents.
    shadow_static_generation: u64,
}

impl RangeReadback {
    pub fn new() -> Self {
        Self {
            gens: Vec::new(),
            next: 0,
            range_capacity: MIN_RANGE_CAPACITY,
            copies: 0,
            published: 0,
            owed: false,
            calls: 0,
            last_publish: 0,
            stale_reported: false,
            opaque: Vec::new(),
            transparent: Vec::new(),
            forward: Vec::new(),
            draw_count: 0,
            shadow_static: 0,
            shadow_movable: 0,
            shadow_transmissive: 0,
            shadow_membership_fingerprint: (0, 0),
            instance_count: 0,
            shadow_static_generation: 0,
        }
    }

    pub fn opaque(&self) -> &[RangeTuple] {
        &self.opaque
    }
    pub fn transparent(&self) -> &[RangeTuple] {
        &self.transparent
    }
    pub fn forward(&self) -> &[RangeTuple] {
        &self.forward
    }
    pub fn counts(&self) -> (u32, u32, u32) {
        (self.draw_count, self.shadow_static, self.shadow_movable)
    }
    /// Static transparent-only shadow casters (the transmittance layer).
    pub fn shadow_transmissive(&self) -> u32 {
        self.shadow_transmissive
    }
    /// Live instance count -- same value as `instances_buffer()`'s valid
    /// prefix length.
    pub fn instance_count(&self) -> u32 {
        self.instance_count
    }
    /// See [`Self::shadow_static_generation`]'s field doc.
    pub fn shadow_static_generation(&self) -> u64 {
        self.shadow_static_generation
    }

    /// The batch records, after this frame's [`Self::poll_and_kick_off`], a
    /// run that rebuilds the tables: they are in the scratch buffers once it
    /// executed, so a later call copies them.
    pub fn run_recorded(&mut self) {
        self.owed = true;
    }

    /// Whether the published tables are behind the last run.
    pub fn trailing(&self) -> bool {
        self.owed || self.copies > self.published
    }

    /// The scratch buffers were replaced: they hold no run to copy.
    pub fn scratch_replaced(&mut self) {
        self.owed = false;
    }

    /// Takes over what `previous` (the batch of a replaced graph, over the
    /// same scene) published, so the draws know the scene's material keys
    /// before this one's first copy lands.
    pub fn inherit(&mut self, previous: &mut Self) {
        std::mem::swap(&mut self.opaque, &mut previous.opaque);
        std::mem::swap(&mut self.transparent, &mut previous.transparent);
        std::mem::swap(&mut self.forward, &mut previous.forward);
        self.range_capacity = previous.range_capacity;
        self.draw_count = previous.draw_count;
        self.shadow_static = previous.shadow_static;
        self.shadow_movable = previous.shadow_movable;
        self.shadow_transmissive = previous.shadow_transmissive;
        self.shadow_membership_fingerprint = previous.shadow_membership_fingerprint;
        self.instance_count = previous.instance_count;
        self.shadow_static_generation = previous.shadow_static_generation;
    }

    /// Publishes the copies that landed and takes the one owed. Called before
    /// the frame's run executes; see this module's doc for the ordering.
    /// Never blocks.
    pub fn poll_and_kick_off(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scratch: &ScratchBuffers,
        poll_device: bool,
    ) {
        self.calls += 1;
        // A shared device is maintained by every `Queue::submit` (see
        // `PrepareContext::owns_device`), which delivers the map callbacks.
        if poll_device {
            device.poll(wgpu::PollType::Poll).ok();
        }

        // 1. Advance every generation's pending maps and harvest the ones
        // fully resolved, oldest copy first.
        let mut order: Vec<usize> = (0..self.gens.len()).collect();
        order.sort_by_key(|&index| self.gens[index].pending.as_ref().map_or(0, |p| p.copy));
        for index in order {
            let gen = &mut self.gens[index];
            let Some(pending) = gen.pending.as_mut() else {
                continue;
            };
            let mut failed = false;
            for (ready, slot) in [
                (&mut pending.counts_ready, &pending.counts_slot),
                (&mut pending.opaque_ready, &pending.opaque_slot),
                (&mut pending.transparent_ready, &pending.transparent_slot),
                (&mut pending.forward_ready, &pending.forward_slot),
            ] {
                if !*ready {
                    match try_recv(slot) {
                        Some(Ok(())) => *ready = true,
                        Some(Err(error)) => {
                            log::warn!(
                                "object batch: mapping the material range readback failed \
                                 ({error}); copying the tables again"
                            );
                            failed = true;
                        }
                        None => {}
                    }
                }
            }
            if failed {
                // Some of its buffers may be mapped and some not: a fresh
                // generation instead of unmapping piecemeal.
                *gen = Generation::new(device, self.range_capacity);
                self.owed = true;
                continue;
            }
            if !pending.all_ready() {
                continue;
            }
            let copy = pending.copy;
            let needed = required_range_capacity(gen);
            if std::env::var("PROBE_SEGMENTS").is_ok() {
                eprintln!(
                    "PROBE harvest copy={copy} needed={needed} cap={} published={}",
                    gen.range_capacity(),
                    self.published
                );
            }
            if needed > gen.range_capacity() {
                // Truncated tables: keep the previous ones, grow the staging
                // and copy again, whether or not the batch runs again (a
                // scene that stopped changing would otherwise keep tables
                // that lack its newest material keys, and their draws).
                self.range_capacity = self
                    .range_capacity
                    .max(needed.checked_next_power_of_two().unwrap_or(needed));
                log::debug!(
                    "object batch: {needed} material ranges outgrew the readback's \
                     {} slots; growing to {} and copying again",
                    gen.range_capacity(),
                    self.range_capacity
                );
                self.owed = true;
            } else if copy > self.published {
                self.published = copy;
                self.last_publish = self.calls;
                let prev_shadow_membership = self.shadow_membership_fingerprint;
                read_generation_into(
                    gen,
                    &mut self.opaque,
                    &mut self.transparent,
                    &mut self.forward,
                    &mut self.draw_count,
                    &mut self.shadow_static,
                    &mut self.shadow_movable,
                    &mut self.shadow_transmissive,
                    &mut self.shadow_membership_fingerprint,
                    &mut self.instance_count,
                );
                if self.shadow_membership_fingerprint != prev_shadow_membership {
                    self.shadow_static_generation = self.shadow_static_generation.wrapping_add(1);
                }
            }
            gen.counts_staging.unmap();
            gen.opaque_staging.unmap();
            gen.transparent_staging.unmap();
            gen.forward_staging.unmap();
            gen.pending = None;
        }

        let _ = self.report_stale_tables();

        // (Re)build the generations at the current range capacity after
        // harvesting, so a copy taken below already fits what the last
        // harvest found. Maps in flight against the old buffers are never
        // read, so a copy they held is owed again.
        if self.gens.len() < GENERATIONS
            || self
                .gens
                .iter()
                .any(|gen| gen.range_capacity() != self.range_capacity)
        {
            self.owed |= self.gens.iter().any(|gen| gen.pending.is_some());
            self.gens = (0..GENERATIONS)
                .map(|_| Generation::new(device, self.range_capacity))
                .collect();
            self.next = 0;
        }

        // 2. Queue a fresh copy+map into the next free generation, when a copy
        // is owed. With every generation still waiting on its map (the GPU/CPU
        // would have to be more than `GENERATIONS` frames behind) this frame
        // takes no copy rather than stomping on a buffer still being read; it
        // stays owed for the next call.
        if !self.owed {
            return;
        }

        let count = self.gens.len();
        let Some(slot) = (0..count)
            .map(|offset| (self.next + offset) % count)
            .find(|&index| self.gens[index].pending.is_none())
        else {
            return;
        };
        self.next = (slot + 1) % count;
        self.owed = false;
        self.copies += 1;
        let copy = self.copies;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ObjBatch Readback Copy"),
        });
        {
            let gen = &self.gens[slot];
            encoder.copy_buffer_to_buffer(&scratch.group_count, 0, &gen.counts_staging, 0, 4);
            encoder.copy_buffer_to_buffer(&scratch.range_count, 0, &gen.counts_staging, 4, 12);
            encoder.copy_buffer_to_buffer(&scratch.shadow_counts, 0, &gen.counts_staging, 16, 8);
            // `frame_uniform`'s first u32 is `count` -- the gather's live
            // instance count (see `FrameUniformGpu`'s doc in `src/lib.rs`).
            encoder.copy_buffer_to_buffer(&scratch.frame_uniform, 0, &gen.counts_staging, 24, 4);
            encoder.copy_buffer_to_buffer(&scratch.shadow_counts, 8, &gen.counts_staging, 28, 4);
            encoder.copy_buffer_to_buffer(&scratch.shadow_counts, 12, &gen.counts_staging, 32, 8);
            let range_bytes = gen.range_capacity_bytes();
            encoder.copy_buffer_to_buffer(
                &scratch.opaque_ranges,
                0,
                &gen.opaque_staging,
                0,
                range_bytes.min(scratch.opaque_ranges.size()),
            );
            encoder.copy_buffer_to_buffer(
                &scratch.transparent_ranges,
                0,
                &gen.transparent_staging,
                0,
                range_bytes.min(scratch.transparent_ranges.size()),
            );
            encoder.copy_buffer_to_buffer(
                &scratch.forward_ranges,
                0,
                &gen.forward_staging,
                0,
                range_bytes.min(scratch.forward_ranges.size()),
            );
        }
        queue.submit([encoder.finish()]);

        let gen = &mut self.gens[slot];
        let counts_slot = new_map_slot();
        {
            let slot = Arc::clone(&counts_slot);
            gen.counts_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    *slot.lock().expect("map slot mutex poisoned") = Some(r);
                });
        }
        let opaque_slot = new_map_slot();
        {
            let slot = Arc::clone(&opaque_slot);
            gen.opaque_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    *slot.lock().expect("map slot mutex poisoned") = Some(r);
                });
        }
        let transparent_slot = new_map_slot();
        {
            let slot = Arc::clone(&transparent_slot);
            gen.transparent_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    *slot.lock().expect("map slot mutex poisoned") = Some(r);
                });
        }
        let forward_slot = new_map_slot();
        {
            let slot = Arc::clone(&forward_slot);
            gen.forward_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    *slot.lock().expect("map slot mutex poisoned") = Some(r);
                });
        }

        gen.pending = Some(PendingMaps {
            copy,
            counts_slot,
            opaque_slot,
            transparent_slot,
            forward_slot,
            counts_ready: false,
            opaque_ready: false,
            transparent_ready: false,
            forward_ready: false,
        });
    }
}

impl RangeReadback {
    /// Reports, once per stretch, tables that trail a newer copy (or an
    /// owed one) for [`STALE_TABLES_ERROR_CALLS`] calls. Returns whether
    /// it reported this call.
    fn report_stale_tables(&mut self) -> bool {
        let stale = self.owed || self.copies > self.published;
        if !stale {
            self.last_publish = self.calls;
            self.stale_reported = false;
            return false;
        }
        let behind = self.calls - self.last_publish;
        if behind <= STALE_TABLES_ERROR_CALLS || self.stale_reported {
            return false;
        }
        self.stale_reported = true;
        log::error!(
            "object batch: the material range readback has not caught up for {behind} \
             frames (copy {} of {}, copy owed: {}); draws of material keys added since \
             are skipped until it does",
            self.published,
            self.copies,
            self.owed
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_that_stop_catching_up_are_reported_once() {
        let mut readback = RangeReadback::new();
        // A copy taken and never published, call after call.
        readback.copies = 1;
        let mut reports = 0;
        for _ in 0..3 * STALE_TABLES_ERROR_CALLS {
            readback.calls += 1;
            reports += usize::from(readback.report_stale_tables());
        }
        assert_eq!(reports, 1, "a stretch of stale tables is reported once");

        // Published: caught up, nothing to report; the next stretch reports again.
        readback.published = 1;
        readback.calls += 1;
        assert!(!readback.report_stale_tables());
        readback.owed = true;
        let mut reports = 0;
        for _ in 0..2 * STALE_TABLES_ERROR_CALLS {
            readback.calls += 1;
            reports += usize::from(readback.report_stale_tables());
        }
        assert_eq!(reports, 1);
    }

    #[test]
    fn the_usual_readback_latency_is_not_reported() {
        let mut readback = RangeReadback::new();
        // A batch running every frame: each copy published three calls later.
        for call in 1..=10 * STALE_TABLES_ERROR_CALLS {
            readback.calls = call;
            readback.copies = call;
            if call > 3 {
                readback.published = call - 3;
                readback.last_publish = call;
            }
            assert!(!readback.report_stale_tables());
        }
    }
}

/// Largest of the three range counts in a resolved generation's counts.
fn required_range_capacity(gen: &Generation) -> u32 {
    let view = gen
        .counts_staging
        .slice(..)
        .get_mapped_range()
        .expect("counts staging buffer was mapped (map_async already resolved Ok)");
    let counts: &[u32] = bytemuck::cast_slice(&view);
    counts[1].max(counts[2]).max(counts[3])
}

fn read_generation_into(
    gen: &Generation,
    opaque: &mut Vec<RangeTuple>,
    transparent: &mut Vec<RangeTuple>,
    forward: &mut Vec<RangeTuple>,
    draw_count: &mut u32,
    shadow_static: &mut u32,
    shadow_movable: &mut u32,
    shadow_transmissive: &mut u32,
    shadow_membership_fingerprint: &mut (u32, u32),
    instance_count: &mut u32,
) {
    let counts_view = gen
        .counts_staging
        .slice(..)
        .get_mapped_range()
        .expect("counts staging buffer was mapped (map_async already resolved Ok)");
    let counts: &[u32] = bytemuck::cast_slice(&counts_view);
    let group_count = counts[0];
    let n_opaque = counts[1];
    let n_transparent = counts[2];
    let n_forward = counts[3];
    let n_shadow_static = counts[4];
    let n_shadow_movable = counts[5];
    let live_instance_count = counts[6];
    let n_shadow_transmissive = counts[7];
    *shadow_membership_fingerprint = (counts[8], counts[9]);
    drop(counts_view);

    *draw_count = group_count;
    *shadow_static = n_shadow_static;
    *shadow_movable = n_shadow_movable;
    *shadow_transmissive = n_shadow_transmissive;
    *instance_count = live_instance_count;

    *opaque = read_ranges(&gen.opaque_staging, n_opaque);
    *transparent = read_ranges(&gen.transparent_staging, n_transparent);
    *forward = read_ranges(&gen.forward_staging, n_forward);
}

fn read_ranges(staging: &wgpu::Buffer, count: u32) -> Vec<RangeTuple> {
    let view = staging
        .slice(..)
        .get_mapped_range()
        .expect("range staging buffer was mapped (map_async already resolved Ok)");
    let words: &[u32] = bytemuck::cast_slice(&view);
    // GpuRangeOut: {material_class, graph_hash_lo, graph_hash_hi, start, count} -- 5 u32s.
    let n = (count as usize).min(words.len() / 5);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * 5;
        let class = words[base];
        let hash_lo = words[base + 1] as u64;
        let hash_hi = words[base + 2] as u64;
        let start = words[base + 3];
        let cnt = words[base + 4];
        out.push((class, (hash_hi << 32) | hash_lo, start, cnt));
    }
    drop(view);
    out
}
