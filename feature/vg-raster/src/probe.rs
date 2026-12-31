//! Debug read-back of what a run's raster draws: set `VG_RASTER_PROBE` to a part of the run's
//! raster pass name (`Foliage` for `VgRasterEarlyFoliage`). Off unless set. About every 120
//! frames, after the late phase, it copies the bin ranges and draw arguments, every bin's visible
//! cluster rows (up to `VISIBLE_ROWS` a bin) and the instance rows, and logs once mapped: per asset,
//! the instances that name it and the visible clusters it has in each bin, with its quantisation
//! extent. An asset with instances and no visible clusters is lost before the raster (cull); one
//! with visible clusters that does not show is lost in the raster.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use helio_pass_vg_cull::{state, BIN_COUNT};

const VISIBLE_ROWS: u64 = 131_072;
const INSTANCE_ROWS: u64 = 65_536;
const STATE_WORDS: u64 = (state::ARGS + 2 * state::ARGS_PHASE_WORDS) as u64 - state::RANGES as u64;

struct Pending {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    // Mapping was asked for (after the frame carrying the copies was submitted).
    mapping: bool,
    cap: u32,
    run: &'static str,
    rows_per_bin: u64,
    instance_bytes: u64,
    quant_bytes: u64,
    // Prefixes of the composed object rows and the part table (header row first), and the
    // table's whole size.
    objects_bytes: u64,
    parts_bytes: u64,
    parts_size: u64,
}

static PENDING: Mutex<Option<Pending>> = Mutex::new(None);
static FRAME: Mutex<u64> = Mutex::new(0);

/// Whether `run` (its raster pass name) is probed.
pub fn enabled(run: &str) -> bool {
    std::env::var("VG_RASTER_PROBE").is_ok_and(|want| !want.is_empty() && run.contains(&want))
}

/// Logs a finished read-back and, every 120 calls, records the next one after `rec`'s raster.
#[expect(clippy::too_many_arguments)]
pub fn record(
    device: &wgpu::Device,
    rec: &mut helio_core::CommandRecorder<'_>,
    run: &'static str,
    state_buffer: &wgpu::Buffer,
    visible: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    composed: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    asset_quant: &wgpu::Buffer,
    cap: u32,
) {
    let mut pending = PENDING.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(p) = pending.as_mut() {
        if !p.mapping {
            // The copies were submitted with an earlier frame: map now (a buffer pending a map
            // cannot be used by a submission).
            p.mapping = true;
            let flag = Arc::clone(&p.ready);
            p.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    flag.store(result.is_ok(), Ordering::Release)
                });
            return;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        if !p.ready.load(Ordering::Acquire) {
            return;
        }
        let p = pending.take().expect("checked");
        report(&p);
    }
    let mut frame = FRAME.lock().unwrap_or_else(|p| p.into_inner());
    *frame += 1;
    if !(*frame).is_multiple_of(120) {
        return;
    }
    let state_bytes = STATE_WORDS * 4;
    let rows_per_bin = VISIBLE_ROWS.min(u64::from(cap));
    let rows_bytes = u64::from(BIN_COUNT) * rows_per_bin * 8;
    let instance_bytes = (INSTANCE_ROWS * 16).min(instances.size() / 16 * 16);
    let quant_bytes = (1024 * 16).min(asset_quant.size() / 16 * 16);
    let objects_bytes = composed.map_or(0, |(o, _)| (16_384 * 240).min(o.size() / 240 * 240));
    let parts_bytes = composed.map_or(0, |(_, t)| (262_144 * 48).min(t.size() / 48 * 48));
    let parts_size = composed.map_or(0, |(_, t)| t.size());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("VG Raster Probe"),
        size: state_bytes + rows_bytes + instance_bytes + quant_bytes + objects_bytes + parts_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    rec.copy_buffer_to_buffer(
        state_buffer,
        u64::from(state::RANGES) * 4,
        &buffer,
        0,
        state_bytes,
    );
    for b in 0..u64::from(BIN_COUNT) {
        let from = b * u64::from(cap) * 8;
        let bytes = (rows_per_bin * 8).min(visible.size().saturating_sub(from));
        if bytes > 0 {
            rec.copy_buffer_to_buffer(
                visible,
                from,
                &buffer,
                state_bytes + b * rows_per_bin * 8,
                bytes,
            );
        }
    }
    let at = state_bytes + rows_bytes;
    rec.copy_buffer_to_buffer(instances, 0, &buffer, at, instance_bytes);
    rec.copy_buffer_to_buffer(asset_quant, 0, &buffer, at + instance_bytes, quant_bytes);
    if let Some((objects, parts)) = composed {
        let at = at + instance_bytes + quant_bytes;
        rec.copy_buffer_to_buffer(objects, 0, &buffer, at, objects_bytes);
        rec.copy_buffer_to_buffer(parts, 0, &buffer, at + objects_bytes, parts_bytes);
    }
    *pending = Some(Pending {
        buffer,
        ready: Arc::new(AtomicBool::new(false)),
        mapping: false,
        cap,
        run,
        rows_per_bin,
        instance_bytes,
        quant_bytes,
        objects_bytes,
        parts_bytes,
        parts_size,
    });
}

fn report(p: &Pending) {
    let Ok(data) = p.buffer.slice(..).get_mapped_range() else {
        log::warn!("{}: probe read-back did not map", p.run);
        return;
    };
    let words: &[u32] = bytemuck::cast_slice(&data);
    let at = |i: u64| words[i as usize];
    let range = |phase: u32, b: u32| {
        (
            at(u64::from(phase * BIN_COUNT * 2 + b * 2)),
            at(u64::from(phase * BIN_COUNT * 2 + b * 2 + 1)),
        )
    };
    let mut line = format!(
        "{}: probe cap {} parts table {} B",
        p.run, p.cap, p.parts_size
    );
    for b in 0..BIN_COUNT {
        let (f0, c0) = range(0, b);
        let (f1, c1) = range(1, b);
        line += &format!(" | bin {b}: early {f0}+{c0} late {f1}+{c1}");
    }
    log::warn!("{line}");
    let rows_base = STATE_WORDS;
    let header_base = rows_base
        + u64::from(BIN_COUNT) * p.rows_per_bin * 2
        + p.instance_bytes / 4
        + p.quant_bytes / 4
        + p.objects_bytes / 4;
    if p.parts_bytes >= 48 {
        let f = |w: u64| f32::from_bits(at(header_base + w));
        log::warn!(
            "{}: probe header tuning pixel_error {} solid_scale {} min_part_px {} max_boost {} min_twig_px {} max_twig_len_px {} max_twig_widen {} frame {} flags {:#x}",
            p.run, f(0), f(1), f(2), f(3), f(4), f(5), f(6), at(header_base + 8), at(header_base + 9)
        );
    }
    let instances_base = rows_base + u64::from(BIN_COUNT) * p.rows_per_bin * 2;
    let instance_rows = p.instance_bytes / 16;
    let quant_base = instances_base + p.instance_bytes / 4;
    // asset -> (instances, flags seen, visible clusters per bin, distinct visible instances)
    #[derive(Default)]
    struct Asset {
        instances: u32,
        flags: std::collections::BTreeSet<u32>,
        bins: [u32; BIN_COUNT as usize],
        seen: std::collections::BTreeSet<u32>,
        first: Option<u32>,
    }
    let mut assets: BTreeMap<u32, Asset> = BTreeMap::new();
    for i in 0..instance_rows {
        let w = instances_base + i * 4;
        let flags = at(w + 1);
        if flags == 0 {
            continue;
        }
        let a = assets.entry(at(w)).or_default();
        a.instances += 1;
        a.flags.insert(flags);
        a.first.get_or_insert(i as u32);
    }
    let mut unreadable = 0u64;
    for b in 0..BIN_COUNT {
        let (f0, c0) = range(0, b);
        let (f1, c1) = range(1, b);
        let end = (u64::from(f0) + u64::from(c0)).max(u64::from(f1) + u64::from(c1));
        let start = u64::from(b) * u64::from(p.cap);
        let n = end.saturating_sub(start).min(p.rows_per_bin);
        for k in 0..n {
            let r = rows_base + (u64::from(b) * p.rows_per_bin + k) * 2;
            let instance = at(r);
            if u64::from(instance) >= instance_rows {
                unreadable += 1;
                continue;
            }
            let asset = at(instances_base + u64::from(instance) * 4);
            let a = assets.entry(asset).or_default();
            a.bins[b as usize] += 1;
            a.seen.insert(instance);
        }
    }
    log::warn!(
        "{}: probe {} visible rows name instances past the {} read",
        p.run,
        unreadable,
        instance_rows
    );
    for (asset, a) in &assets {
        let quant = if u64::from(*asset) < p.quant_bytes / 16 {
            let q = quant_base + u64::from(*asset) * 4;
            let g = |w: u64| f32::from_bits(at(q + w));
            format!("[{:.2} {:.2} {:.2} step {:.6}]", g(0), g(1), g(2), g(3))
        } else {
            "-".to_owned()
        };
        let flags: Vec<String> = a.flags.iter().map(|f| format!("{f:#x}")).collect();
        log::warn!(
            "{}: probe asset {asset} quant {quant} instances {} flags {} visible instances {} clusters per bin {:?}",
            p.run,
            a.instances,
            flags.join(","),
            a.seen.len(),
            a.bins
        );
        if let Some(i) = a.first {
            log_composed(
                p,
                &at,
                quant_base + p.quant_bytes / 4,
                instances_base + u64::from(i) * 4,
                *asset,
            );
        }
    }
    drop(data);
    p.buffer.unmap();
}

/// Logs the composed object row of the instance at word `inst` and the first part rows it names.
fn log_composed(p: &Pending, at: &dyn Fn(u64) -> u32, objects_base: u64, inst: u64, asset: u32) {
    let object = at(inst + 3);
    if u64::from(object) >= p.objects_bytes / 240 {
        log::warn!(
            "{}: probe asset {asset} object {object} past the {} object rows read",
            p.run,
            p.objects_bytes / 240
        );
        return;
    }
    let o = objects_base + u64::from(object) * 60;
    let f = |w: u64| f32::from_bits(at(o + w));
    let len = |c: u64| (f(4 + c * 4).powi(2) + f(5 + c * 4).powi(2) + f(6 + c * 4).powi(2)).sqrt();
    let (parts, rank) = (at(o + 53), at(o + 52));
    let rows = p.parts_size / 48;
    log::warn!(
        "{}: probe asset {asset} instance word {} object {object} mesh {} material {} t [{:.2} {:.2} {:.2}] scale [{:.3} {:.3} {:.3}] parts {parts} rank {rank} (table rows {rows})",
        p.run, inst, at(o), at(o + 2), f(16), f(17), f(18), len(0), len(1), len(2)
    );
    let parts_base = objects_base + p.objects_bytes / 4;
    for k in 0..4u64 {
        let row = u64::from(parts) + 1 + k;
        if (row + 1) * 48 > p.parts_bytes {
            log::warn!(
                "{}: probe asset {asset} part row {row} past the {} rows read",
                p.run,
                p.parts_bytes / 48
            );
            break;
        }
        let q = parts_base + row * 12;
        let g = |w: u64| f32::from_bits(at(q + w));
        log::warn!(
            "{}: probe asset {asset} part {k}: c [{:.3} {:.3} {:.3}] r {:.4} axis [{:.2} {:.2} {:.2}] tube {:.4} piece {} kind {:#x} widen {:.3} plant {:#x}",
            p.run, g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7), at(q + 8), at(q + 9), g(10), at(q + 11)
        );
    }
}
