//! A bake without a graph: a device, the baker driven batch by batch, and
//! material rows of the test's own.

// Each target that shares this module uses part of it.
#![allow(dead_code)]

use std::sync::Arc;

use helio_impostor_bake::{BakeOptions, Mesh};
use helio_impostor_format::Impostor;
use helio_mats::{MaterialRow, MaterialStandIn, SharedTemplateRegistry};
use helio_pass_impostor::{BakeBatch, BakeJob, BakeSlot, Baker, ImpostorRuntime};
use wgpu::util::DeviceExt;

/// Says that a test did not run. Written to stderr itself, not with
/// `eprintln!`: the harness keeps that back for a test that passes, so a run
/// without a GPU would read as all passed.
pub fn skipped(why: &str) {
    use std::io::Write as _;
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("a test");
    let _ = writeln!(std::io::stderr(), "SKIPPED, not verified: {test}: {why}");
}

pub fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let device = request_device();
    if device.is_none() {
        skipped("no GPU adapter");
    }
    device
}

fn request_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let features =
        helio::required_wgpu_features(adapter.features() - wgpu::Features::EXPERIMENTAL_RAY_QUERY);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        experimental_features: helio::required_experimental_features(features),
        ..Default::default()
    }))
    .ok()
}

/// A material of the test: its colour, and whether it has a surface at all
/// (an alpha-tested row with no alpha is a hole everywhere).
#[derive(Clone, Copy)]
pub struct Paint {
    pub colour: [f32; 3],
    pub hole: bool,
}

fn row(paint: Paint) -> MaterialRow {
    let [r, g, b] = paint.colour;
    let mut row = MaterialRow::new([r, g, b, 1.0], 0.7, 0.0, [0.0; 3], 0.0);
    row.flags = helio_mats::FLAG_DOUBLE_SIDED;
    if paint.hole {
        row.base_color[3] = 0.0;
        row.flags |= helio_mats::FLAG_ALPHA_TEST;
    }
    row
}

/// Bakes `mesh` with a material a slot, as the pass would.
pub fn bake(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &Mesh,
    paints: &[Paint],
    options: &BakeOptions,
) -> Impostor {
    let rows: Vec<MaterialRow> = paints.iter().map(|&p| row(p)).collect();
    bake_rows(device, queue, mesh, &rows, options)
}

/// Bakes `mesh` with a material row a slot.
pub fn bake_rows(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &Mesh,
    rows: &[MaterialRow],
    options: &BakeOptions,
) -> Impostor {
    bake_templated(device, queue, mesh, rows, options, None)
}

/// [`bake_rows`] with the material classes' templates of `templates`.
pub fn bake_templated(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &Mesh,
    rows: &[MaterialRow],
    options: &BakeOptions,
    templates: Option<SharedTemplateRegistry>,
) -> Impostor {
    let solid: Vec<bool> = rows
        .iter()
        .map(|row| row.flags & helio_mats::FLAG_ALPHA_TEST == 0)
        .collect();
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("test materials"),
        contents: bytemuck::cast_slice(rows),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let textures = MaterialStandIn::new(device, queue);
    let job = Arc::new(BakeJob::new(mesh, options).expect("a job"));
    let slots: Arc<[BakeSlot]> = solid
        .iter()
        .enumerate()
        .map(|(row, &solid)| BakeSlot {
            row: row as u32,
            program: 0,
            two_sided: true,
            solid,
        })
        .collect();
    let runtime = ImpostorRuntime::default();
    let _session = runtime.bake_session();
    let mut baker = Baker::new(templates);
    let mut pending = Vec::new();
    let mut first = 0;
    while (first as usize) < job.plan.texels() {
        let batch = BakeBatch::new(job.clone(), slots.clone(), Default::default(), first);
        first += batch.texel_count;
        pending.push((batch.clone(), runtime.evaluate(batch)));
    }
    let mut sheet = job.plan.sheet();
    for _ in 0..10_000 {
        if pending.is_empty() {
            return job.plan.finish(sheet);
        }
        baker.prepare(
            device,
            queue,
            |buffer, offset, bytes| queue.write_buffer(buffer, offset, bytes),
            &runtime,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        if baker.staged() {
            let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
            baker.record(device, &mut cmds, (&rows, textures.textures()));
        }
        queue.submit([encoder.finish()]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device");
        pending.retain_mut(|(batch, answer)| match answer.try_recv() {
            Err(std::sync::mpsc::TryRecvError::Empty) => true,
            Err(error) => panic!("a batch was dropped: {error}"),
            Ok(result) => {
                let result = result.expect("a batch");
                if result.unfinished > 0 && batch.layers < helio_pass_impostor::MAX_LAYERS {
                    batch.layers = (batch.layers * 2).min(helio_pass_impostor::MAX_LAYERS);
                    *answer = runtime.evaluate(batch.clone());
                    return true;
                }
                let at = batch.first_texel as usize;
                job.plan.place(&mut sheet, at, &result.texels);
                false
            }
        });
    }
    panic!("the bake did not finish: {} batches left", pending.len());
}
