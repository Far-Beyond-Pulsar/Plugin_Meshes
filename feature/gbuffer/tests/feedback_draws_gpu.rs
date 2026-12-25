//! The slices of the culled draws the texture feedback measures: over a cycle
//! every instance is drawn once, and every run costs about the same.

use helio_mats::feedback::FeedbackSlice;
use helio_pass_gbuffer::feedback_draws::{sliced_buffer, SliceProgram};
use wgpu::util::DeviceExt;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = pollster::block_on(
        wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
    )
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

/// `(index_count, instance_count, first_index, base_vertex, first_instance)`.
type Draw = [u32; 5];

fn slice(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    program: &mut SliceProgram,
    draws: &[Draw],
    slice: FeedbackSlice,
) -> Vec<Draw> {
    let records = draws.len() as u32;
    let source = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(draws),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let sliced = sliced_buffer(device, records);
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: sliced.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    program.write(queue, records, slice);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass =
            helio_core::ComputeCmds::from_wgpu(encoder.begin_compute_pass(&Default::default()));
        program.record(device, &mut pass, records, &source, &sliced);
    }
    encoder.copy_buffer_to_buffer(&sliced, 0, &read, 0, sliced.size());
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |mapped| mapped.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
    let mut sliced = bytemuck::pod_collect_to_vec::<u8, Draw>(&bytes);
    sliced.truncate(draws.len());
    sliced
}

#[test]
fn a_cycle_of_slices_draws_every_instance_once_at_an_even_cost() {
    let Some((device, queue)) = device() else {
        eprintln!("no adapter: skipped");
        return;
    };
    let mut program = SliceProgram::new(&device);
    // Single objects, small groups, a crowd, a culled record and one whose
    // count times the share is past 32 bits; the instances packed as the batch
    // packs them.
    let counts = [
        vec![1u32; 200],
        vec![3, 0, 7, 2, 10_007, 5],
        vec![400_000_000],
    ]
    .concat();
    let mut first = 0u32;
    let draws: Vec<Draw> = counts
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            let draw = [36 + i as u32, count, 7 * i as u32, 5, first];
            first += count;
            draw
        })
        .collect();
    for of in [1u32, 2, 3, 4, 16] {
        let mut next: Vec<Vec<(u32, u32)>> = vec![Vec::new(); draws.len()];
        for index in 0..of {
            let sliced = slice(
                &device,
                &queue,
                &mut program,
                &draws,
                FeedbackSlice { index, of },
            );
            let mut singles = 0;
            for (record, (from, to)) in draws.iter().zip(&sliced).enumerate() {
                assert_eq!((from[0], from[2], from[3]), (to[0], to[2], to[3]));
                assert!(
                    to[1] <= from[1].div_ceil(of),
                    "{of} runs: {from:?} -> {to:?}"
                );
                if to[1] != 0 {
                    next[record].push((to[4], to[1]));
                }
                singles += u32::from(record < 200) * to[1];
            }
            // The single objects take turns.
            assert!(
                singles <= 200u32.div_ceil(of),
                "{of} runs: {singles} in one"
            );
        }
        for (draw, parts) in draws.iter().zip(&mut next) {
            parts.sort_unstable();
            let mut at = draw[4];
            for &(first, count) in parts.iter() {
                assert_eq!(first, at, "{of} runs of {draw:?}: {parts:?}");
                at += count;
            }
            assert_eq!(at, draw[4] + draw[1], "{of} runs of {draw:?}: {parts:?}");
        }
    }
}
