//! The slices of the culled draws the texture feedback measures: over a cycle
//! every instance is drawn once, and every run costs about the same.

use helio_core::graph::ports::Ports;
use helio_mats::feedback::FeedbackSlice;
use helio_mesh_api::{ClassicSourceBuffers, DrawSegment, ShadingBucket};
use helio_pass_gbuffer::feedback_draws::{
    sliced_buffer, ClassicFeedbackDrawsPorts, ClassicSlicer, SliceProgram,
};
use helio_pass_gbuffer::{GBufferDrawPorts, CLASSIC};
use wgpu::util::DeviceExt;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = pollster::block_on(
        wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env())
            .request_adapter(&wgpu::RequestAdapterOptions::default()),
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

/// A source's list as the drawer is offered it, over `draws`.
fn offered(device: &wgpu::Device, draws: &[Draw]) -> ClassicSourceBuffers {
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    ClassicSourceBuffers {
        instances: buffer(&[0; 16], wgpu::BufferUsages::STORAGE),
        visible: buffer(&[0; 16], wgpu::BufferUsages::STORAGE),
        indirect: buffer(
            bytemuck::cast_slice(draws),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        ),
        segments: (0..draws.len() as u32)
            .map(|first| DrawSegment {
                material_class: 0,
                graph_hash: u64::from(first),
                bucket: ShadingBucket::Opaque,
                first,
                capacity: 1,
            })
            .collect::<Vec<_>>()
            .into(),
    }
}

#[test]
fn a_run_of_the_offered_feedback_draws_its_share_of_every_list() {
    let Some((device, queue)) = device() else {
        eprintln!("no adapter: skipped");
        return;
    };
    // Two sources whose lists differ in length: one set of parameters serves
    // both, and each stops at its own records.
    let first: Vec<Draw> = vec![[36, 61, 0, 0, 0]];
    let second: Vec<Draw> = (0..130u32).map(|i| [3, 8, 0, 0, 8 * i]).collect();
    let lists = [offered(&device, &first), offered(&device, &second)];
    let mut slicer = ClassicSlicer::new(&device);
    let of = 4;
    let mut measured = [0u32; 2];
    for index in 0..of {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass =
                helio_core::ComputeCmds::from_wgpu(encoder.begin_compute_pass(&Default::default()));
            slicer.record(
                &device,
                &queue,
                &mut pass,
                &lists,
                FeedbackSlice { index, of },
            );
        }
        let reads: Vec<wgpu::Buffer> = lists
            .iter()
            .map(|list| {
                let sliced = slicer
                    .draws()
                    .sliced(&list.indirect)
                    .expect("the list is sliced");
                let read = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: sliced.size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&sliced, 0, &read, 0, sliced.size());
                read
            })
            .collect();
        queue.submit([encoder.finish()]);
        for read in &reads {
            read.slice(..)
                .map_async(wgpu::MapMode::Read, |mapped| mapped.unwrap());
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        for ((read, source), total) in reads.iter().zip([&first, &second]).zip(&mut measured) {
            let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
            let sliced = bytemuck::pod_collect_to_vec::<u8, Draw>(&bytes);
            let drawn: u32 = sliced.iter().take(source.len()).map(|draw| draw[1]).sum();
            let all: u32 = source.iter().map(|draw| draw[1]).sum();
            assert!(
                drawn <= all.div_ceil(of),
                "run {index} drew {drawn} of {all}"
            );
            *total += drawn;
        }
    }
    assert_eq!(measured, [61, 130 * 8], "a cycle draws every instance once");
}

#[test]
fn the_offered_feedback_drawer_reads_what_its_slicing_pass_writes() {
    let (written, _) = ClassicFeedbackDrawsPorts::declared(Vec::new());
    let (read, _) = GBufferDrawPorts::<CLASSIC, true>::declared(Vec::new());
    let out = "mesh_classic_feedback_draws";
    assert!(written.iter().any(|port| port.label == out));
    assert!(
        read.iter().any(|port| port.label == out),
        "without it the drawer re-draws every offered instance"
    );
}
