//! The portal occurrence kernel on a device against a CPU reference: which
//! instances it lists for each chain, over content spaces, openings' planes and
//! the camera's frustum. Skipped without an adapter.
//!
//! The reference works in f64. An instance within `MARGIN` of a plane may go
//! either way.

use std::collections::BTreeSet;

use glam::{DVec3, Mat4, Quat, Vec3, Vec4};
use helio_mesh_api::{
    GpuDrawCall, GpuInstanceData, INSTANCE_FLAG_ALWAYS_VISIBLE, INSTANCE_FLAG_CLASSIC_SUPPRESSED,
    INSTANCE_FLAG_PORTAL_CLASSIC,
};
use helio_portal_api::{GpuPortalChain, GpuPortalStage};
use wgpu::util::DeviceExt;

// Shared with the other tests: this one uses only `request_test_device`.
#[expect(dead_code)]
mod support;

const SPACES: usize = 3;
const CHAINS: usize = 4;
const GROUPS: usize = 300;
const MARGIN: f64 = 5e-3;
/// Half the box the camera's six planes close, in the drawn space.
const VIEW: f64 = 30.0;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.unit() * n as f32) as u32).min(n - 1)
    }
    fn rigid(&mut self, reach: f32, scale: f32) -> Mat4 {
        let axis = Vec3::new(
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
            self.range(0.1, 1.0),
        );
        Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_axis_angle(axis.normalize(), self.range(0.0, 6.0)),
            Vec3::new(
                self.range(-reach, reach),
                self.range(-reach, reach),
                self.range(-reach, reach),
            ),
        )
    }
}

struct Scene {
    instances: Vec<GpuInstanceData>,
    draws: Vec<GpuDrawCall>,
    spaces: [Mat4; SPACES],
    chains: Vec<GpuPortalChain>,
    stages: Vec<GpuPortalStage>,
}

impl Scene {
    fn random(rng: &mut Rng) -> Self {
        let spaces = std::array::from_fn(|i| {
            if i == 0 {
                Mat4::IDENTITY
            } else {
                let scale = rng.range(0.5, 2.0);
                rng.rigid(10.0, scale)
            }
        });
        let (mut chains, mut stages) = (Vec::new(), Vec::new());
        for c in 0..CHAINS {
            let stage_count = 1 + rng.below(2);
            let mut chain: GpuPortalChain = bytemuck::Zeroable::zeroed();
            chain.content_to_drawn = rng.rigid(20.0, 1.0).to_cols_array();
            chain.first_stage = stages.len() as u32;
            chain.stage_count = stage_count;
            chain.destination_space = (c % SPACES) as u32;
            chains.push(chain);
            for _ in 0..stage_count {
                let mut stage: GpuPortalStage = bytemuck::Zeroable::zeroed();
                stage.content_to_local = rng.rigid(10.0, 1.0).to_cols_array();
                stages.push(stage);
            }
        }
        let (mut instances, mut draws) = (Vec::new(), Vec::new());
        for g in 0..GROUPS {
            // Small groups mostly, some past one workgroup's 64 lanes.
            let count = if rng.below(20) == 0 {
                65 + rng.below(150)
            } else {
                1 + rng.below(8)
            };
            draws.push(GpuDrawCall {
                index_count: 3 + g as u32,
                first_index: g as u32 * 7,
                vertex_offset: g as i32 - 100,
                first_instance: instances.len() as u32,
                instance_count: count,
            });
            for _ in 0..count {
                let space = rng.below(SPACES as u32);
                let mut instance: GpuInstanceData = bytemuck::Zeroable::zeroed();
                instance.bounds = [
                    rng.range(-40.0, 40.0),
                    rng.range(-40.0, 40.0),
                    rng.range(-40.0, 40.0),
                    rng.range(0.1, 4.0),
                ];
                instance.flags = space << 8;
                match rng.below(16) {
                    0 => instance.flags |= INSTANCE_FLAG_ALWAYS_VISIBLE,
                    1 => instance.flags |= INSTANCE_FLAG_CLASSIC_SUPPRESSED,
                    2 => {
                        instance.flags |=
                            INSTANCE_FLAG_CLASSIC_SUPPRESSED | INSTANCE_FLAG_PORTAL_CLASSIC
                    }
                    _ => {}
                }
                instances.push(instance);
            }
        }
        Self {
            instances,
            draws,
            spaces,
            chains,
            stages,
        }
    }

    /// The camera's planes: a box around the origin of the drawn space.
    fn planes() -> [[f32; 4]; 6] {
        std::array::from_fn(|i| {
            let mut plane = [0.0; 4];
            plane[i / 2] = if i % 2 == 0 { 1.0 } else { -1.0 };
            plane[3] = VIEW as f32;
            plane
        })
    }

    /// Whether instance `i` may show through `chain`, every plane moved out by
    /// `slack`.
    fn occurs(&self, i: usize, chain: &GpuPortalChain, slack: f64) -> bool {
        let inst = &self.instances[i];
        let suppressed = inst.flags & INSTANCE_FLAG_CLASSIC_SUPPRESSED != 0;
        if suppressed && inst.flags & INSTANCE_FLAG_PORTAL_CLASSIC == 0 {
            return false;
        }
        let space = (inst.flags >> 8) & 0xff;
        if space != chain.destination_space {
            return false;
        }
        let world = self.spaces[space as usize].as_dmat4();
        let [x, y, z, r] = inst.bounds;
        let center = world.transform_point3(Vec3::new(x, y, z).as_dvec3());
        let radius = f64::from(r) * world.x_axis.truncate().length();
        // Wholly on the camera's side of an opening of the chain: hidden.
        for s in chain.first_stage..chain.first_stage + chain.stage_count {
            let local = Mat4::from_cols_array(&self.stages[s as usize].content_to_local);
            if local.as_dmat4().transform_point3(center).z < -radius - slack {
                return false;
            }
        }
        if inst.flags & INSTANCE_FLAG_ALWAYS_VISIBLE != 0 {
            return true;
        }
        let drawn: DVec3 = Mat4::from_cols_array(&chain.content_to_drawn)
            .as_dmat4()
            .transform_point3(center);
        Self::planes().iter().all(|p| {
            let p = Vec4::from_array(*p).as_dvec4();
            p.truncate().dot(drawn) + p.w + radius >= -slack
        })
    }
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, source.size());
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    bytemuck::cast_slice::<u8, u32>(&mapped).to_vec()
}

#[test]
fn each_chain_lists_what_may_show_through_it() {
    let Some((device, queue)) =
        pollster::block_on(support::request_test_device("Portal occurrences"))
    else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: portal occurrences");
        return;
    };
    let shader = helio_core::shader::module_with(
        &device,
        "portal occurrences",
        helio_core::include_wgsl!("../shaders/portal_occurrences.wgsl"),
        &[
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_portal_api::PORTAL_CHAIN_SNIPPET,
        ],
    );
    let entries: Vec<_> = (0..13)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    0 => wgpu::BufferBindingType::Uniform,
                    b => wgpu::BufferBindingType::Storage { read_only: b <= 6 },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let [count, scan, write] =
        ["count_occurrences", "scan_occurrences", "write_occurrences"].map(pipeline);

    let mut rng = Rng(0x0c_c0_1d);
    let (mut listed, mut left_out) = (0, 0);
    for trial in 0..16 {
        let scene = Scene::random(&mut rng);
        let capacity = (scene.instances.len() * CHAINS) as u32;
        let storage = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        };
        let zeroed = |words: usize| storage(bytemuck::cast_slice(&vec![0u32; words]));
        let mut params = Vec::new();
        params.extend_from_slice(bytemuck::cast_slice(&Scene::planes()));
        let sizes = [GROUPS as u32, CHAINS as u32, capacity, 65_535];
        params.extend_from_slice(bytemuck::cast_slice(&sizes));
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let spaces = scene.spaces.map(|m| m.to_cols_array());
        let buffers = [
            uniform,
            storage(bytemuck::cast_slice(&scene.instances)),
            storage(bytemuck::cast_slice(&scene.draws)),
            storage(bytemuck::cast_slice(&spaces)),
            storage(bytemuck::cast_slice(&scene.chains)),
            storage(bytemuck::cast_slice(&scene.stages)),
            storage(bytemuck::cast_slice(&[GROUPS as u32, 0, 0, 0])),
            zeroed(GROUPS),
            zeroed(GROUPS),
            zeroed(capacity as usize),
            zeroed(capacity as usize),
            zeroed(GROUPS * 5),
            zeroed(1),
        ];
        let bindings: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &bindings,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for (pipeline, x, y) in [
            (&count, GROUPS as u32, CHAINS as u32),
            (&scan, 1, 1),
            (&write, GROUPS as u32, CHAINS as u32),
        ] {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        queue.submit([encoder.finish()]);

        let instances = read(&device, &queue, &buffers[9]);
        let chains = read(&device, &queue, &buffers[10]);
        let indirect = read(&device, &queue, &buffers[11]);
        let total = read(&device, &queue, &buffers[12])[0];
        let mut found = 0;
        for (g, (draw, record)) in scene.draws.iter().zip(indirect.chunks_exact(5)).enumerate() {
            let at = format!("trial {trial}, group {g}");
            let [index_count, kept, first_index, vertex_offset, offset] = record else {
                unreachable!()
            };
            assert_eq!(
                (*index_count, *first_index, *vertex_offset as i32),
                (draw.index_count, draw.first_index, draw.vertex_offset),
                "{at}"
            );
            assert_eq!(*offset, found, "{at}: the groups are packed");
            found += kept;
            let range = *offset as usize..(*offset + *kept) as usize;
            let drawn: BTreeSet<(u32, u32)> = range.map(|i| (instances[i], chains[i])).collect();
            assert_eq!(drawn.len(), *kept as usize, "{at}: listed twice");
            let slots = draw.first_instance..draw.first_instance + draw.instance_count;
            for slot in slots.clone() {
                for (c, chain) in scene.chains.iter().enumerate() {
                    let listed_here = drawn.contains(&(slot, c as u32));
                    if scene.occurs(slot as usize, chain, -MARGIN) {
                        assert!(
                            listed_here,
                            "{at}: instance {slot} is missing from chain {c}"
                        );
                    }
                    if !scene.occurs(slot as usize, chain, MARGIN) {
                        assert!(!listed_here, "{at}: instance {slot} is listed in chain {c}");
                        left_out += 1;
                    }
                }
            }
            assert!(
                drawn.iter().all(|(slot, _)| slots.contains(slot)),
                "{at}: lists another group's instance"
            );
        }
        assert_eq!(total, found, "trial {trial}");
        listed += found;
    }
    eprintln!("{listed} listed, {left_out} left out");
    assert!(listed > 1000 && left_out > 1000, "both sides are tried");
}
