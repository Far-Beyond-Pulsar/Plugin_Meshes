//! A batch says how many cut-out layers its rays went through, which is what a
//! bake records for the batches after it.

mod common;

use std::sync::Arc;

use common::device;
use glam::{Vec2, Vec3, Vec4};
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_mats::{MaterialRow, MaterialStandIn};
use helio_pass_impostor::{
    cutout_layers, BakeAnswer, BakeBatch, BakeJob, BakeSlot, Baker, ImpostorRuntime,
};
use wgpu::util::DeviceExt;

/// Holes the rays of the front views pass before the surface.
const HOLES: u32 = 30;

#[test]
fn a_batch_reports_the_layers_its_rays_needed() {
    let Some((device, queue)) = device() else {
        return;
    };
    // Triangles one behind another: holes, then a surface at the back. (One
    // each: a ray on a quad's diagonal would meet both its halves.)
    let (mut positions, mut indices, mut materials) = (Vec::new(), Vec::new(), Vec::new());
    for layer in 0..=HOLES {
        let z = 0.5 - layer as f32 / HOLES as f32;
        let at = positions.len() as u32;
        for (x, y) in [(-2.0, -1.0), (2.0, -1.0), (0.0, 2.0)] {
            positions.push(Vec3::new(x, y, z));
        }
        indices.extend([at, at + 1, at + 2]);
        materials.push(u32::from(layer < HOLES));
    }
    let count = positions.len();
    let mesh = Mesh {
        positions: &positions,
        normals: &vec![Vec3::Z; count],
        uvs: &vec![Vec2::ZERO; count],
        tangents: &vec![Vec4::ZERO; count],
        colors: &[],
        indices: &indices,
        materials: &materials,
    };
    let rows = [1.0, 0.0].map(|alpha| {
        let mut row = MaterialRow::new([0.5, 0.5, 0.5, 1.0], 0.7, 0.0, [0.0; 3], 0.0);
        row.flags = helio_mats::FLAG_DOUBLE_SIDED | helio_mats::FLAG_ALPHA_TEST;
        row.base_color[3] = alpha;
        row
    });
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("test materials"),
        contents: bytemuck::cast_slice(&rows),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let textures = MaterialStandIn::new(&device, &queue);
    let options = BakeOptions {
        grid: 4,
        resolution: 32,
        occlusion_rays: 0,
        ..Default::default()
    };
    let job = Arc::new(BakeJob::new(&mesh, &options).expect("a job"));
    let slots: Arc<[BakeSlot]> = (0..2)
        .map(|row| BakeSlot {
            row,
            program: 0,
            two_sided: true,
            solid: false,
        })
        .collect();
    let runtime = ImpostorRuntime::default();
    let _session = runtime.bake_session();
    let mut baker = Baker::new(None);

    let mut trace = |layers: u32| -> BakeAnswer {
        let mut batch = BakeBatch::new(job.clone(), slots.clone(), Default::default(), 0);
        batch.layers = layers;
        let answer = runtime.evaluate(batch);
        for _ in 0..1_000 {
            baker.prepare(
                &device,
                &queue,
                |buffer, offset, bytes| queue.write_buffer(buffer, offset, bytes),
                &runtime,
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            if baker.staged() {
                let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
                baker.record(&device, &mut cmds, (&rows, textures.textures()));
            }
            queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the device");
            if let Ok(result) = answer.try_recv() {
                return result.expect("a batch");
            }
        }
        panic!("the batch was not answered");
    };

    let short = trace(24);
    assert!(short.unfinished > 0);
    assert_eq!(short.deepest, 24);
    let whole = trace(64);
    assert_eq!(whole.unfinished, 0);
    assert!(
        whole.deepest > HOLES && whole.deepest <= HOLES + 2,
        "{}",
        whole.deepest
    );
    // Recording only what the rays needed gives the same texels.
    let fitted = trace(cutout_layers(whole.deepest));
    assert_eq!(fitted.unfinished, 0);
    assert!(fitted.texels == whole.texels);
}
