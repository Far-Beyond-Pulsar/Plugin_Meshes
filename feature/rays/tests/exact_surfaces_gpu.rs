//! An exact evaluation of the meshes' hit surfaces (the reference path
//! tracer's) says when a material graph would be shaded by the table-driven
//! stand-in, and stops saying so once its program is ready.

use std::sync::Arc;

use helio_frame_api::rays::stream::{SurfaceDetail, TracerId};
use helio_mats::{MaterialProgram, MaterialPrograms};
use helio_pass_mesh_rays::{HitPrograms, MeshHitSurfaces, Unevaluated};

/// A device as the material table is bound on it (none without an adapter).
fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let limits = adapter.limits();
    let bindless = adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: bindless,
        required_limits: wgpu::Limits {
            max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
            ..limits
        },
        ..Default::default()
    }))
    .ok()
}

#[test]
fn a_graph_not_ready_is_reported_not_stood_in_for() {
    let Some((device, queue)) = gpu() else {
        use std::io::Write;
        // Not `eprintln!`: the harness captures it, and a skip must show.
        let _ = writeln!(
            std::io::stderr(),
            "SKIPPED (no GPU adapter): a_graph_not_ready_is_reported_not_stood_in_for"
        );
        return;
    };
    let programs = Arc::new(HitPrograms::new(&device, &queue, None));
    let graph = MaterialProgram {
        template: 0,
        graph_hash: 0x2224_0001,
    };
    let mut list = MaterialPrograms::default();
    list.index(graph);
    let surfaces =
        || MeshHitSurfaces::new(&device, programs.clone(), SurfaceDetail::Full, TracerId(1));
    let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
        queue.write_buffer(buffer, offset, bytes)
    };

    // A consumer that is not exact takes the stand-in without a word.
    assert_eq!(surfaces().set_programs(&device, Some(&list), write), None);

    let mut exact = surfaces().exact();
    // The table-driven program alone needs nothing.
    assert_eq!(
        exact.set_programs(&device, Some(&MaterialPrograms::default()), write),
        None
    );
    assert_eq!(
        exact.set_programs(&device, Some(&list), write),
        Some(Unevaluated::Pending {
            programs: 1,
            waiting: 1
        })
    );

    // Its source registered (an empty graph: the template as it is), it
    // compiles, and then every hit of it has its own program.
    helio_mats::register_graph_source(graph.graph_hash, String::new());
    assert_eq!(
        exact.set_programs(&device, Some(&list), write),
        Some(Unevaluated::Pending {
            programs: 1,
            waiting: 0
        })
    );
    programs.wait();
    assert_eq!(exact.set_programs(&device, Some(&list), write), None);
    assert_eq!(exact.dispatch().bin_count(), 2);
}
