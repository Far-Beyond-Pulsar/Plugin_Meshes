//! The G-buffer passes' pipeline layouts are valid on a device at baseline
//! WebGPU's default limits (8 storage buffers per shader stage, no binding
//! arrays). A validation error here is a layout the device refuses.

use helio_pass_gbuffer::GBufferPass;

fn default_device() -> Option<wgpu::Device> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    Some(device)
}

/// Builds passes on a default-limits device and returns the validation error, if any.
fn build_at_default_limits(build: impl FnOnce(&wgpu::Device)) -> Option<Option<wgpu::Error>> {
    let Some(device) = default_device() else {
        assert!(
            std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1") == false,
            "PULSAR_REQUIRE_GPU=1 and no adapter"
        );
        eprintln!("gbuffer limits: no adapter; skipped");
        return None;
    };
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    build(&device);
    Some(pollster::block_on(errors.pop()))
}

#[test]
fn the_shading_and_feedback_passes_build_at_the_default_limits() {
    if let Some(error) = build_at_default_limits(|device| {
        let _shading = GBufferPass::new(device);
        let _feedback = GBufferPass::feedback(device);
    }) {
        assert!(error.is_none(), "a layout the device refuses: {error:?}");
    }
}

/// The portal occurrence draws bind the mesh buffers and the portal chains,
/// within the same 8 a stage.
#[test]
fn the_portal_occurrence_layouts_build_at_the_default_limits() {
    if let Some(error) = build_at_default_limits(|device| {
        let _shading = GBufferPass::new(device).portal_occurrences(device);
        let _feedback = GBufferPass::feedback(device).portal_occurrences(device);
    }) {
        assert!(error.is_none(), "a layout the device refuses: {error:?}");
    }
}
