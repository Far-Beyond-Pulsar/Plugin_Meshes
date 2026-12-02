//! The transparent passes' layouts are valid on a device at baseline WebGPU's
//! default limits (8 storage buffers per shader stage, no binding arrays): the
//! accumulation without a demand buffer fits exactly, the feedback pass (sparse
//! group, no lights) has room for its demand buffer and guard inputs. A
//! validation error here is a layout the device refuses, which before the
//! feedback pass took the demand note out of the accumulation made it drop its
//! demand on such devices.

use helio_pass_transparent::TransparentPass;

fn default_device() -> Option<wgpu::Device> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    Some(device)
}

#[test]
fn both_passes_build_at_the_default_limits() {
    let Some(device) = default_device() else {
        assert!(
            std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1") == false,
            "PULSAR_REQUIRE_GPU=1 and no adapter"
        );
        eprintln!("transparent limits: no adapter; skipped");
        return;
    };
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _accumulation = TransparentPass::new(&device, wgpu::TextureFormat::Rgba16Float);
    let _feedback = TransparentPass::feedback(&device);
    let error = pollster::block_on(errors.pop());
    assert!(error.is_none(), "a layout the device refuses: {error:?}");
}
