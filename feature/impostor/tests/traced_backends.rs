//! Every shader and pipeline of the traced sun shadows, made as the passes
//! make them, on each backend the editor runs (DX12 is its default on Windows)
//! with the features and limits the engine's device asks for. A shader the
//! device rejects is an error here and never the graph's.

use helio_pass_impostor::traced;

fn device(backend: wgpu::Backends) -> Option<(wgpu::Device, wgpu::Adapter)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: backend,
        ..helio_core::wgpu_instance_descriptor()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let usable = helio::usable_adapter_features(&adapter) - wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let features =
        helio::required_wgpu_features(usable) | (usable & wgpu::Features::TEXTURE_COMPRESSION_BC);
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        experimental_features: helio::required_experimental_features(features),
        ..Default::default()
    }))
    .ok()?;
    Some((device, adapter))
}

fn backends() -> Vec<wgpu::Backends> {
    let mut all = vec![wgpu::Backends::VULKAN];
    if cfg!(windows) {
        all.push(wgpu::Backends::DX12);
    }
    all
}

#[test]
fn every_traced_pipeline_builds_on_the_editors_backends() {
    for backend in backends() {
        let Some((device, adapter)) = device(backend) else {
            eprintln!("no {backend:?} adapter: skipped");
            continue;
        };
        if !device
            .features()
            .contains(helio_core::TEXTURE_BINDING_ARRAYS)
        {
            eprintln!("{backend:?}: no binding arrays: skipped");
            continue;
        }
        eprintln!("{:?} on {}", backend, adapter.get_info().name);
        for target in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba16Float,
        ] {
            traced::make_all(&device, target)
                .unwrap_or_else(|error| panic!("{backend:?}, {target:?}: {error}"));
        }
    }
}

/// What the passes rely on when a shader does not compile: the error comes
/// back, the device's uncaptured handler is not called and the device goes on.
#[test]
fn a_shader_the_device_rejects_is_an_answer_not_a_panic() {
    for backend in backends() {
        let Some((device, _)) = device(backend) else {
            continue;
        };
        let rejected = traced::try_make(&device, |device| {
            let module = helio_core::shader::module_with(
                device,
                "rejected",
                "@compute @workgroup_size(1) fn begin() { let from = 1u; }",
                &[],
            );
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("begin"),
                    layout: None,
                    module: &module,
                    entry_point: Some("begin"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
        let error = rejected.err().expect("a reserved word is rejected");
        eprintln!("{backend:?}: {}", error.lines().next().unwrap_or_default());
        traced::make_all(&device, wgpu::TextureFormat::Rgba8Unorm)
            .unwrap_or_else(|error| panic!("{backend:?} after a rejection: {error}"));
    }
}
