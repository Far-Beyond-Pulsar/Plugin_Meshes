//! The debug views' shaders compose and validate, and every program they and
//! the counting passes make is made on each backend the editor runs.

use helio_pass_impostor::pass::{cull_source, ImpostorCullPass, ImpostorGBufferPass, SharedDraws};
use helio_pass_impostor::views;
use helio_pass_impostor::ImpostorRuntime;

fn sources() -> [(&'static str, String); 5] {
    [
        ("impostor_gbuffer_debug", views::debug_draw_source()),
        ("impostor_overlay", views::march_source()),
        ("impostor_overlay_resolve", views::resolve_source()),
        ("impostor_cull_debug", views::list_source()),
        ("impostor_boxes", views::boxes_source()),
    ]
}

fn resolved(source: &str) -> String {
    helio_core::shader::resolve_with(source, &views::view_snippets()).into_owned()
}

#[test]
fn the_view_shaders_are_valid() {
    for (name, source) in sources() {
        let source = resolved(&source);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}

/// Windows on ARM has no DXC. Slow.
#[cfg(windows)]
#[test]
fn the_view_shaders_compile_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let mut all = sources().to_vec();
    all.push(("impostor_cull", cull_source().to_owned()));
    let failures: Vec<String> = all
        .iter()
        .flat_map(|(name, source)| fxc::fxc_failures(&fxc_exe, name, &resolved(source)))
        .collect();
    assert!(failures.is_empty(), "FXC rejected:\n{}", failures.join("\n"));
}

#[cfg(windows)]
#[path = "../../../test-support/fxc.rs"]
mod fxc;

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

#[test]
fn every_view_program_builds_on_the_editors_backends() {
    let mut backends = vec![wgpu::Backends::VULKAN];
    if cfg!(windows) {
        backends.push(wgpu::Backends::DX12);
    }
    for backend in backends {
        let Some((device, adapter)) = device(backend) else {
            eprintln!("no {backend:?} adapter: skipped");
            continue;
        };
        eprintln!("{:?} on {}", backend, adapter.get_info().name);
        let stats = helio_core::stats::FrameStats::new(&device);
        // The passes that now count, made as the graph makes them.
        helio_pass_impostor::traced::try_make(&device, |device| {
            let shared = SharedDraws::default();
            let switch = Default::default();
            ImpostorCullPass::new(
                device,
                ImpostorRuntime::default(),
                shared.clone(),
                switch,
                // A draw distance and a march other than the defaults: their
                // pipeline constants compile on every backend.
                1000.0,
                &stats,
            );
            ImpostorGBufferPass::new(
                device,
                ImpostorRuntime::default(),
                shared,
                Default::default(),
                switch,
                helio_pass_impostor::ImpostorMarch {
                    shell: 0.12,
                    views: 2,
                    mip_bias: -0.75,
                    trilinear: true,
                    settle_magnified: true,
                    skip_empty: true,
                    ..Default::default()
                },
                &stats,
                true,
            );
            helio_pass_impostor::HullBuilder::new(device);
        })
        .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        for target in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba16Float,
        ] {
            views::make_all(&device, &stats, target)
                .unwrap_or_else(|error| panic!("{backend:?}, {target:?}: {error}"));
        }
    }
}
