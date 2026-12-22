//! naga parse + validate of the fully expanded cull shader, and the struct
//! sizes the Rust side uploads.

use helio_pass_vg_cull::{validation_sources, BIN_COUNT, MAX_BIN_CAPACITY};
use helio_vg_format::MAX_VISIBLE_CLUSTERS;

fn module() -> naga::Module {
    let (_, src) = validation_sources().into_iter().next().unwrap();
    naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)))
}

#[test]
fn cull_shader_validates() {
    for (name, src) in validation_sources() {
        let m = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let entries: &[&str] = if name == "vg_cull.wgsl" {
            &[
                "cs_tiles",
                "cs_seed",
                "cs_seed_instances",
                "cs_phase_init",
                "cs_traverse",
                "cs_finalize",
            ]
        } else {
            &["cs_seed_live"]
        };
        for &entry in entries {
            assert!(
                m.entry_points.iter().any(|e| e.name == entry),
                "missing {entry}"
            );
        }
    }
}

#[test]
fn shader_struct_sizes_match_the_uploads() {
    let m = module();
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(m.to_ctx()).unwrap();
    let size = |name: &str| {
        let (h, _) = m
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        layouter[h].size
    };
    assert_eq!(size("CullParams"), 96);
    // The seed block: the live rows and padding.
    assert_eq!(size("VgSeed"), 16);
    assert_eq!(size("VgInstanceContext"), std::mem::size_of::<helio_vg_format::GpuVgInstanceContext>() as u32);
    assert_eq!(size("VgBvhNode"), 32);
    assert_eq!(size("VgBvhHeader"), 128);
    assert_eq!(size("PhaseParams"), 16);
    // Scene-join row: 60 words, only `transform` (word 4) is read.
    assert_eq!(size("StaticObjectRow"), 240);
}

/// The bind group's storage buffers are the count the crate tells a device to allow, and the
/// module names both pyramids.
#[test]
fn the_cull_declares_the_storage_buffers_it_asks_a_device_for() {
    let m = module();
    let storage = m
        .global_variables
        .iter()
        .filter(|(_, v)| matches!(v.space, naga::AddressSpace::Storage { .. }) && v.binding.as_ref().is_some_and(|b| b.group == 0))
        .count();
    assert_eq!(storage as u32, helio_pass_vg_cull::STORAGE_BUFFERS);
    for name in ["hiz_tex", "hiz_aux_tex", "vg_contexts", "vg_seed"] {
        assert!(m.global_variables.iter().any(|(_, v)| v.name.as_deref() == Some(name)), "missing {name}");
    }
}

/// The module that counts the live rows reads the count word the format names.
#[test]
fn the_seed_live_module_names_the_format_s_count_word() {
    let src = helio_pass_vg_cull::seed_live_source();
    assert!(src.contains(&format!("const VGC_SEED_COUNT_WORD: u32 = {}u;", helio_vg_format::INSTANCE_COUNT_WORD)));
    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    assert_eq!(m.entry_points.len(), 1);
}

/// The plant scope's traversal is the same module with one override set: it validates too.
#[test]
fn cull_shader_validates_with_the_plant_scope_override() {
    let m = module();
    assert!(m.overrides.iter().any(|(_, o)| o.name.as_deref() == Some("VGC_PLANT_ONLY")));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&m).unwrap();
    let mut constants = naga::back::PipelineConstants::default();
    constants.insert("VGC_PLANT_ONLY".to_owned(), 1.0);
    naga::back::pipeline_constants::process_overrides(&m, &info, None, &constants).unwrap();
}

#[test]
fn vis_id_can_address_every_bin() {
    assert!(BIN_COUNT * MAX_BIN_CAPACITY <= MAX_VISIBLE_CLUSTERS);
}

/// Windows on ARM has no DXC, so wgpu compiles through FXC, which rejects a
/// barrier in flow control it cannot prove uniform (X4026). Compile every
/// entry point's HLSL with the SDK's `fxc` when one is installed.
#[cfg(windows)]
#[test]
fn cull_shader_compiles_under_fxc() {
    use std::process::Command;
    let Some(fxc) = find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let (_, src) = validation_sources().into_iter().next().unwrap();
    let m = naga::front::wgsl::parse_str(&src).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
    // The HLSL writer takes no overrides: their defaults (the full scope's).
    let (m, info) = naga::back::pipeline_constants::process_overrides(&m, &info, None, &Default::default()).unwrap();
    let options = naga::back::hlsl::Options {
        shader_model: naga::back::hlsl::ShaderModel::V5_1,
        fake_missing_bindings: true,
        ..Default::default()
    };
    let mut hlsl = String::new();
    let pipeline = Default::default();
    let mut writer = naga::back::hlsl::Writer::new(&mut hlsl, &options, &pipeline);
    writer.write(&m, &info, None).unwrap();
    let dir = std::env::temp_dir().join("vg_cull_fxc");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("vg_cull.hlsl");
    std::fs::write(&path, &hlsl).unwrap();
    let mut failures = Vec::new();
    for ep in &m.entry_points {
        let out = Command::new(&fxc)
            .args(["/nologo", "/T", "cs_5_1", "/E", &ep.name, "/Fo"])
            .arg(dir.join("out.bin"))
            .arg(&path)
            .output()
            .unwrap();
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let errors: Vec<_> = err
                .lines()
                .filter(|l| l.contains("error"))
                .take(12)
                .collect();
            failures.push(format!("{}:\n{}", ep.name, errors.join("\n")));
        }
    }
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}

#[cfg(windows)]
fn find_fxc() -> Option<std::path::PathBuf> {
    let root = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut versions: Vec<_> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    versions.sort();
    versions.reverse();
    for v in versions {
        for arch in ["x64", "arm64"] {
            let p = v.join(arch).join("fxc.exe");
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}
