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
            &["cs_seed", "cs_phase_init", "cs_traverse", "cs_finalize"]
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
    // The seed block: the live rows, the first of them, and padding.
    assert_eq!(size("VgSeed"), 16);
    assert_eq!(
        size("VgInstanceContext"),
        std::mem::size_of::<helio_vg_format::GpuVgInstanceContext>() as u32
    );
    assert_eq!(size("VgBvhNode"), 32);
    assert_eq!(size("VgBvhHeader"), 128);
    assert_eq!(size("PhaseParams"), 16);
    // Scene-join row: 60 words, only `transform` (word 4) is read.
    assert_eq!(size("StaticObjectRow"), 240);
}

/// The bind group's storage buffers are the count the crate tells a device to allow, and the
/// module names what the wrappers bind.
#[test]
fn the_cull_declares_the_storage_buffers_it_asks_a_device_for() {
    let m = module();
    let storage = m
        .global_variables
        .iter()
        .filter(|(_, v)| {
            matches!(v.space, naga::AddressSpace::Storage { .. })
                && v.binding.as_ref().is_some_and(|b| b.group == 0)
        })
        .count();
    assert_eq!(storage as u32, helio_pass_vg_cull::STORAGE_BUFFERS);
    for name in ["hiz_tex", "hiz_aux_tex", "vg_contexts", "vg_seed"] {
        assert!(
            m.global_variables
                .iter()
                .any(|(_, v)| v.name.as_deref() == Some(name)),
            "missing {name}"
        );
    }
}

/// The module that counts the live rows reads the count word the format names.
#[test]
fn the_seed_live_module_names_the_format_s_count_word() {
    let src = helio_pass_vg_cull::seed_live_source();
    assert!(src.contains(&format!(
        "const VGC_SEED_COUNT_WORD: u32 = {}u;",
        helio_vg_format::INSTANCE_COUNT_WORD
    )));
    let m =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    assert_eq!(m.entry_points.len(), 1);
}

/// The plant scope's traversal is the same module with one override set: it validates too.
#[test]
fn cull_shader_validates_with_the_plant_scope_override() {
    let m = module();
    assert!(m
        .overrides
        .iter()
        .any(|(_, o)| o.name.as_deref() == Some("VGC_PLANT_ONLY")));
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
    const { assert!(BIN_COUNT * MAX_BIN_CAPACITY <= MAX_VISIBLE_CLUSTERS) };
}

/// Windows on ARM has no DXC, so wgpu compiles through FXC, which rejects a
/// barrier in flow control it cannot prove uniform (X4026). Compile every
/// entry point's HLSL with the SDK's `fxc` when one is installed.
///
/// FXC takes minutes on `cs_traverse` (its optimizer chokes on the traversal's
/// workgroup-deque loads feeding the queue atomics, a shape the algorithm
/// cannot avoid; the other entry points compile in well under a second), and
/// nothing in the engine ever runs on FXC — Windows on ARM requires DXC
/// (`crates/core/engine/src/dxc.rs` in Pulsar-Native) — so a successful
/// result is memoized in the build directory, keyed by the emitted HLSL and
/// the `fxc` binary (FXC is deterministic: the same key always gives the same
/// verdict). Repeated runs are instant; any shader or compiler change
/// re-verifies. Deleting the `test-cache` folder beside the test binary
/// forces a re-check.
#[cfg(windows)]
#[test]
// The test's own HLSL artifacts in the OS temp dir, not a project's files.
#[allow(clippy::disallowed_methods)]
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
    let (m, info) =
        naga::back::pipeline_constants::process_overrides(&m, &info, None, &Default::default())
            .unwrap();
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
    let cache = fxc_result_cache();
    if let Some(cache) = &cache {
        if fxc_cache_matches(cache, &fxc, &hlsl) {
            eprintln!(
                "fxc result cached ({}); delete it to re-run the compile",
                cache.display()
            );
            return;
        }
    }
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
    // Only a full success is memoized; a failure re-runs every time.
    if let Some(cache) = cache {
        write_fxc_cache(&cache, &fxc, &hlsl);
    }
}

/// Where the memoized FXC result lives: `<target>/<profile>/test-cache/`,
/// beside the test's own build artifacts, so it survives repeated `cargo
/// test` runs and dies with `cargo clean`. `None` when the test binary does
/// not run from a build directory (every run then pays the compile).
#[cfg(windows)]
// The memo file beside the test's own build artifacts, not a project's files.
#[allow(clippy::disallowed_methods)]
fn fxc_result_cache() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    // `<target>[/<triple>]/<profile>/deps/<test exe>`: two levels up is the
    // profile directory, which `cargo clean` removes with everything else.
    let profile = exe.parent()?.parent()?;
    let dir = profile.join("test-cache");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("helio-pass-vg-cull-fxc.cache"))
}

/// The memo's key: the `fxc` binary's identity (path, size, mtime) on the
/// first line, then the exact HLSL that compiled. Both must match for the
/// memo to stand.
#[cfg(windows)]
// Reads the `fxc` binary's identity off this machine's disk, not a project's.
#[allow(clippy::disallowed_methods)]
fn fxc_cache_key(fxc: &std::path::Path) -> String {
    let meta = std::fs::metadata(fxc).ok();
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!(
        "{}\t{}\t{}",
        fxc.display(),
        meta.map(|m| m.len()).unwrap_or(0),
        mtime
    )
}

#[cfg(windows)]
// The memo file beside the test's own build artifacts, not a project's files.
#[allow(clippy::disallowed_methods)]
fn fxc_cache_matches(cache: &std::path::Path, fxc: &std::path::Path, hlsl: &str) -> bool {
    let Ok(saved) = std::fs::read_to_string(cache) else {
        return false;
    };
    let Some((key, body)) = saved.split_once('\n') else {
        return false;
    };
    key == fxc_cache_key(fxc) && body == hlsl
}

#[cfg(windows)]
// The memo file beside the test's own build artifacts, not a project's files.
#[allow(clippy::disallowed_methods)]
fn write_fxc_cache(cache: &std::path::Path, fxc: &std::path::Path, hlsl: &str) {
    let tmp = cache.with_extension("cache.tmp");
    let ok = std::fs::write(&tmp, format!("{}\n{}", fxc_cache_key(fxc), hlsl))
        .and_then(|_| std::fs::rename(&tmp, cache));
    if let Err(error) = ok {
        eprintln!(
            "could not memoize the fxc result ({}): {error}",
            cache.display()
        );
    }
}

/// What the memo guarantees: it stands only while the emitted HLSL and the
/// `fxc` binary are byte-identical to the ones of the run that succeeded, so
/// a changed shader or compiler re-verifies and a failure is never memoized.
#[cfg(windows)]
#[test]
// The test's own temp files, not a project's files.
#[allow(clippy::disallowed_methods)]
fn the_fxc_memo_stands_only_for_the_same_source_and_compiler() {
    let dir = std::env::temp_dir().join("vg_cull_fxc_memo_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fxc = dir.join("fxc.exe");
    std::fs::write(&fxc, b"compiler a").unwrap();
    let cache = dir.join("memo.cache");

    write_fxc_cache(&cache, &fxc, "shader A");
    assert!(
        fxc_cache_matches(&cache, &fxc, "shader A"),
        "the same source and compiler stand on the memo"
    );
    assert!(
        !fxc_cache_matches(&cache, &fxc, "shader B"),
        "a changed shader re-verifies"
    );
    let other = dir.join("fxc-other.exe");
    std::fs::write(&other, b"compiler b is longer").unwrap();
    assert!(
        !fxc_cache_matches(&cache, &other, "shader A"),
        "a changed compiler re-verifies"
    );
    assert!(
        !fxc_cache_matches(&dir.join("missing.cache"), &fxc, "shader A"),
        "no memo re-verifies"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
// Looks for the SDK's `fxc` among the compilers installed on this machine,
// outside any project.
#[allow(clippy::disallowed_methods)]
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

/// The traversal's workgroup memory (its job deque and emission staging with the fade
/// words) fits the smallest limit a device may have (wgpu's default, 16384 bytes).
#[test]
fn workgroup_memory_fits_the_default_limit() {
    let m = module();
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(m.to_ctx()).unwrap();
    let bytes: u32 = m
        .global_variables
        .iter()
        .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
        .map(|(_, v)| layouter[v.ty].size)
        .sum();
    assert!(bytes <= 16384, "{bytes} bytes of workgroup memory");
}

/// How often a driver writes `callee` out in `block`: every call, along every path that leads to it.
fn copies(module: &naga::Module, block: &naga::Block, callee: &str) -> usize {
    let of = |block| copies(module, block, callee);
    block
        .iter()
        .map(|statement| match statement {
            naga::Statement::Call { function, .. } => {
                let function = &module.functions[*function];
                let is_it = function.name.as_deref() == Some(callee);
                usize::from(is_it) + of(&function.body)
            }
            naga::Statement::Block(block) => of(block),
            naga::Statement::If { accept, reject, .. } => of(accept) + of(reject),
            naga::Statement::Loop {
                body, continuing, ..
            } => of(body) + of(continuing),
            naga::Statement::Switch { cases, .. } => cases.iter().map(|case| of(&case.body)).sum(),
            _ => 0,
        })
        .sum()
}

/// A driver has no calls: what the traversal asks for in several places is compiled several times,
/// and a level's first frame waits for it. The large steps stand once, and depth is asked about
/// in two places: for what stands above the clusters, and for a cluster.
#[test]
fn the_traversal_writes_its_large_steps_once() {
    let m = module();
    let traverse = m
        .entry_points
        .iter()
        .find(|e| e.name == "cs_traverse")
        .unwrap();
    for (step, times) in [
        ("try_cluster", 1),
        ("open_group", 1),
        ("occlusion_policy", 2),
    ] {
        assert_eq!(
            copies(&m, &traverse.function.body, step),
            times,
            "copies of {step}"
        );
    }
}
