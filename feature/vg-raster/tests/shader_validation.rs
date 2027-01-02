//! naga parse + validate of every virtual-geometry raster module, with and
//! without the 64-bit atomic capabilities.

use helio_pass_vg_raster::shaders;
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate(label: &str, src: &str, caps: Capabilities) -> Result<naga::Module, String> {
    // What the device compiles: the prelude and the chain clip's snippet
    // expanded.
    let src = &*helio_core::shader::resolve_with(
        src,
        &[
            helio_portal_api::PORTAL_CHAIN_SNIPPET,
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::REPRESENTATION_SNIPPET,
        ],
    );
    let module = naga::front::wgsl::parse_str(src)
        .map_err(|e| format!("{label}: parse: {}", e.emit_to_string(src)))?;
    Validator::new(ValidationFlags::all(), caps)
        .validate(&module)
        .map_err(|e| format!("{label}: validate: {e:?}"))?;
    Ok(module)
}

fn base_caps() -> Capabilities {
    // What the Tier 1 / fallback modules may rely on: nothing 64-bit.
    Capabilities::empty()
}

#[test]
fn modules_without_int64_validate_with_no_extra_capabilities() {
    for (label, src) in shaders::all_sources() {
        if label.starts_with("vg_sw_raster") || label.contains("(bindless)") {
            continue; // u64 atomics / binding arrays need capabilities, see below
        }
        validate(label, &src, base_caps()).unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn sw_raster_requires_exactly_the_int64_min_max_capabilities() {
    for clip in [false, true] {
        let src = shaders::sw_raster_source(clip);
        // Not valid without the capabilities...
        assert!(validate("sw", &src, base_caps()).is_err());
        // ...valid with MIN_MAX only (no ALL_OPS: the atomicMax result is unused).
        let caps = Capabilities::SHADER_INT64 | Capabilities::SHADER_INT64_ATOMIC_MIN_MAX;
        validate("sw", &src, caps).unwrap_or_else(|e| panic!("{e}"));
        // And with everything.
        validate("sw", &src, Capabilities::all()).unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn all_modules_validate_with_all_capabilities() {
    for (label, src) in shaders::all_sources() {
        validate(label, &src, Capabilities::all()).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// Several depth maps in one pass: valid with the clip distances it asks the device for, and only
/// then.
#[test]
fn the_tiles_of_a_depth_map_need_clip_distances_alone() {
    let expanded = helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::Expanded,
        max_textures: 11,
    };
    for src in [
        shaders::depth_solid_source(true),
        shaders::depth_masked_source(expanded, true),
    ] {
        assert!(validate("tiles", &src, base_caps()).is_err());
        let module =
            validate("tiles", &src, Capabilities::CLIP_DISTANCES).unwrap_or_else(|e| panic!("{e}"));
        assert!(module
            .entry_points
            .iter()
            .any(|e| e.name == "vs_depth_tiles"));
    }
}

#[test]
fn entry_points_exist() {
    let expect = [
        ("vg_hw_raster", vec!["vs_main", "fs_main"]),
        ("vg_sw_raster", vec!["sw_raster_main"]),
        ("vg_sw_bin", vec!["sw_bin_main"]),
        ("vg_tile_raster", vec!["tile_raster_main"]),
        (
            "vg_hw_raster_masked (bindless)",
            vec!["vs_masked", "fs_masked"],
        ),
        (
            "vg_hw_raster_masked (expanded)",
            vec!["vs_masked", "fs_masked"],
        ),
        (
            "vg_sw_raster_masked (bindless)",
            vec!["sw_raster_masked_main"],
        ),
        (
            "vg_sw_raster_masked (expanded)",
            vec!["sw_raster_masked_main"],
        ),
        (
            "vg_depth_masked (bindless)",
            vec!["vs_masked", "fs_depth_masked"],
        ),
        (
            "vg_depth_masked (expanded)",
            vec!["vs_masked", "fs_depth_masked"],
        ),
    ];
    for (label, src) in shaders::all_sources() {
        let m = validate(label, &src, Capabilities::all()).unwrap();
        let names: Vec<_> = m.entry_points.iter().map(|e| e.name.as_str()).collect();
        // A chain-clipped variant has its module's entry points.
        let module = label.trim_end_matches(" (chain clip)");
        for want in &expect.iter().find(|(l, _)| *l == module).unwrap().1 {
            assert!(names.contains(want), "{label} lacks {want}: {names:?}");
        }
    }
}

/// The WGSL structs the CPU mirrors rely on keep their sizes.
#[test]
fn abi_struct_sizes_match() {
    use helio_pass_vg_raster::abi::*;
    // Composed as the pipelines compose it: the scene bindings call into decode and skin.
    let src = format!(
        "{}\n{}\n{}\n{}\n{}\n@compute @workgroup_size(1) fn main() {{}}",
        shaders::FORMAT,
        shaders::scene_bindings(),
        shaders::decode_bindings(),
        shaders::DECODE,
        shaders::SKIN
    );
    let module = validate("abi", &src, Capabilities::all()).unwrap();
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let size = |name: &str| {
        let (h, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .unwrap();
        layouter[h].size as usize
    };
    assert_eq!(
        size("VgVisibleCluster"),
        std::mem::size_of::<helio_vg_format::GpuVisibleCluster>()
    );
    assert_eq!(size("VgObject") as u64, OBJECT_STRIDE);
    assert_eq!(
        size("VgInstanceContext"),
        std::mem::size_of::<helio_vg_format::GpuVgInstanceContext>()
    );
    assert_eq!(
        size("VgRasterParams"),
        std::mem::size_of::<VgRasterParams>()
    );
    assert_eq!(
        // The prelude's camera, which the bindings use.
        size("Camera"),
        std::mem::size_of::<helio_core::GpuCameraUniforms>()
    );
}

/// The workgroup memory of every kernel fits the smallest limit a device may have
/// (wgpu's default max_compute_workgroup_storage_size, 16384 bytes): the kernels that hold a
/// cluster keep its vertices and one placement a part there.
#[test]
fn workgroup_memory_fits_the_default_limit() {
    for (label, src) in shaders::all_sources() {
        let module = validate(label, &src, Capabilities::all()).unwrap_or_else(|e| panic!("{e}"));
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
            .map(|(_, v)| layouter[v.ty].size)
            .sum();
        assert!(bytes <= 16384, "{label}: {bytes} bytes of workgroup memory");
        // The kernels that hold a cluster carry the part placements.
        let holds_a_cluster = label.starts_with("vg_sw_raster") || label.starts_with("vg_sw_bin");
        let mut names = module
            .global_variables
            .iter()
            .filter_map(|(_, v)| v.name.as_deref());
        assert_eq!(
            names.any(|name| name == "sh_part_place"),
            holds_a_cluster,
            "{label}"
        );
    }
}

/// The 64-bit software kernels sum their tile counters in workgroup memory (`vg_tile_count.wgsl`)
/// and walk integer triangles by stepping their edge values; the binner and the tiled kernel carry
/// neither, and no kernel adds to the global counter once a triangle and tile except through the
/// block's overflow path.
#[test]
fn the_64_bit_software_kernels_aggregate_their_tile_counters() {
    for (label, src) in shaders::all_sources() {
        let module = validate(label, &src, Capabilities::all()).unwrap_or_else(|e| panic!("{e}"));
        let mut names = module
            .global_variables
            .iter()
            .filter_map(|(_, v)| v.name.as_deref());
        let fns: Vec<_> = module
            .functions
            .iter()
            .filter_map(|(_, f)| f.name.as_deref())
            .collect();
        let is_64 = label.starts_with("vg_sw_raster");
        assert_eq!(names.any(|name| name == "sh_tc"), is_64, "{label}");
        assert_eq!(fns.contains(&"vg_tc_flush"), is_64, "{label}");
        // The walk is defined for every module that includes the common file; the 64-bit kernels
        // are the ones that call it.
        if is_64 {
            assert!(fns.contains(&"vg_int_walk_cover"), "{label}");
        }
    }
    // The block's size is the one the flush covers: 4 x 4 tiles, two words each.
    assert!(shaders::TILE_COUNT.contains("const VG_TC_SPAN: i32 = 4;"));
    assert!(shaders::TILE_COUNT.contains("array<atomic<u32>, 32>"));
}

/// Every kernel reads its instances through the one context accessor (the cull's row, else the
/// object row: helio_vg_format::instance_context_wgsl), bound at group 0 binding 9.
#[test]
fn every_scene_kernel_binds_the_instance_contexts() {
    for (label, src) in shaders::all_sources() {
        let module = validate(label, &src, Capabilities::all()).unwrap_or_else(|e| panic!("{e}"));
        let contexts = module
            .global_variables
            .iter()
            .find(|(_, v)| v.name.as_deref() == Some("vg_contexts"))
            .unwrap_or_else(|| panic!("{label}: no vg_contexts"))
            .1;
        let binding = contexts.binding.as_ref().expect("bound");
        assert_eq!((binding.group, binding.binding), (0, 9), "{label}");
        assert!(
            module
                .functions
                .iter()
                .any(|(_, f)| f.name.as_deref() == Some("vg_context")),
            "{label}"
        );
    }
}
