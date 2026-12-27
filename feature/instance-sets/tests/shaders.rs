//! The sets' shaders parse and validate as they are compiled, and their rows
//! are laid out as Rust writes them.

use helio_core::shader::resolve_with;
use helio_pass_instance_sets::{cull, shadow};

fn parse(name: &str, source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    module
}

fn entries(module: &naga::Module) -> Vec<&str> {
    module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect()
}

/// The byte size of a struct and each member's offset.
fn layout(module: &naga::Module, name: &str) -> (u32, Vec<(String, u32)>) {
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no {name}"));
    let naga::TypeInner::Struct { members, .. } = &ty.inner else {
        panic!("{name} is no struct")
    };
    let members = members
        .iter()
        .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
        .collect();
    (layouter[handle].size, members)
}

#[test]
fn the_view_stages_validate() {
    let module = parse("sets_cull", &resolve_with(cull::SOURCE, &cull::SNIPPETS));
    assert_eq!(
        entries(&module),
        [
            "cs_cells",
            "cs_args",
            "cs_instances",
            "cs_late",
            "cs_admit",
            "cs_layout",
            "cs_rows"
        ]
    );
}

#[test]
fn the_shadow_stages_validate() {
    let module = parse(
        "sets_shadow",
        &resolve_with(shadow::SOURCE, &shadow::SNIPPETS),
    );
    let (size, members) = layout(&module, "Faces");
    let at = |name: &str| {
        members
            .iter()
            .find(|(member, _)| member == name)
            .expect("a member")
            .1 as usize
    };
    assert_eq!(size as usize, std::mem::size_of::<shadow::Faces>());
    assert_eq!(at("faces"), std::mem::offset_of!(shadow::Faces, faces));
    assert_eq!(at("draws"), std::mem::offset_of!(shadow::Faces, draws));
    assert_eq!(at("entries"), std::mem::offset_of!(shadow::Faces, entries));
    assert_eq!(
        at("min_texels_local"),
        std::mem::offset_of!(shadow::Faces, min_texels_local)
    );
    assert_eq!(at("share"), std::mem::offset_of!(shadow::Faces, share));
    assert_eq!(at("each"), std::mem::offset_of!(shadow::Faces, each));
}

#[test]
fn rows_are_laid_out_as_they_are_written() {
    use helio_mesh_api::instance_set_rows::*;
    use std::mem::{offset_of, size_of};
    let module = parse("sets_cull", &resolve_with(cull::SOURCE, &cull::SNIPPETS));
    let same = |name: &str, size: usize, offsets: &[(&str, usize)]| {
        let (wgsl, members) = layout(&module, name);
        assert_eq!(wgsl as usize, size, "{name}");
        for (member, offset) in offsets {
            let held = members
                .iter()
                .find(|(name, _)| name == member)
                .unwrap_or_else(|| panic!("{name}.{member}"));
            assert_eq!(held.1 as usize, *offset, "{name}.{member}");
        }
    };
    same(
        "Params",
        size_of::<cull::Params>(),
        &[
            ("cells", offset_of!(cull::Params, cells)),
            ("planes", offset_of!(cull::Params, planes)),
            ("height", offset_of!(cull::Params, height)),
            ("flags", offset_of!(cull::Params, flags)),
            ("queue", offset_of!(cull::Params, queue)),
        ],
    );
    same(
        "MeshSetCell",
        size_of::<MeshSetCell>(),
        &[
            ("lo", 0),
            ("first", offset_of!(MeshSetCell, first)),
            ("hi", offset_of!(MeshSetCell, max)),
            ("count", offset_of!(MeshSetCell, count)),
            ("reach", offset_of!(MeshSetCell, reach)),
            ("owner", offset_of!(MeshSetCell, set)),
        ],
    );
    same(
        "MeshSetRow",
        size_of::<MeshSetRow>(),
        &[
            ("object", 0),
            ("prev_object", offset_of!(MeshSetRow, prev_object)),
            ("mesh_min", offset_of!(MeshSetRow, mesh_min)),
            ("flags", offset_of!(MeshSetRow, flags)),
            ("mesh_max", offset_of!(MeshSetRow, mesh_max)),
            ("asset_slot", offset_of!(MeshSetRow, asset_slot)),
            ("section_first", offset_of!(MeshSetRow, section_first)),
            ("section_count", offset_of!(MeshSetRow, section_count)),
            ("fade_start", offset_of!(MeshSetRow, fade_start)),
            ("draw_distance", offset_of!(MeshSetRow, draw_distance)),
            ("draw_first", offset_of!(MeshSetRow, draw_first)),
            ("triangles", offset_of!(MeshSetRow, triangles)),
            ("group", offset_of!(MeshSetRow, group)),
            ("proxy_texels", offset_of!(MeshSetRow, proxy_texels)),
        ],
    );
    same(
        "MeshSetDraw",
        size_of::<MeshSetDraw>(),
        &[
            ("draw", 0),
            ("first_index", offset_of!(MeshSetDraw, first_index)),
            ("index_count", offset_of!(MeshSetDraw, index_count)),
            ("base_vertex", offset_of!(MeshSetDraw, base_vertex)),
        ],
    );
    same(
        "MeshInstanceRecord",
        size_of::<helio_mesh_api::MeshInstanceRecord>(),
        &[],
    );
}
