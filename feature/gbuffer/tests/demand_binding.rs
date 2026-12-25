//! Where the programs of this crate declare the texture-demand buffer and the
//! feedback guard's inputs: the feedback pass's group puts them
//! (`MaterialBindingConfig::demand_binding`, `feedback_depth_binding`,
//! `feedback_params_binding` after the table's own bindings), and a shading
//! pass declares none.

use helio_mats::{declared_demand_binding, MaterialBindingConfig, MaterialBindingMode};

fn binding_of(source: &str, name: &str) -> Option<u32> {
    let line = source.lines().find(|line| line.contains(name))?;
    let open = line.find("@binding(")? + "@binding(".len();
    line[open..][..line[open..].find(')')?].trim().parse().ok()
}

#[test]
fn gbuffer_declares_the_feedback_bindings_where_the_layout_binds_them() {
    let source = include_str!("../shaders/gbuffer.wgsl");
    let bindless = MaterialBindingConfig {
        mode: MaterialBindingMode::BindingArray,
        max_textures: 4,
    };
    let expanded = MaterialBindingConfig {
        mode: MaterialBindingMode::Expanded,
        max_textures: 4,
    };
    let written = bindless.lower_scene_texture_table(source);
    // As written (the binding-array form).
    assert_eq!(
        declared_demand_binding(&written),
        Some((1, bindless.demand_binding(2)))
    );
    assert_eq!(
        binding_of(&written, "var texture_feedback_depth:"),
        Some(bindless.feedback_depth_binding(2))
    );
    assert_eq!(
        binding_of(&written, "var<storage, read> texture_feedback:"),
        Some(bindless.feedback_params_binding(2))
    );
    // Lowered for the expanded table, the declarations move with the layout.
    let lowered = expanded.lower_scene_texture_table(source);
    assert_eq!(
        declared_demand_binding(&lowered),
        Some((1, expanded.demand_binding(2)))
    );
    assert_eq!(
        binding_of(&lowered, "var texture_feedback_depth:"),
        Some(expanded.feedback_depth_binding(2))
    );
    assert_eq!(
        binding_of(&lowered, "var<storage, read> texture_feedback:"),
        Some(expanded.feedback_params_binding(2))
    );
}

#[test]
fn a_shading_program_declares_nothing_to_record_with() {
    // The shadow depth program and the G-buffer's shading role: a shader with a
    // storage write has side effects, which switches off early depth rejection.
    for source in [
        helio_mats::without_texture_demand(include_str!("../shaders/depth_material.wgsl")),
        helio_mats::without_texture_demand(include_str!("../shaders/gbuffer.wgsl")),
    ] {
        assert_eq!(declared_demand_binding(&source), None);
        assert!(!source.contains("texture_feedback_depth:"));
        assert!(!source.contains("atomic<u32>"));
    }
    assert_eq!(
        declared_demand_binding(include_str!("../shaders/depth_material.wgsl")),
        None
    );
}
