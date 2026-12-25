//! Where the transparent program declares the texture-demand buffer and the
//! feedback guard's inputs: the feedback pass's group puts them
//! (`MaterialBindingConfig::demand_binding`, `feedback_depth_binding`,
//! `feedback_params_binding` after the table's own bindings, which start at 7
//! here), and the accumulation (the shading role) declares none, so its
//! fragment stage stays within WebGPU's default of 8 storage buffers.

use helio_mats::{declared_demand_binding, MaterialBindingConfig, MaterialBindingMode};

fn binding_of(source: &str, name: &str) -> Option<u32> {
    let line = source.lines().find(|line| line.contains(name))?;
    let open = line.find("@binding(")? + "@binding(".len();
    line[open..][..line[open..].find(')')?].trim().parse().ok()
}

#[test]
fn transparent_declares_the_feedback_bindings_where_the_layout_binds_them() {
    let source = include_str!("../shaders/transparent.wgsl");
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
        Some((1, bindless.demand_binding(7)))
    );
    assert_eq!(
        binding_of(&written, "var texture_feedback_depth:"),
        Some(bindless.feedback_depth_binding(7))
    );
    assert_eq!(
        binding_of(&written, "var<storage, read> texture_feedback:"),
        Some(bindless.feedback_params_binding(7))
    );
    // Lowered for the expanded table, the declarations move with the layout.
    let lowered = expanded.lower_scene_texture_table(source);
    assert_eq!(
        declared_demand_binding(&lowered),
        Some((1, expanded.demand_binding(7)))
    );
    assert_eq!(
        binding_of(&lowered, "var texture_feedback_depth:"),
        Some(expanded.feedback_depth_binding(7))
    );
    assert_eq!(
        binding_of(&lowered, "var<storage, read> texture_feedback:"),
        Some(expanded.feedback_params_binding(7))
    );
}

#[test]
fn the_accumulation_declares_nothing_to_record_with() {
    let program = helio_mats::without_texture_demand(include_str!("../shaders/transparent.wgsl"));
    assert_eq!(declared_demand_binding(&program), None);
    assert!(!program.contains("texture_feedback_depth:"));
    assert!(!program.contains("atomic<u32>"));
}
