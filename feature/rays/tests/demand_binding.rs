//! The `texture_demand` binding each shader of this crate declares is where
//! the crate's layout puts the demand buffer
//! (`MaterialBindingConfig::demand_binding` after the table's own bindings).

use helio_mats::{declared_demand_binding, MaterialBindingConfig, MaterialBindingMode};

#[test]
fn mesh_hit_surface_declares_the_demand_buffer_where_the_layout_binds_it() {
    let source = include_str!("../shaders/mesh_hit_surface.wgsl");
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
    // Lowered for the expanded table, the declaration moves with the layout.
    let lowered = expanded.lower_scene_texture_table(source);
    assert_eq!(
        declared_demand_binding(&lowered),
        Some((1, expanded.demand_binding(2)))
    );
}
