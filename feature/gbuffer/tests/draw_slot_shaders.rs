//! Every drawer's WGSL reads its draw slot at `helio_mesh_api::DRAW_SLOT_LOCATION`
//! and its pool vertex at `helio_mesh_api::DRAW_VERTEX_LOCATION`.

mod tests {
    /// Every GPU-driven vertex shader takes its slot from the vertex buffer,
    /// and its pool vertex too: `@builtin(instance_index)` ignores
    /// `first_instance` in DX12 indirect draws, `@builtin(vertex_index)`
    /// ignores `base_vertex`. Drawers outside this repo check their own
    /// shaders against [`helio_mesh_api::draw_slots::DRAW_SLOT_LOCATION`].
    #[test]
    fn gpu_driven_vertex_shaders_read_the_slot_attribute() {
        let sources = [
            ("gbuffer", helio_pass_gbuffer::GBUFFER_PROGRAM),
            (
                "forward lit",
                include_str!("../../forward/shaders/forward_lit.wgsl"),
            ),
            ("shadow", include_str!("../../shadow/shaders/shadow.wgsl")),
            (
                "selection mask",
                include_str!("../shaders/selection_mask.wgsl"),
            ),
            (
                "shadow transmittance",
                include_str!("../../shadow/shaders/shadow_transmittance.wgsl"),
            ),
            (
                "transparent",
                include_str!("../../transparent/shaders/transparent.wgsl"),
            ),
        ];
        let slot = helio_mesh_api::draw_slots::DRAW_SLOT_LOCATION;
        let vertex = helio_mesh_api::draw_slots::DRAW_VERTEX_LOCATION;
        let slot = format!("@location({slot})");
        let vertex = format!("@location({vertex})");
        for (name, source) in sources {
            let code: String = source
                .lines()
                .map(|line| line.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                !code.contains("builtin(instance_index)"),
                "{name}: reads @builtin(instance_index)"
            );
            assert!(
                !code.contains("builtin(vertex_index)"),
                "{name}: reads @builtin(vertex_index)"
            );
            for attribute in [&slot, &vertex] {
                assert!(code.contains(attribute), "{name}: has no {attribute} input");
            }
        }
    }
}
