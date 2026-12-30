//! The GPU half of an impostor bake: the atlas's views traced against the mesh
//! in compute (`bake_trace.wgsl`), and the materials of their hits evaluated
//! as the drawers evaluate them ([`helio_mats::compute`]).
//!
//! Whoever prepares an atlas makes a [`BakeJob`] of the mesh once, queues the
//! atlas's texels on an [`ImpostorRuntime`](crate::ImpostorRuntime) of its own
//! a [`BakeBatch`] at a time, and drives a [`Baker`] on its own thread. The
//! baker traces them once every program they name has compiled, reading the
//! textures as they are resident, and answers each with its texels and the
//! texture levels the reads wanted ([`BakeAnswer`]). Whether the resident
//! textures were fine enough is the caller's to judge: the baker knows no
//! streaming. No renderer's graph bakes.

mod baker;
mod job;

pub use baker::{Baker, BATCHES_PER_SUBMISSION, MAX_BATCHES_PER_SUBMISSION};
pub use job::{cutout_layers, BakeAnswer, BakeBatch, BakeDemand, BakeJob, BakeSlot, MAX_LAYERS};

use bytemuck::{Pod, Zeroable};
use helio_mats::compute::MaterialKernel;

/// A hit as the materials' kernel reads it (`bake_trace.wgsl` writes it).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BakePoint {
    pub position: [f32; 3],
    /// The material's row of the scene's `materials`.
    pub material: u32,
    /// The shading normal, towards where the ray came from.
    pub normal: [f32; 3],
    /// An index of the batch's programs.
    pub program: u32,
    /// The tangent and the bitangent's sign.
    pub tangent: [f32; 4],
    /// The ray's direction.
    pub direction: [f32; 3],
    pub ray: u32,
    pub uv: [f32; 2],
    /// How far `uv` moves across the ray's share of the view, two ways.
    pub duv_dx: [f32; 2],
    pub duv_dy: [f32; 2],
    pub t: f32,
    pub triangle: u32,
    /// The mesh's vertex colour there, linear.
    pub color: [f32; 4],
}

/// What a material is at a [`BakePoint`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BakeResult {
    pub albedo: [f32; 3],
    /// 0 where the material has no surface there.
    pub opaque: u32,
    pub normal: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub transmission: f32,
    /// The radiance it gives off: rg, then b, as half floats.
    pub emissive: [u32; 2],
    /// What the light it lets through has over `albedo * transmission`.
    pub through_shift: [f32; 3],
    /// `transmission` times the share of that light that follows its direction.
    pub directional: f32,
}

const _: () = assert!(std::mem::size_of::<BakePoint>() == 112);
const _: () = assert!(std::mem::size_of::<BakeResult>() == 64);

const TRACE_SHADER: &str = include_str!("../../shaders/bake_trace.wgsl");
/// The snippets the tracing shader is compiled with.
const TRACE_SNIPPETS: [helio_core::shader::ShaderSnippet; 1] = [helio_mesh_api::CROWN_SKY_SNIPPET];
const SURFACE_SHADER: &str = include_str!("../../shaders/bake_surface.wgsl");

/// The bake's hits as a material evaluation's kernel and points.
pub const BAKE_KERNEL: MaterialKernel = MaterialKernel {
    label: "Impostor bake surfaces",
    program: SURFACE_SHADER,
    entry: "impostor_bake_surface",
    snippets: &[],
    points: include_str!("../../shaders/bake_points.wgsl"),
    point_snippets: &[],
    variants: &[&[("MATERIAL_SURFACE_DIFFUSE", 0.0)]],
};

/// The tracing shader, for validation.
pub fn trace_source() -> std::borrow::Cow<'static, str> {
    helio_core::shader::resolve_with(TRACE_SHADER, &TRACE_SNIPPETS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(name: &str, text: &str) -> wgpu::naga::Module {
        let module = wgpu::naga::front::wgsl::parse_str(text)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(text)));
        module
    }

    /// The structs the shaders read are the ones declared here.
    fn spans(name: &str, module: &wgpu::naga::Module, expected: &[(&str, usize)]) {
        for &(struct_name, size) in expected {
            let span = module.types.iter().find_map(|(_, t)| match t.inner {
                wgpu::naga::TypeInner::Struct { span, .. }
                    if t.name.as_deref() == Some(struct_name) =>
                {
                    Some(span as usize)
                }
                _ => None,
            });
            assert_eq!(span, Some(size), "{name}: {struct_name}");
        }
    }

    #[test]
    fn the_tracing_shader_is_valid_and_shares_the_layouts() {
        let module = validate("bake_trace", &trace_source());
        spans(
            "bake_trace",
            &module,
            &[
                ("BakePoint", std::mem::size_of::<BakePoint>()),
                ("BakeResult", std::mem::size_of::<BakeResult>()),
                ("Texel", std::mem::size_of::<helio_impostor_bake::Texel>()),
                ("BakeParams", baker::PARAMS_BYTES),
                ("Sample", baker::SAMPLE_BYTES as usize),
                ("QueueEntry", baker::QUEUE_BYTES as usize),
            ],
        );
    }

    #[test]
    fn every_material_class_composes_into_the_bake_kernel() {
        use helio_mats::{MaterialBindingConfig, MaterialBindingMode};
        let mut registry = helio_mats::RadiantTemplateRegistry::new();
        for (name, source) in [
            ("opal", helio_mats::templates::OPAL),
            ("glass", helio_mats::templates::GLASS),
            ("water", helio_mats::templates::WATER),
        ] {
            registry.register_str(name, source.to_string());
        }
        for binding in [
            MaterialBindingConfig {
                mode: MaterialBindingMode::BindingArray,
                max_textures: 256,
            },
            MaterialBindingConfig {
                mode: MaterialBindingMode::Expanded,
                max_textures: 16,
            },
        ] {
            for class in registry.keys() {
                let template = registry.get(class).unwrap();
                let text = helio_mats::compute::kernel_source(&BAKE_KERNEL, template, "", binding);
                for implicit in ["textureSample(", "dpdx(", "dpdy(", "fwidth("] {
                    assert!(
                        !text.contains(implicit),
                        "{}: {implicit} left",
                        template.name
                    );
                }
                let module = validate(&template.name, &text);
                assert!(module
                    .entry_points
                    .iter()
                    .any(|e| e.name == BAKE_KERNEL.entry));
                spans(
                    &template.name,
                    &module,
                    &[
                        ("BakePoint", std::mem::size_of::<BakePoint>()),
                        ("BakeResult", std::mem::size_of::<BakeResult>()),
                    ],
                );
            }
        }
        validate("bins", &helio_mats::compute::binning_source(&BAKE_KERNEL));
    }
}
