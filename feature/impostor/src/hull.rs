//! Builds an atlas's near hulls ([`impostor_hull_build.wgsl`]): per level and
//! per square block of 2 to 4 views, the vertices of the 13-direction polytope
//! holding every surface a march of those views can return. The drawer draws
//! the outline of the block the instance's pixels can pick in place of the
//! mesh box (`impostors.near_hull`). Built once per atlas on the GPU when its
//! texels are all up, from the texels the sampler reads, so no atlas is baked
//! again. Memory per atlas is [`hull_bytes`].

use helio_core::shader::deferred::DeferredCompute;
use helio_core::ComputeCmds;

use crate::{AtlasGpu, VIEWS_WGSL};

/// Levels that have hulls (`IMPOSTOR_HULL_LEVELS`); coarser ones draw the box.
pub(crate) const LEVELS: u32 = 3;
/// Block sizes (`IMPOSTOR_HULL_BLOCKS`), from 2 views a side.
pub(crate) const BLOCKS: u32 = 3;
/// Vertices a polytope can hold (`IMPOSTOR_HULL_VERTICES`): a 26-facet
/// polytope has at most 48.
pub(crate) const VERTICES: u32 = 48;
/// Words of a polytope: its vertex count and three per vertex.
pub(crate) const WORDS: u32 = 1 + 3 * VERTICES;
const NORMALS: u64 = 26;
const WORKGROUP: u32 = 64;

/// Bytes of the hulls of an atlas of `grid` views a side: a flag word, then
/// [`WORDS`] a level, block size and corner cell.
pub fn hull_bytes(grid: u32) -> u64 {
    4 * (1 + u64::from(WORDS) * u64::from(LEVELS * BLOCKS) * u64::from(grid) * u64::from(grid))
}

/// The layout of the drawer's bind group of one atlas's hulls (group 2).
pub fn hull_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Impostor Near Hull"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

/// The hull builder of one device.
pub struct HullBuilder {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// `cs_clear`, `cs_supports`, `cs_polytopes`.
    pipelines: [DeferredCompute; 3],
}

impl HullBuilder {
    pub fn source() -> String {
        format!(
            "{VIEWS_WGSL}\n{}",
            include_str!("../shaders/impostor_hull_build.wgsl")
        )
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let written = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Hull Build"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(2, buffer(written)),
                entry(3, buffer(written)),
                entry(
                    4,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let source = Self::source();
        let module =
            helio_core::shader::module_with(device, "Impostor Hull Build", source.as_str(), &[]);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Hull Build"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ["cs_clear", "cs_supports", "cs_polytopes"].map(|entry| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
        // As the atlas's own, so that the build reads what the march reads.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Impostor Hull Build"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout,
            sampler,
            pipelines,
        }
    }

    /// Records `gpu`'s hulls, unless they were recorded before (by any renderer
    /// on the device). `gpu`'s texels must all be up
    /// ([`AtlasGpu::is_complete`]). True when it recorded.
    pub fn record(
        &self,
        device: &wgpu::Device,
        pass: &mut ComputeCmds<'_>,
        gpu: &AtlasGpu,
    ) -> bool {
        let desc = gpu.desc();
        let Some(hulls) = gpu.claim_hull(device, hull_bytes(desc.grid)) else {
            return false;
        };
        let views = u64::from(desc.grid) * u64::from(desc.grid);
        let supports = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Impostor Hull Supports"),
            size: 4 * NORMALS * views * u64::from(LEVELS),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let depth =
            gpu.textures()[helio_impostor_format::MAP_DEPTH].create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Impostor Hull Build"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu.uniform().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: supports.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hulls.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let views = desc.grid * desc.grid;
        let levels = desc.mips.min(LEVELS);
        let rows = levels * views * desc.frame[1];
        let dispatches = [
            (NORMALS as u32) * views * LEVELS,
            rows,
            LEVELS * BLOCKS * views,
        ];
        pass.set_bind_group(0, &group, &[]);
        for (pipeline, count) in self.pipelines.iter().zip(dispatches) {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(count.div_ceil(WORKGROUP), 1, 1);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wgsl_declares_the_layout_the_buffer_is_sized_by() {
        for declared in [
            format!("const IMPOSTOR_HULL_LEVELS: u32 = {LEVELS}u;"),
            format!("const IMPOSTOR_HULL_BLOCKS: u32 = {BLOCKS}u;"),
            format!("const IMPOSTOR_HULL_VERTICES: u32 = {VERTICES}u;"),
            format!("const IMPOSTOR_HULL_WORDS: u32 = {WORDS}u;"),
        ] {
            assert!(VIEWS_WGSL.contains(&declared), "{declared}");
        }
        // Grid 12: a flag word, then 3 levels of 3 block sizes of 144 cells.
        assert_eq!(hull_bytes(12), 4 * (1 + 145 * 9 * 144));
    }
}
