//! Builds an atlas's occupancy ([`impostor_tiles.wgsl`]): a bit a 32nd of
//! each view's frame, per level, set where the atlas has coverage a march
//! could meet. The march skips a ray whose span passes only empty tiles, so an
//! atlas's misses cost a few buffer reads instead of its depth samples. Built
//! once per atlas on the GPU when its texels are all up, from the texels the
//! sampler reads; until then the march skips nothing.

use helio_core::shader::deferred::DeferredCompute;
use helio_core::ComputeCmds;

use crate::{AtlasGpu, VIEWS_WGSL};

/// Tiles across and up a view's frame (`IMPOSTOR_TILE_SIDE`).
pub(crate) const TILE_SIDE: u32 = 32;

/// Words of a level, view and tile row: the occupancy, and two of depth
/// ranges (`impostor_tile_depth`).
const ROW_WORDS: u64 = 3;

/// Bytes of the occupancy of an atlas of `grid` views a side and `mips`
/// levels: a flag word, then a row word per level, view and tile row, then
/// the rows' depth ranges.
pub(crate) fn tile_bytes(grid: u32, mips: u32) -> u64 {
    4 * (1 + ROW_WORDS * u64::from(mips) * u64::from(grid) * u64::from(grid) * u64::from(TILE_SIDE))
}

/// Invocations of one workgroup.
const WORKGROUP: u32 = 64;

/// The occupancy builder of one device.
pub struct TileBuilder {
    layout: wgpu::BindGroupLayout,
    pipeline: DeferredCompute,
}

impl TileBuilder {
    pub fn source() -> String {
        format!(
            "{VIEWS_WGSL}\n{}",
            include_str!("../shaders/impostor_tiles.wgsl")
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Tiles"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });
        let source = Self::source();
        let module =
            helio_core::shader::module_with(device, "Impostor Tiles", source.as_str(), &[]);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Tiles"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Impostor Tiles"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_tiles"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        Self { layout, pipeline }
    }

    /// Records `gpu`'s occupancy, unless it was recorded before (by any
    /// renderer on the device). `gpu`'s texels must all be up
    /// ([`AtlasGpu::is_complete`]); they reach the device with the queue's next
    /// submission, before this recording runs. True when it recorded.
    pub fn record(
        &self,
        device: &wgpu::Device,
        pass: &mut ComputeCmds<'_>,
        gpu: &AtlasGpu,
    ) -> bool {
        if !gpu.claim_tiles() {
            return false;
        }
        let depth =
            gpu.textures()[helio_impostor_format::MAP_DEPTH].create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Impostor Tiles"),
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
                    resource: gpu.tiles().as_entire_binding(),
                },
            ],
        });
        let desc = gpu.desc();
        let rows = desc.mips * desc.grid * desc.grid * TILE_SIDE;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(rows.div_ceil(WORKGROUP), 1, 1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wgsl_declares_the_tile_side_and_the_buffer_holds_every_row() {
        assert!(VIEWS_WGSL.contains(&format!("const IMPOSTOR_TILE_SIDE: u32 = {TILE_SIDE}u;")));
        assert!(VIEWS_WGSL.contains("const IMPOSTOR_TILE_SEGMENT: u32 = 8u;"));
        // Flag word, then 2 levels of 9 views of 32 rows, three words a row.
        assert_eq!(tile_bytes(3, 2), 4 * (1 + 3 * 2 * 9 * 32));
    }
}
