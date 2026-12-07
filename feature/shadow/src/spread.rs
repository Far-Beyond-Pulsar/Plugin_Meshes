//! A static layer too costly to redraw in one frame, redrawn over several.
//!
//! A face whose casters hold more triangles than the budget
//! (`ShadowBudget::static_triangles_per_frame`) is never redrawn in place once
//! it holds a shadow. Its published matrix and static tile stay as they are
//! while the new depth is built in a back tile, against a copy of the matrix
//! taken when the redraw began: each frame draws the casters of one slice (a
//! hash of the caster, so the slices partition them whatever order the list is
//! in). Depth testing makes the union of the slices the depth of the whole
//! list, bit for bit; the back tile has the viewport of the atlas tile, so
//! rasterisation is the same. When the last slice is drawn, the back tile
//! replaces the atlas tile, the frozen matrix is published and the dynamic
//! layer is redrawn against it, in one frame.
//!
//! Meanwhile the dynamic layer is drawn against the published matrix, so both
//! layers a receiver reads agree (`retire.wgsl`, the held and swapped modes).
//! If the light's matrix moved on during the redraw, the face stays dirty and
//! the next redraw follows.

use crate::caster_cull::CasterCull;

/// Slices a redraw is cut into at most.
const MAX_SLICES: u32 = 64;
/// Bytes of one face's row in the shadow matrices.
pub(crate) const MATRIX_ROW: u64 = 96;

/// How many slices a face of `triangles` takes under a budget of `limit`
/// triangles a frame; 1: it is redrawn in place.
pub(crate) fn slices(triangles: u64, limit: u64) -> u32 {
    if limit == 0 {
        return 1;
    }
    triangles.div_ceil(limit).clamp(1, u64::from(MAX_SLICES)) as u32
}

/// What a redraw began from: the face counts as drawn at these once swapped in.
#[derive(Clone, Copy)]
pub(crate) struct Began {
    pub face: usize,
    pub owner: u32,
    pub tile: helio_light_api::ShadowTile,
    pub static_generation: u64,
    pub light_generation: u64,
    pub material_epoch: u64,
}

/// The redraw in progress.
#[derive(Clone, Copy)]
pub(crate) struct Redraw {
    pub began: Began,
    pub slices: u32,
    /// The next slice to draw.
    pub next: u32,
}

struct Back {
    view: wgpu::TextureView,
    group: wgpu::BindGroup,
    extent: [u32; 2],
}

pub(crate) struct Spread {
    pub active: Option<Redraw>,
    /// The frozen matrices, one row a face as in the shadow matrices; only the
    /// face being redrawn is current.
    pub matrices: wgpu::Buffer,
    /// The culled list of the slice being drawn, over `matrices`.
    pub cull: CasterCull,
    back: Option<Back>,
    blit: helio_core::shader::DeferredRender,
    blit_layout: wgpu::BindGroupLayout,
}

impl Spread {
    pub fn new(device: &wgpu::Device, faces: usize) -> Self {
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow/Spread blit BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let shader = helio_core::shader::module(
            device,
            "Shadow/Spread blit",
            helio_core::include_wgsl!("../shaders/spread_blit.wgsl"),
        );
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow/Spread blit PL"),
            bind_group_layouts: &[Some(&blit_layout)],
            immediate_size: 0,
        });
        let blit = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Shadow/Spread blit"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            active: None,
            matrices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Shadow/Spread matrices"),
                size: faces as u64 * MATRIX_ROW,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            cull: CasterCull::new(device, 1),
            back: None,
            blit,
            blit_layout,
        }
    }

    /// Makes the back tile reach the atlas tile `tile`, and returns its view.
    /// It spans from the atlas's origin to the tile's far corner, so the tile
    /// keeps its viewport, and only grows.
    pub fn back(
        &mut self,
        device: &wgpu::Device,
        tile: helio_light_api::ShadowTile,
    ) -> &wgpu::TextureView {
        let needed = [tile.x + tile.size, tile.y + tile.size];
        if self
            .back
            .as_ref()
            .is_none_or(|b| b.extent[0] < needed[0] || b.extent[1] < needed[1])
        {
            let held = self.back.as_ref().map_or([0; 2], |b| b.extent);
            let extent = [needed[0].max(held[0]), needed[1].max(held[1])];
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Shadow back tile"),
                    size: wgpu::Extent3d {
                        width: extent[0],
                        height: extent[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadow/Spread blit group"),
                layout: &self.blit_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            self.back = Some(Back {
                view,
                group,
                extent,
            });
        }
        &self.back.as_ref().expect("just made").view
    }

    /// Writes the back tile's texels of `tile` into `atlas`.
    pub fn swap_in(
        &self,
        cmds: &mut helio_core::CommandRecorder<'_>,
        atlas: &wgpu::TextureView,
        tile: helio_light_api::ShadowTile,
    ) {
        let Some(back) = self.back.as_ref() else {
            return;
        };
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Shadow/Spread swap"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: atlas,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            tile.x as f32,
            tile.y as f32,
            tile.size as f32,
            tile.size as f32,
            0.0,
            1.0,
        );
        pass.set_pipeline(&self.blit);
        pass.set_bind_group(0, &back.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_follow_the_budget() {
        assert_eq!(slices(1000, 0), 1);
        assert_eq!(slices(0, 100), 1);
        assert_eq!(slices(100, 100), 1);
        assert_eq!(slices(101, 100), 2);
        assert_eq!(slices(u64::MAX, 100), MAX_SLICES);
    }
}
