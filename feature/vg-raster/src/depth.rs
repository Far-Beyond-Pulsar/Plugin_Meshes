//! Clusters into a depth map that is not the view's: a face of the lights' shadow atlas.
//!
//! The hardware tier's vertex programs ([`crate::shaders`]) over a cull's bins, drawn into a depth
//! pass the caller opened, with the depth test shadow maps use (nearer is less) and no colour. Both
//! faces of a triangle are drawn: what casts is the surface, not the side of it a light sees.
//!
//! Where the device cuts triangles at planes of the shader's own (`CLIP_DISTANCES`: every API but
//! DirectX 12), one draw serves the tiles of several views of the cull ([`VgDepthTile`],
//! [`VgDepthRaster::views`]); elsewhere a draw is of one view, in the viewport of its tile.

use crate::abi::{self, VgRasterParams};
use crate::pass::{
    bgl, bind, module, pipeline_layout_with_clip, storage_entry, uniform_entry, BIN_FIRST_LAYOUT,
};
use crate::shaders;
use helio_core::shader::DeferredRender;
use helio_vg_format::INST_VIEWS;

/// The depth format of the lights' shadow atlas.
pub const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// What [`VgDepthRaster::draw`] reads: the cull's results and the scene's rows, as
/// [`crate::VgRasterInputs`] has them.
pub struct VgDepthInputs<'a> {
    /// A camera a view of the cull.
    pub camera: &'a wgpu::Buffer,
    /// The draws' tiles: [`TILES_BYTES`] from the offset each is given ([`VgDepthRaster::draw`]).
    /// Not read by a raster of one view.
    pub tiles: &'a wgpu::Buffer,
    pub pages: &'a wgpu::Buffer,
    pub asset_quant: &'a wgpu::Buffer,
    pub visible: &'a wgpu::Buffer,
    pub vg_instances: &'a wgpu::Buffer,
    pub objects: &'a wgpu::Buffer,
    /// `vg_published_objects` and `vg_composed_parts` of the instances an owner published
    /// (`INST_PUBLISHED`, `INST_COMPOSED`: a plant's parts), as [`crate::VgRasterInputs`] has them.
    pub published: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    pub contexts: &'a wgpu::Buffer,
    pub poses: Option<&'a wgpu::Buffer>,
    /// The frame's coordinate spaces.
    pub spaces: &'a wgpu::Buffer,
    /// The object rows and part rows of the run's published instances; `None`: it has none.
    pub published_objects: Option<&'a wgpu::Buffer>,
    pub composed_parts: Option<&'a wgpu::Buffer>,
    pub materials: &'a wgpu::Buffer,
    pub textures: helio_mats::MaterialTextureBindings<'a>,
}

/// Where a view's square tile is in the depth map all of them share, as `vg_depth_tiles.wgsl` reads
/// it: a draw takes [`INST_VIEWS`] of them, by the view its instances name.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VgDepthTile([f32; 4]);

impl VgDepthTile {
    /// The tile whose corner is at texel (`x`, `y`), `size` texels wide, of a map of `width` by
    /// `height`.
    pub fn new([x, y, size]: [u32; 3], [width, height]: [u32; 2]) -> Self {
        let share = |of: u32| size as f32 / of as f32;
        let centre = |at: u32, of: u32| (2 * at + size) as f32 / of as f32 - 1.0;
        Self([
            share(width),
            share(height),
            centre(x, width),
            -centre(y, height),
        ])
    }
}

/// Bytes of a draw's tiles ([`VgDepthInputs::tiles`]).
pub const TILES_BYTES: u64 = INST_VIEWS as u64 * std::mem::size_of::<VgDepthTile>() as u64;

/// The bind groups of a frame's draws ([`VgDepthRaster::groups`]).
pub struct VgDepthGroups {
    scene: wgpu::BindGroup,
    alpha: wgpu::BindGroup,
}

/// The depth-only hardware raster.
pub struct VgDepthRaster {
    views: u32,
    solid: DeferredRender,
    masked: DeferredRender,
    scene_layout: wgpu::BindGroupLayout,
    alpha_layout: wgpu::BindGroupLayout,
    binding: helio_mats::MaterialBindingConfig,
    alpha: helio_core::gpu_cache::BindGroupSlot,
    scene: helio_core::gpu_cache::BindGroupSlot,
    params: wgpu::Buffer,
    /// Bound as the composed rows and parts while none are published.
    no_objects: wgpu::Buffer,
    no_parts: wgpu::Buffer,
    no_poses: wgpu::Buffer,
}

impl VgDepthRaster {
    pub fn new(device: &wgpu::Device) -> Self {
        let tiles = device.features().contains(wgpu::Features::CLIP_DISTANCES);
        let vertex = wgpu::ShaderStages::VERTEX;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let entries: Vec<_> = (0..13)
            .map(|b| match b {
                6 => uniform_entry(b, vertex),
                11 => wgpu::BindGroupLayoutEntry {
                    binding: b,
                    visibility: vertex,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(TILES_BYTES),
                    },
                    count: None,
                },
                _ => storage_entry(b, vertex, true),
            })
            .collect();
        let scene_layout = bgl(device, "VG Depth G0", &entries);
        let binding = helio_mats::MaterialBindingConfig::for_device(device);
        let alpha_layout = bgl(
            device,
            "VG Depth G1 (alpha)",
            &helio_mats::vg_alpha::drawing_layout_entries(binding, 0, fragment),
        );
        let solid = module(device, "VG Depth", shaders::depth_solid_source(tiles));
        let masked = module(
            device,
            "VG Depth Masked",
            shaders::depth_masked_source(binding, tiles),
        );
        let pipeline = |label,
                        module: &wgpu::ShaderModule,
                        layouts: &[&wgpu::BindGroupLayout],
                        vs,
                        fs: Option<&str>| {
            let layout = pipeline_layout_with_clip(device, label, layouts, None);
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &[Some(BIN_FIRST_LAYOUT)],
                    },
                    fragment: fs.map(|entry| wgpu::FragmentState {
                        module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: SHADOW_DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let [solid_vertex, masked_vertex] = if tiles {
            ["vs_depth_tiles"; 2]
        } else {
            ["vs_main", "vs_masked"]
        };
        Self {
            views: if tiles { INST_VIEWS } else { 1 },
            solid: pipeline("VG Depth", &solid, &[&scene_layout], solid_vertex, None),
            masked: pipeline(
                "VG Depth Masked",
                &masked,
                &[&scene_layout, &alpha_layout],
                masked_vertex,
                Some("fs_depth_masked"),
            ),
            scene_layout,
            alpha_layout,
            binding,
            alpha: Default::default(),
            scene: Default::default(),
            // Zero: view 0, no switch, nothing dissolved. The vertex programs read no more of it.
            params: buffer(
                "VG Depth Params",
                std::mem::size_of::<VgRasterParams>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            no_objects: buffer("VG Depth No Objects", abi::OBJECT_STRIDE, storage),
            no_parts: buffer(
                "VG Depth No Parts",
                helio_vg_format::composed::stand_in().len() as u64,
                storage,
            ),
            no_poses: buffer(
                "VG Depth No Poses",
                helio_vg_format::instance_context_stand_in().len() as u64,
                storage,
            ),
        }
    }

    /// The views of a cull one draw serves, each in its tile. With one, the caller's viewport is the
    /// tile; with more, the whole map.
    pub fn views(&self) -> u32 {
        self.views
    }

    /// Whether a draw would not wait for a compile.
    pub fn is_ready(&self) -> bool {
        self.solid.is_ready() && self.masked.is_ready()
    }

    /// The bind groups of `i`, kept while its buffers and textures stay the same.
    pub fn groups(&self, device: &wgpu::Device, i: &VgDepthInputs<'_>) -> VgDepthGroups {
        let (published_objects, parts) = i.published.unwrap_or((&self.no_objects, &self.no_parts));
        let scene = self.scene.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("VG Depth G0"),
                layout: &self.scene_layout,
                entries: &[
                    bind(0, i.camera),
                    bind(1, i.pages),
                    bind(2, i.asset_quant),
                    bind(3, i.visible),
                    bind(4, i.vg_instances),
                    bind(5, i.objects),
                    bind(6, &self.params),
                    bind(7, published_objects),
                    bind(8, parts),
                    bind(9, i.contexts),
                    bind(10, i.poses.unwrap_or(&self.no_poses)),
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: i.tiles,
                            offset: 0,
                            size: wgpu::BufferSize::new(TILES_BYTES),
                        }),
                    },
                    bind(12, i.spaces),
                ],
            },
        );
        let alpha = self.alpha.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("VG Depth G1 (alpha)"),
                layout: &self.alpha_layout,
                entries: &helio_mats::vg_alpha::drawing_bind_entries(
                    self.binding,
                    0,
                    i.materials,
                    i.textures,
                ),
            },
        );
        VgDepthGroups { scene, alpha }
    }

    /// Draws the hardware bins of phase 0 of `state` (the cull's) into the open depth pass, in the
    /// viewport the caller set, its tiles from byte `tiles` of [`VgDepthInputs::tiles`].
    pub fn draw(
        &self,
        pass: &mut helio_core::RenderCmds<'_>,
        groups: &VgDepthGroups,
        state: &wgpu::Buffer,
        tiles: u32,
    ) {
        let classes = abi::HW_BIN_CAPS.len() as u32;
        // One-sided, two-sided, cut-out: only the last reads its material.
        for (family, pipeline) in [&self.solid, &self.solid, &self.masked]
            .into_iter()
            .enumerate()
        {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &groups.scene, &[tiles]);
            if family == 2 {
                pass.set_bind_group(1, &groups.alpha, &[]);
            }
            for bin in family as u32 * classes..(family as u32 + 1) * classes {
                pass.set_vertex_buffer(0, state.slice(helio_pass_vg_cull::range_offset(0, bin)..));
                pass.draw_indirect(state, helio_pass_vg_cull::hw_draw_args_offset(0, bin));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tile's corners in the map's clip space: where its view's own `-1..1` lands.
    #[test]
    fn a_view_covers_its_tile_and_no_more() {
        assert_eq!(
            VgDepthTile::new([0, 0, 64], [64, 64]).0,
            [1.0, 1.0, 0.0, 0.0]
        );
        // The map need not be square (a redraw's own map is as large as its tile asks).
        let (tile, map) = ([256u32, 64, 128], [1024u32, 512]);
        let VgDepthTile([half_x, half_y, x, y]) = VgDepthTile::new(tile, map);
        let texel = |clip: f32, of: u32| (clip + 1.0) * 0.5 * of as f32;
        assert_eq!(texel(x - half_x, map[0]), 256.0);
        assert_eq!(texel(x + half_x, map[0]), 384.0);
        // Rows count down from the top, clip space up from the bottom.
        assert_eq!(texel(-(y + half_y), map[1]), 64.0);
        assert_eq!(texel(-(y - half_y), map[1]), 192.0);
    }
}
