//! The light grid: GI's probes' light through the view's volume, read once a
//! cell for the transparent layers that take it smoothly (mist cards, smoke),
//! where each of their fragments would read the probes again.
//!
//! A fragment's own read is 88 words of the probes' buffer (eight probes: state,
//! harmonics, four distance moments), more where two levels blend, for every
//! layer. The grid's 110,592 cells do that once a frame whatever the resolution
//! and the overdraw: a twentieth of one screen-filling layer at 1920 x 1080. A
//! fragment then takes four filtered samples. Cells follow the probes
//! they read: 3 % of the distance across at a 90 degree view and 12 % in depth,
//! where the probes are 9 to 20 % of the distance apart past the finest level.
//! What the grid gives up is the side a surface faces: a layer closer to a wall
//! than a cell mixes the light of both its sides, so glass does not read it.

use helio_core::PassContext;

/// Cells across, down and in depth (`light_grid.wgsl`).
const CELLS: [u32; 3] = [64, 36, 48];
/// Cells a workgroup fills, on a side.
const WORKGROUP: u32 = 4;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The pass that fills it, with `helio_gi_api`'s probe snippets to resolve.
pub const LIGHT_GRID_PROGRAM: &str = concat!(
    include_str!("../shaders/light_grid.wgsl"),
    "\n",
    include_str!("../shaders/light_grid_fill.wgsl")
);

pub(crate) struct LightGrid {
    pipeline: helio_core::shader::DeferredCompute,
    layout: wgpu::BindGroupLayout,
    view: wgpu::TextureView,
    /// By the camera, the probes' frame and their records.
    group: Option<([wgpu::Buffer; 3], wgpu::BindGroup)>,
}

impl LightGrid {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rows = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent light grid"),
            entries: &[
                buffer(0, rows),
                buffer(1, wgpu::BufferBindingType::Uniform),
                buffer(2, rows),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Transparent light grid",
            LIGHT_GRID_PROGRAM,
            &[
                helio_gi_api::GI_COMMON_SNIPPET,
                helio_gi_api::GI_SAMPLE_SNIPPET,
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Transparent light grid"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Transparent light grid"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("light_grid_fill"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Transparent light grid"),
                size: wgpu::Extent3d {
                    width: CELLS[0],
                    height: CELLS[1],
                    // One slab a harmonic.
                    depth_or_array_layers: 4 * CELLS[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        Self {
            pipeline,
            layout,
            view,
            group: None,
        }
    }

    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Fills the grid for `ctx`'s view from the probes' frame and records.
    pub(crate) fn fill(&mut self, ctx: &PassContext, [frame, probes]: &[wgpu::Buffer; 2]) {
        let key = [ctx.camera.clone(), frame.clone(), probes.clone()];
        if self.group.as_ref().map(|(bound, _)| bound) != Some(&key) {
            let mut entries: Vec<_> = (0..)
                .zip(&key)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&self.view),
            });
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Transparent light grid"),
                layout: &self.layout,
                entries: &entries,
            });
            self.group = Some((key, group));
        }
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Transparent light grid"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group.as_ref().expect("made above").1, &[]);
        let [x, y, z] = CELLS.map(|cells| cells.div_ceil(WORKGROUP));
        pass.dispatch_workgroups(x, y, z);
    }
}
