//! Material bindings for cutout-aware depth passes. Shares the G-buffer ABI
//! and device-specific texture binding representation; the cut-out test is
//! the materials' (`material_cut_out`, `helio_mats::MATERIAL_SURFACE_SNIPPET`),
//! and without the materials plugin the stand-in is bound (nothing cut out).
use helio_core::graph::ports::{Buffer, Io, Opt, Port, Ports, Value};
use helio_core::{PassContext, PortReads};

/// What a depth pass with cut-outs reads of the materials.
#[derive(Clone, Copy)]
pub struct DepthMaterialPorts {
    materials: Port<Buffer>,
    table: Opt<Value<helio_mats::table::MaterialTable>>,
}

impl Ports for DepthMaterialPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            materials: io.scene(helio_mats::MATERIALS),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
        }
    }
}

pub struct DepthMaterialBindings {
    pub layout: wgpu::BindGroupLayout,
    pub group: Option<wgpu::BindGroup>,
    config: helio_mats::MaterialBindingConfig,
    key: Option<(wgpu::Buffer, wgpu::Buffer, u64)>,
    stand_in: Option<helio_mats::MaterialStandIn>,
}

impl DepthMaterialBindings {
    pub fn new(device: &wgpu::Device) -> Self {
        let config = helio_mats::MaterialBindingConfig::for_device(device);
        Self {
            layout: crate::create_material_bgl(device, config, helio_mats::ProgramRole::Shading),
            group: None,
            config,
            key: None,
            stand_in: None,
        }
    }

    pub fn shader_source(&self, geometry: &str) -> String {
        // A shadow pass records no demand (see the program): its notes are empty.
        let source = helio_mats::without_texture_demand(&format!(
            "{}\n{}",
            include_str!("../shaders/depth_material.wgsl"),
            geometry
        ));
        let source = helio_core::shader::resolve_with(&source, &helio_mats::MATERIAL_SNIPPETS);
        self.config.lower_scene_texture_table(&source)
    }

    /// The material rows and textures [`Self::group`] was last made of, for a drawer that binds them
    /// to a layout of its own. `None` before the first [`Self::update`].
    pub fn with_materials<R>(
        &self,
        ctx: &PassContext,
        ports: &DepthMaterialPorts,
        read: impl FnOnce(&wgpu::Buffer, helio_mats::MaterialTextureBindings<'_>) -> R,
    ) -> Option<R> {
        let stand_in = self.stand_in.as_ref()?;
        let rows = ctx.rows(ports.materials);
        let materials = rows
            .as_ref()
            .map_or(stand_in.rows(), |handle| &handle.buffer);
        let table = ctx.try_value(ports.table);
        let views = table.as_deref().map(|table| table.view_refs());
        let textures = match (table.as_deref(), views.as_deref()) {
            (Some(table), Some(views)) => table.bindings(views),
            _ => stand_in.textures(),
        };
        Some(read(materials, textures))
    }

    /// Rebuild on material-pool replacement or texture publication. The return
    /// value invalidates cached shadows after an asynchronous opacity upload.
    pub fn update(&mut self, ctx: &PassContext, ports: &DepthMaterialPorts) -> bool {
        let stand_in = self
            .stand_in
            .get_or_insert_with(|| helio_mats::MaterialStandIn::new(&ctx.device, ctx.queue));
        let rows = ctx.rows(ports.materials);
        let materials = rows
            .as_ref()
            .map_or(stand_in.rows(), |handle| &handle.buffer);
        let table = ctx.try_value(ports.table);
        let (material_textures, version) = table.as_deref().map_or_else(
            || {
                let textures = stand_in.textures();
                (textures.material_textures.clone(), textures.version)
            },
            |table| (table.material_textures.clone(), table.version),
        );
        let key = (materials.clone(), material_textures, version);
        if self.key.as_ref() == Some(&key) {
            return false;
        }
        let views = table.as_deref().map(|table| table.view_refs());
        let textures = match (table.as_deref(), views.as_deref()) {
            (Some(table), Some(views)) => table.bindings(views),
            _ => stand_in.textures(),
        };
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: materials.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: textures.material_textures.as_entire_binding(),
            },
        ];
        self.config.append_bind_group_entries(
            &mut entries,
            2,
            textures.texture_views,
            textures.sampler,
            textures.entries,
            textures.graph_textures,
        );
        self.group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Depth material bindings"),
            layout: &self.layout,
            entries: &entries,
        }));
        self.key = Some(key);
        true
    }
}
