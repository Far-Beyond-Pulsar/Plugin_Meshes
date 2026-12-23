//! The meshes as an inline shadow ray meets them: [`RayOccluders`] is the bind
//! group of everything [`crate::RAY_OCCLUSION_SNIPPET`] reads (the frame's
//! TLAS, its rows, the triangle pools and the cut-outs' alpha), for a pass that
//! lights points no ray stream stands for: a glass layer's fragment, a froxel
//! of fog. A pass that can write its rays to a buffer asks a stream instead
//! (`helio_frame_api::rays::stream`), which every kind answers.
//!
//! Each input a frame does not publish has a stand-in: without the materials
//! every cut-out is solid, without a TLAS an empty one lets every ray through,
//! so a reader keeps one pipeline whatever the frame holds.

use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, ResourceKey};
use helio_mats::{MaterialBindingConfig, MaterialStandIn, MaterialTextureBindings};

/// What a reader of [`RayOccluders`] resolves, besides the frame's ray stream
/// snippet (`helio_frame_api::rays::stream::SNIPPET`).
pub const RAY_OCCLUDER_SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    crate::RAY_ROWS_SNIPPET,
    crate::MESH_VERTEX_DECODE_SNIPPET,
    crate::RAY_SURFACE_SNIPPET,
    crate::RAY_CUT_OUT_SNIPPET,
    crate::RAY_OCCLUSION_SNIPPET,
];

/// Where the cut-outs' alpha reads its textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OccluderAlpha {
    /// The group binds the materials' texture table itself.
    OwnTable,
    /// The reader's program already declares the table's read API
    /// (`scene_texture_sample_level`, a drawer's): the group adds the rows
    /// alone.
    ReadersTable,
}

/// The first binding of `helio_mats::vg_alpha`, after the scene's own.
const ALPHA: u32 = 8;

/// The group's storage buffers, in binding order from 1 (0 is the TLAS):
/// their WGSL names and element types.
const BUFFERS: [(&str, &str); 7] = [
    ("instances", "RayInstance"),
    ("vertices", "u32"),
    ("indices", "u32"),
    ("proxy_vertices", "f32"),
    ("proxy_indices", "u32"),
    ("skinned_vertices", "u32"),
    ("space_groups", "u32"),
];

/// The bind group of [`crate::RAY_OCCLUSION_SNIPPET`]'s inputs.
pub struct RayOccluders {
    layout: wgpu::BindGroupLayout,
    binding: MaterialBindingConfig,
    alpha: OccluderAlpha,
    materials: MaterialStandIn,
    no_rows: wgpu::Buffer,
    no_spaces: wgpu::Buffer,
    /// An empty structure, for a frame without one.
    no_tlas: wgpu::Tlas,
    group: helio_core::gpu_cache::BindGroupSlot,
}

impl RayOccluders {
    /// Storage buffers the group adds to a stage that already has the texture
    /// table ([`OccluderAlpha::ReadersTable`]).
    pub const STORAGE_BUFFERS: u32 = BUFFERS.len() as u32 + 2;

    /// # Panics
    ///
    /// On a device without ray queries ([`crate::ray_queries_supported`]).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visibility: wgpu::ShaderStages,
        alpha: OccluderAlpha,
    ) -> Self {
        assert!(
            crate::ray_queries_supported(device),
            "occluder rays need hardware ray queries"
        );
        let binding = MaterialBindingConfig::for_device(device);
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        }];
        entries.extend((1..ALPHA).map(storage));
        match alpha {
            OccluderAlpha::OwnTable => entries.extend(helio_mats::vg_alpha::layout_entries(
                binding, ALPHA, visibility,
            )),
            OccluderAlpha::ReadersTable => {
                entries.extend([storage(ALPHA), storage(ALPHA + 1)]);
            }
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ray occluders"),
            entries: &entries,
        });
        let zeros = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let no_spaces = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Ray occluders: world space only"),
            size: (crate::RAY_SPACE_SLOTS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        helio_core::upload::write_buffer(
            queue,
            &no_spaces,
            0,
            bytemuck::cast_slice(&crate::ray_space_groups([0])),
        );
        let no_tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("Ray occluders: none"),
            max_instances: 1,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Ray occluders: none"),
        });
        encoder.build_acceleration_structures(std::iter::empty(), std::iter::once(&no_tlas));
        queue.submit([encoder.finish()]);
        Self {
            layout,
            binding,
            alpha,
            materials: MaterialStandIn::new(device, queue),
            // The widest element is a `RayInstance`.
            no_rows: zeros(
                "Ray occluders: no rows",
                std::mem::size_of::<crate::RayInstance>(),
            ),
            no_spaces,
            no_tlas,
            group: Default::default(),
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The group's declarations at `group` with the cut-outs' alpha evaluator,
    /// for a device whose texture table is bound as `binding` says
    /// (`MaterialBindingConfig::for_device`). Goes in the reader's source,
    /// which it opts into [`RAY_OCCLUDER_SNIPPETS`] and the frame's ray stream
    /// snippet, for the reader to resolve; the reader enables `wgpu_ray_query`
    /// (and, with [`OccluderAlpha::OwnTable`], starts with
    /// `helio_mats::vg_alpha::module_header`).
    pub fn bindings_wgsl(
        binding: MaterialBindingConfig,
        alpha: OccluderAlpha,
        group: u32,
    ) -> String {
        use std::fmt::Write;
        let mut out = String::from("//!use frame_ray_stream\n");
        for snippet in RAY_OCCLUDER_SNIPPETS {
            let _ = writeln!(out, "{}", snippet.marker);
        }
        let _ = writeln!(
            out,
            "@group({group}) @binding(0) var acc_struct: acceleration_structure;"
        );
        for (at, (name, element)) in (1..).zip(BUFFERS) {
            let _ = writeln!(
                out,
                "@group({group}) @binding({at}) var<storage, read> {name}: array<{element}>;"
            );
        }
        match alpha {
            OccluderAlpha::OwnTable => {
                out += &helio_mats::vg_alpha::bindings_wgsl(binding, group, ALPHA);
            }
            OccluderAlpha::ReadersTable => {
                for (at, name) in (ALPHA..).zip(["vga_materials", "vga_material_textures"]) {
                    let _ = writeln!(
                        out,
                        "@group({group}) @binding({at}) var<storage, read> {name}: array<u32>;"
                    );
                }
            }
        }
        out + helio_mats::vg_alpha::WGSL
    }

    /// SceneDB buffers [`Self::bind_group`] reads, for the pass's
    /// `scene_buffers`.
    pub const SCENE_BUFFERS: [&'static str; 3] = [
        crate::MESH_VERTICES.name(),
        crate::MESH_INDICES.name(),
        helio_mats::MATERIALS.name(),
    ];

    /// The graph resources [`Self::bind_group`] reads.
    pub fn declare(builder: &mut ResourceBuilder) {
        for name in [
            helio_core::resource_keys::RENDER_ENVIRONMENT,
            crate::RAY_INSTANCES,
            crate::RAY_PROXY_VERTICES,
            crate::RAY_PROXY_INDICES,
            crate::RAY_SKINNED_VERTICES,
            crate::RAY_SPACE_GROUPS,
            helio_mats::MATERIAL_TEXTURES,
        ] {
            builder.read_optional(name);
        }
    }

    /// The group over this frame's traced meshes, rebuilt when what they
    /// publish changes.
    pub fn bind_group(&self, ctx: &PassContext) -> wgpu::BindGroup {
        let named = |name: &'static str| {
            ctx.registry
                .get::<&wgpu::Buffer>(ResourceKey::new(name))
                .unwrap_or(&self.no_rows)
        };
        let pool = |key: helio_core::BufferKey| ctx.scene_buffers.get(key).map(|h| &h.buffer);
        let instances = ctx
            .registry
            .get::<&wgpu::Buffer>(ResourceKey::new(crate::RAY_INSTANCES));
        // A structure whose rows are absent would have every hit read past
        // the stand-in: it is no structure.
        let tlas = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment())
            .and_then(|environment| environment.tlas)
            .filter(|_| instances.is_some())
            .unwrap_or(&self.no_tlas);
        let buffers = [
            instances.unwrap_or(&self.no_rows),
            pool(crate::MESH_VERTICES.key()).unwrap_or(&self.no_rows),
            pool(crate::MESH_INDICES.key()).unwrap_or(&self.no_rows),
            named(crate::RAY_PROXY_VERTICES),
            named(crate::RAY_PROXY_INDICES),
            named(crate::RAY_SKINNED_VERTICES),
            ctx.registry
                .get::<&wgpu::Buffer>(ResourceKey::new(crate::RAY_SPACE_GROUPS))
                .unwrap_or(&self.no_spaces),
        ];
        let (rows, textures) = pool(helio_mats::MATERIALS.key())
            .zip(
                ctx.registry
                    .get::<MaterialTextureBindings<'_>>(helio_mats::material_textures()),
            )
            .unwrap_or((self.materials.rows(), self.materials.textures()));
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::AccelerationStructure(tlas),
        }];
        entries.extend(
            (1..)
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }),
        );
        match self.alpha {
            OccluderAlpha::OwnTable => entries.extend(helio_mats::vg_alpha::bind_entries(
                self.binding,
                ALPHA,
                rows,
                textures,
            )),
            OccluderAlpha::ReadersTable => {
                entries.extend((ALPHA..).zip([rows, textures.material_textures]).map(
                    |(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    },
                ))
            }
        }
        self.group.get(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Ray occluders"),
                layout: &self.layout,
                entries: &entries,
            },
        )
    }
}
