//! The meshes as rays meet them: the ray instance rows, the space groups and
//! the buffers a traced pass reads.

use helio_core::graph::ports::{Buffer, Contract, Layout};

/// Whether `device` can run a ray query against the meshes' traced scene: what every reader of the TLAS checks
/// before it builds a pipeline that queries it.
pub fn ray_queries_supported(device: &wgpu::Device) -> bool {
    device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        && device.limits().max_tlas_instance_count > 0
}

/// The column of the rows that follow the frame's TLAS instance order: a
/// [`RayInstance`] a traced section, an instance's sections from its custom
/// data (its first row) on, a hit's row its custom data plus its
/// `geometry_index`.
pub const RAY_INSTANCES: Contract<Buffer> = Contract::buffer(
    "ray_instances",
    Layout {
        id: "helio.meshes.ray_instance",
        stride: std::mem::size_of::<RayInstance>() as u64,
    },
);

/// The column of each TLAS instance's transform, by TLAS instance index
/// ([`RayInstance::instance`]): a [`RayTransform`] an instance, the
/// object-to-frame matrix the TLAS holds (frame space: relative to the
/// frame's origin). What a pass shading hits without the ray query (a
/// surface pass over hits binned by material) takes a hit's normals and
/// tangents to the frame with. Both projections publish it beside the TLAS.
pub const RAY_INSTANCE_TRANSFORMS: Contract<Buffer> = Contract::buffer(
    "ray_instance_transforms",
    Layout {
        id: "helio.meshes.ray_transform",
        stride: std::mem::size_of::<RayTransform>() as u64,
    },
);

/// A TLAS instance's object-to-frame transform ([`RAY_INSTANCE_TRANSFORMS`]):
/// three rows of a 3x4 matrix (row-major, as `wgpu::TlasInstance` holds it),
/// 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayTransform {
    pub rows: [[f32; 4]; 3],
}

impl RayTransform {
    /// The row-major 3x4 matrix `m` (a `TlasInstance::transform`).
    pub fn from_rows(m: [f32; 12]) -> Self {
        Self {
            rows: [
                [m[0], m[1], m[2], m[3]],
                [m[4], m[5], m[6], m[7]],
                [m[8], m[9], m[10], m[11]],
            ],
        }
    }
}

/// The column of the coordinate spaces' TLAS mask groups: 256 `u32`, one a
/// space slot (`RAY_SPACE_*` bits), so a ray restricted to one space
/// (`SceneRay::space`) is traced with the cull mask of that space's group
/// alone. An instance's TLAS mask is one bit, `1 << (2 * group + class)`,
/// class 0 for casters that never move and 1 for those that may (the frame's
/// `MASK_STATIC` / `MASK_MOVABLE` are group 0's bits): three groups of two
/// classes, and one bit for the world's plant cards ([`RAY_CARD_MASK`]). Group 0 is the world's (slot 0)
/// alone; the other traced spaces take groups 1 and 2, one each while there
/// are at most two, else sharing them (`RAY_SPACE_SHARED`): a ray of a
/// shared group's space has its candidates tested against each row's space
/// ([`RayInstance::space`]), which costs it the any-hit loop, never the rays
/// of another group. Absent (a projection that traces only the world): the
/// world's group is 0 and no other space is traced.
pub const RAY_SPACE_GROUPS: Contract<Buffer> = Contract::buffer(
    "ray_space_groups",
    Layout {
        id: "helio.u32",
        stride: 4,
    },
);

/// Space slots [`RAY_SPACE_GROUPS`] holds.
pub const RAY_SPACE_SLOTS: usize = 256;

/// [`RAY_SPACE_GROUPS`] entry: the group (bits 0..2).
pub const RAY_SPACE_GROUP: u32 = 3;

/// [`RAY_SPACE_GROUPS`] entry: the group holds other spaces too.
pub const RAY_SPACE_SHARED: u32 = 4;

/// [`RAY_SPACE_GROUPS`] entry: the space has traced instances.
pub const RAY_SPACE_PRESENT: u32 = 8;

/// Groups of the TLAS mask (two class bits each).
pub const RAY_SPACE_MASK_GROUPS: u32 = 3;
/// The TLAS mask of the plants' cards ([`RAY_INSTANCE_CARD`]): the frame's bit for casters that are mostly
/// air (`INSTANCE_PARTIAL`), so a ray that does not ask for them never has one for a candidate.
pub const RAY_CARD_MASK: u8 = 0x40;

/// The TLAS mask of an instance of group `group` (`RAY_SPACE_GROUPS`), of
/// casters that may move (`movable`) or not.
pub const fn ray_instance_mask(group: u32, movable: bool) -> u8 {
    1 << (2 * group + movable as u32)
}

/// The space groups of the traced spaces `spaces` (slots, any order,
/// duplicates allowed): the [`RAY_SPACE_GROUPS`] table. The world (slot 0)
/// is group 0, present or not; the others take groups 1 and 2 in slot order,
/// shared past two (by slot, round robin).
pub fn ray_space_groups(spaces: impl IntoIterator<Item = u32>) -> [u32; RAY_SPACE_SLOTS] {
    let mut present = [false; RAY_SPACE_SLOTS];
    for space in spaces {
        present[(space as usize).min(RAY_SPACE_SLOTS - 1)] = true;
    }
    let others: Vec<usize> = (1..RAY_SPACE_SLOTS).filter(|&s| present[s]).collect();
    let shared = others.len() > (RAY_SPACE_MASK_GROUPS - 1) as usize;
    let mut table = [0u32; RAY_SPACE_SLOTS];
    table[0] = if present[0] { RAY_SPACE_PRESENT } else { 0 };
    for (rank, &slot) in others.iter().enumerate() {
        let group = 1 + (rank as u32 % (RAY_SPACE_MASK_GROUPS - 1));
        table[slot] = group | RAY_SPACE_PRESENT | if shared { RAY_SPACE_SHARED } else { 0 };
    }
    table
}

/// The column of the proxy pool's vertices: the triangles of the instances
/// traced through a proxy ([`RAY_INSTANCE_PROXY`]), packed vertices of
/// [`RAY_PROXY_VERTEX_BYTES`] (a `Float32x3` position, then a `Float32x2`
/// UV), addressed as the mesh pools are (`first_index + 3p`, plus
/// `base_vertex`).
pub const RAY_PROXY_VERTICES: Contract<Buffer> = Contract::buffer(
    "ray_proxy_vertices",
    Layout {
        id: "helio.meshes.ray_proxy_vertex",
        stride: RAY_PROXY_VERTEX_BYTES,
    },
);

/// The column of the proxy pool's mesh-local `u32` indices.
pub const RAY_PROXY_INDICES: Contract<Buffer> = Contract::buffer(
    "ray_proxy_indices",
    Layout {
        id: "helio.u32",
        stride: 4,
    },
);

/// The canopy cover grid (storage buffer of vec4: a header (origin x, origin z, cell, side) then side x side
/// cells of (bottom, top, cover, crowns), frame-relative metres), published while the grid is held. The far
/// sun reads the cover; the canopy's sky occlusion reads the crowns (`CanopyVolume::crowns` summed over the
/// cell, already times the project's `ray_tracing.canopy_sky_occlusion`).
pub const RAY_CANOPY_COVER: Contract<Buffer> = Contract::buffer(
    "ray_canopy_cover",
    Layout {
        id: "helio.vec4f",
        stride: 16,
    },
);

/// Bytes of a proxy pool vertex: position, then UV.
pub const RAY_PROXY_VERTEX_BYTES: u64 = 20;

/// A traced section, for shading ray hits without a G-buffer
/// ([`RAY_INSTANCES`] rows, a hit's its instance's custom data plus its
/// `geometry_index`): where its triangles are in the scene's mesh pools, its
/// material and the program that evaluates it, its TLAS instance (whose
/// transform is [`RAY_INSTANCE_TRANSFORMS`]'s) and coordinate space.
/// Triangle `p` of the instance is pool indices `first_index + 3p ..`
/// (mesh-local), plus `base_vertex`, into `builtin_mesh_vertex`
/// (`PackedVertex`). A hit is shaded by its material, evaluated at the hit
/// as the G-buffer's drawers evaluate it (the meshes' tracer's surface
/// passes, by [`RayInstance::program`]). An instance with a nonzero
/// `transmission` is a thin sheet (glass) its BLAS marks non-opaque: rays
/// pass it, tinted.
///
/// An instance flagged [`RAY_INSTANCE_MASKED`] is a cut-out (an
/// alpha-tested material, row `material` of the scene's `materials`): its
/// BLAS is non-opaque too, and a ray query decides each candidate triangle
/// by the material's alpha at the hit's UV (`PackedVertex::tex_coords0`),
/// as the raster's alpha test does.
///
/// An instance flagged [`RAY_INSTANCE_PROXY`] is traced through a proxy of
/// its geometry (a coarse cut of a virtual-geometry asset): its triangles are
/// in the frame's proxy pool ([`RAY_PROXY_VERTICES`]) instead, positions and UVs
/// only; a hit's normal is its triangle's face (the winding says outside)
/// and its tangent its triangle's UV directions.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayInstance {
    pub first_index: u32,
    pub base_vertex: u32,
    /// `RAY_INSTANCE_*` bits, and the coordinate space slot it is authored
    /// in at [`RAY_INSTANCE_SPACE_SHIFT`] (8 bits).
    pub flags: u32,
    /// The material's row in the scene's `materials` (and its texture
    /// metadata's row).
    pub material: u32,
    /// The linear RGB share of light it lets through (zero: opaque).
    pub transmission: [f32; 3],
    /// Its TLAS instance: the row of [`RAY_INSTANCE_TRANSFORMS`] holding
    /// its object-to-frame transform.
    pub instance: u32,
    /// For a [`RAY_INSTANCE_SKINNED`] instance, its first vertex in the skin
    /// cache ([`RAY_SKINNED_VERTICES`]): triangle corners, normals and
    /// tangents are read there (mesh-local index plus this), UVs and the
    /// bitangent's sign from the mesh pool as for any mesh. Zero otherwise.
    pub skinned_vertex: u32,
    /// The program that evaluates its material at a hit: an index of the
    /// frame's [`helio_mats::MaterialPrograms`] ([`RAY_PROGRAMS`]); 0 the
    /// table-driven evaluation ([`helio_mats::MaterialProgram::TABLE`]).
    pub program: u32,
    /// The section's emitter slot plus one ([`RAY_EMITTERS`]: the stable
    /// slot of a section whose material may emit, which a hit on it names
    /// its light by); 0: not an emitter.
    pub emitter: u32,
    /// How far, in object space, the traced triangles may be off the mesh's
    /// surface (a virtual-geometry mesh is traced through a simplified
    /// copy); 0: they are that surface. A ray leaves the drawn surface, so a
    /// hit from behind on a triangle that passes this near its origin is that
    /// surface's own copy and not something in the way: tracers pass it
    /// (`mesh_ray_own_copy`; the drawn surface's own error comes on top,
    /// [`RAY_INSTANCE_CUT`]).
    pub copy_error: f32,
}

/// The frame's programs ([`helio_mats::MaterialPrograms`]) a traced
/// section's [`RayInstance::program`] names one of, published by the
/// projection that writes [`RAY_INSTANCES`] beside the TLAS, so the tracer
/// knows, without reading rows back, which programs a frame's hits may need
/// and compiles them before they do.
pub const RAY_PROGRAMS: helio_core::PayloadContract<helio_mats::MaterialPrograms> =
    helio_core::PayloadContract::new("ray_programs");

/// [`RayInstance::flags`]: a skinned instance, its positions and normals
/// in the skin cache at [`RayInstance::skinned_vertex`] (the pose its BLAS
/// was last refit to, a frame stale at most when the refit budget defers it).
pub const RAY_INSTANCE_SKINNED: u32 = 8;

/// The column of the skin cache as the frame's ray-traced scene publishes it
/// beside its TLAS ([`SKIN_CACHE`]'s buffer): the vertices of the skinned
/// instances it traces.
pub const RAY_SKINNED_VERTICES: Contract<Buffer> = Contract::buffer(
    "ray_skinned_vertices",
    Layout {
        id: "helio.meshes.skinned_vertex",
        stride: std::mem::size_of::<crate::SkinnedVertex>() as u64,
    },
);

/// [`RayInstance::flags`]: the instance's triangles are in the frame's proxy
/// pool ([`RAY_PROXY_VERTICES`]), not the scene's mesh pools.
pub const RAY_INSTANCE_PROXY: u32 = 1;

/// [`RayInstance::flags`]: an alpha-tested cut-out (see [`RayInstance`]).
pub const RAY_INSTANCE_MASKED: u32 = 2;

/// [`RayInstance::flags`]: both faces are its outside (a double-sided
/// material): a ray meeting its back has met a surface, not an inside.
pub const RAY_INSTANCE_TWO_SIDED: u32 = 4;

/// [`RayInstance::flags`]: its material may emit light
/// (`helio_mats::FLAG_EMITS`): the section is a candidate emitter.
pub const RAY_INSTANCE_EMITS: u32 = 16;

/// [`RayInstance::flags`]: the instance is ground foliage grows on (the
/// static mesh component's `foliage_ground`): the meshes' answer to foliage
/// placement's ground queries meets these rows alone.
pub const RAY_INSTANCE_GROUND: u32 = 32;

/// [`RayInstance::flags`]: plants as their cards ([`crate::RayPlants`]: masked triangles over pictures in the proxy
/// pool, `ray_plants.rs`), always with [`RAY_INSTANCE_PROXY`], [`RAY_INSTANCE_MASKED`] and
/// [`RAY_INSTANCE_TWO_SIDED`]. [`RayInstance::material`] is its pictures' first word, not a material row, and
/// [`RayInstance::copy_error`] how far a plant reaches from its axis. Only a ray that asks for partial casters
/// (`RAY_MASK_PARTIAL`) meets them: a pixel's own light rays do not, since the plants' sun shadows are traced
/// through their atlases.
pub const RAY_INSTANCE_CARD: u32 = 64;

/// [`RayInstance::flags`]: what is drawn of the instance is a cut of its geometry chosen by size on screen (virtual
/// geometry), up to [`RAY_DRAWN_ERROR`] off the full geometry, on top of the row's `copy_error`.
pub const RAY_INSTANCE_CUT: u32 = 128;

/// [`RayInstance::flags`]: every point of its surface emits the same, its material row's
/// `emissive.rgb * emissive.w` (the table program, no emissive texture), so a point's emission needs no
/// material evaluation. Above the coordinate space bits.
pub const RAY_INSTANCE_CONSTANT_EMISSION: u32 = 1 << 16;

/// How far a drawn cut ([`RAY_INSTANCE_CUT`]) may be off its full geometry, in pixels at its distance: a pixel's ray
/// starts on the drawn surface, so the traced one may stand that much over it, however exact it is. None published: 0.
pub const RAY_DRAWN_ERROR: helio_core::PayloadContract<f32> =
    helio_core::PayloadContract::new("ray_drawn_error");

/// Rows flagged [`RAY_INSTANCE_GROUND`] in the frame's traced scene,
/// published with the TLAS: whether the meshes offer foliage a ground this
/// frame (none published or zero: placement keeps its own ground).
pub const RAY_GROUND_ROWS: helio_core::PayloadContract<u32> =
    helio_core::PayloadContract::new("ray_ground_rows");

/// The most boxes [`RayGroundChanges`] holds apart: past it they are one box
/// around them all.
pub const RAY_GROUND_CHANGE_BOXES: usize = 64;

/// World boxes (axis-aligned, min and max) where the traced ground changed,
/// kept until the ground's pass takes them: a mesh flagged
/// [`RAY_INSTANCE_GROUND`] joined the traced scene, left it, moved or was
/// refit. Never more than [`RAY_GROUND_CHANGE_BOXES`], taken or not.
#[derive(Debug, Default)]
pub struct RayGroundChanges(std::sync::Mutex<Vec<[glam::DVec3; 2]>>);

impl RayGroundChanges {
    pub fn push(&self, change: [glam::DVec3; 2]) {
        let mut boxes = self.0.lock().unwrap_or_else(|e| e.into_inner());
        boxes.push(change);
        if boxes.len() > RAY_GROUND_CHANGE_BOXES {
            let all = boxes
                .iter()
                .fold(change, |[lo, hi], [a, b]| [lo.min(*a), hi.max(*b)]);
            *boxes = vec![all];
        }
    }

    /// The changes since the last call.
    pub fn take(&self) -> Vec<[glam::DVec3; 2]> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// The frame's [`RayGroundChanges`], published with the TLAS: foliage on what
/// changed is placed again.
pub const RAY_GROUND_CHANGES: helio_core::PayloadContract<RayGroundChanges> =
    helio_core::PayloadContract::new("ray_ground_changes");

/// [`RayInstance::flags`]: where its coordinate space slot is (bits 8..16).
pub const RAY_INSTANCE_SPACE_SHIFT: u32 = 8;

impl RayInstance {
    /// The coordinate space slot it is authored in.
    pub fn space(&self) -> u32 {
        (self.flags >> RAY_INSTANCE_SPACE_SHIFT) & 0xff
    }

    /// The row in space slot `space`.
    pub fn in_space(mut self, space: u32) -> Self {
        self.flags = (self.flags & !(0xff << RAY_INSTANCE_SPACE_SHIFT))
            | ((space & 0xff) << RAY_INSTANCE_SPACE_SHIFT);
        self
    }
}
