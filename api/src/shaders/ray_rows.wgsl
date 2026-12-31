// The meshes' traced rows (helio-mesh-api `RAY_ROWS_SNIPPET`,
// `//!use mesh_ray_rows`): the instance rows the meshes publish beside the
// frame's TLAS (`helio_mesh_api::RAY_INSTANCES`) and their flags, each TLAS
// instance's transform (`RAY_INSTANCE_TRANSFORMS`) and the coordinate
// spaces' mask groups (`RAY_SPACE_GROUPS`). Needs no binding: a reader of
// the rows alone (a pass binning hits by program) takes this without the
// pools `mesh_ray_surface` reads.

// `helio_mesh_api::RayInstance`, a traced section's row (a hit's: its
// instance's custom data plus its `geometry_index`). `flags` holds the
// `RAY_INSTANCE_*` bits and, at `RAY_INSTANCE_SPACE_SHIFT`, the coordinate
// space slot; `instance` its TLAS instance (its `RayTransform`); `program`
// the frame's `RayPrograms` entry its material is evaluated by (0: the
// table-driven evaluation); `emitter` its emitter slot plus one
// (`RAY_EMITTERS`; 0: not an emitter); `copy_error` how far, in object space,
// its triangles may be off the mesh's surface (0: they are it).
struct RayInstance {
    first_index: u32,
    base_vertex: u32,
    flags: u32,
    material: u32,
    transmission: vec3<f32>,
    instance: u32,
    skinned_vertex: u32,
    program: u32,
    emitter: u32,
    copy_error: f32,
}

// `helio_mesh_api::RAY_INSTANCE_PROXY`: the instance's triangles are in the
// proxy pool, positions and UVs only (a virtual-geometry asset's coarse cut).
const RAY_INSTANCE_PROXY: u32 = 1u;
// `helio_mesh_api::RAY_INSTANCE_MASKED`: a cut-out, its material alpha-tested.
const RAY_INSTANCE_MASKED: u32 = 2u;
// `helio_mesh_api::RAY_INSTANCE_TWO_SIDED`: both faces are outside.
const RAY_INSTANCE_TWO_SIDED: u32 = 4u;
// `helio_mesh_api::RAY_INSTANCE_SKINNED`: positions and normals in the skin
// cache at `skinned_vertex`.
const RAY_INSTANCE_SKINNED: u32 = 8u;
// `helio_mesh_api::RAY_INSTANCE_GROUND`: ground foliage grows on.
const RAY_INSTANCE_GROUND: u32 = 32u;
// `helio_mesh_api::RAY_INSTANCE_CARD`: plants as masked cards over pictures in the proxy pool (`material` their
// first word).
const RAY_INSTANCE_CARD: u32 = 64u;
// `helio_mesh_api::RAY_INSTANCE_CUT`: the drawn surface is a cut chosen by size on screen.
const RAY_INSTANCE_CUT: u32 = 128u;
// `helio_mesh_api::RAY_INSTANCE_CONSTANT_EMISSION`: the surface emits its material row's emission everywhere.
const RAY_INSTANCE_CONSTANT_EMISSION: u32 = 1u << 16u;
// `helio_mesh_api::RAY_INSTANCE_SPACE_SHIFT`: the row's coordinate space slot.
const RAY_INSTANCE_SPACE_SHIFT: u32 = 8u;

fn ray_instance_space(instance: RayInstance) -> u32 {
    return (instance.flags >> RAY_INSTANCE_SPACE_SHIFT) & 0xffu;
}

// `helio_mesh_api::RayTransform`: a TLAS instance's object-to-frame matrix,
// three rows of a 3x4.
struct RayTransform {
    rows: array<vec4<f32>, 3>,
}

fn ray_transform_point(t: RayTransform, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(t.rows[0].xyz, p), dot(t.rows[1].xyz, p), dot(t.rows[2].xyz, p))
        + vec3<f32>(t.rows[0].w, t.rows[1].w, t.rows[2].w);
}

fn ray_transform_vector(t: RayTransform, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(t.rows[0].xyz, v), dot(t.rows[1].xyz, v), dot(t.rows[2].xyz, v));
}

// Whether it mirrors (a negative determinant).
fn ray_transform_mirrors(t: RayTransform) -> bool {
    return dot(t.rows[0].xyz, cross(t.rows[1].xyz, t.rows[2].xyz)) < 0.0;
}

// An object-space normal to the frame: by the inverse transpose (the
// columns of the inverse are the rows' cross products over the
// determinant), not normalized.
fn ray_transform_normal(t: RayTransform, n: vec3<f32>) -> vec3<f32> {
    let r0 = t.rows[0].xyz;
    let r1 = t.rows[1].xyz;
    let r2 = t.rows[2].xyz;
    let c0 = cross(r1, r2);
    let det = dot(r0, c0);
    return vec3<f32>(dot(c0, n), dot(cross(r2, r0), n), dot(cross(r0, r1), n)) / select(det, 1e-30, det == 0.0);
}

// `helio_mesh_api::RAY_SPACE_GROUPS` entries: the group, shared, present.
const RAY_SPACE_GROUP: u32 = 3u;
const RAY_SPACE_SHARED: u32 = 4u;
const RAY_SPACE_PRESENT: u32 = 8u;
// The mask bit of plants' cards (`RAY_INSTANCE_CARD`), which stand in the world's space.
const RAY_CARD_MASK: u32 = 0x40u;

// The TLAS cull mask of a ray of caster classes `classes` (the frame's ray
// caster mask: bit 0 casters that never move, bit 1 those that may, bit 2 partial ones,
// which are the plants' cards) in
// coordinate space `space` (`SceneRay::space`), `entry` that space's
// `RAY_SPACE_GROUPS` entry (unread for a ray of every space): x the mask (0:
// no instance of the space is traced), y 1 where the space's group is shared
// (its candidates are then tested by `ray_instance_space`).
fn ray_space_cull(classes: u32, space: u32, entry: u32) -> vec2<u32> {
    let c = classes & 3u;
    let cards = select(0u, RAY_CARD_MASK, (classes & 4u) != 0u);
    if space == 0u { return vec2<u32>(c * 0x15u | cards, 0u); }
    if (entry & RAY_SPACE_PRESENT) == 0u { return vec2<u32>(0u); }
    let group = entry & RAY_SPACE_GROUP;
    return vec2<u32>((c << (2u * group)) | select(0u, cards, group == 0u), select(0u, 1u, (entry & RAY_SPACE_SHARED) != 0u));
}

// `helio_mesh_api::RayEmitter`: an emitting section instance at its stable
// slot (`RAY_EMITTERS`): its object-to-frame transform, its shape's slot,
// `RAY_EMITTER_*` bits and its space slot in `info`.
struct RayEmitter {
    transform: RayTransform,
    shape: u32,
    info: u32,
    _pad: vec2<u32>,
}

const RAY_EMITTER_LIVE: u32 = 1u;
const RAY_EMITTER_TWO_SIDED: u32 = 2u;
const RAY_EMITTER_MOVABLE: u32 = 4u;
const RAY_EMITTER_SPACE_SHIFT: u32 = 8u;

// `helio_mesh_api::RayEmitterShape`: what a shape emits from (its triangles
// as a `RayInstance` names them, its material and program, its flags) and
// the serial its slot holds it under.
struct RayEmitterShape {
    first_index: u32,
    base_vertex: u32,
    flags: u32,
    material: u32,
    program: u32,
    triangles: u32,
    serial: u32,
    _pad: u32,
}
