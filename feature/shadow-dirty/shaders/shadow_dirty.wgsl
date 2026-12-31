//!use shadow_atlas
//!use mesh_frustum
//!use mesh_draw_rows
//!use mesh_skinning
//!use mesh_skin_reach
//!use frame_ray_stream
//!use mesh_shadow_pages
const MAX_FACES: u32 = 1536u;

// ── Structs ───────────────────────────────────────────────────────────────────


// `DrawIndexedIndirect` and `GpuInstanceData`: `mesh_draw_rows`.

struct ShadowDirtyUniforms {
    /// Number of active shadow faces (= shadow_count from SceneResources).
    face_count: u32,
    /// Non-zero: track the pages a moved caster touches. Zero: all pages.
    pages: u32,
    /// Non-zero: every face's movable casters are redrawn, wherever they changed:
    /// `history` starts empty, or the casters are drawn with a count read back
    /// late and that count changed.
    every_face: u32,
    /// The number of this dispatch, from 1.
    frame: u32,
}

// ── Bindings ──────────────────────────────────────────────────────────────────

@group(0) @binding(0) var<storage, read>         instances:      array<GpuInstanceData>;
@group(0) @binding(1) var<storage, read>          movable_draws:  array<DrawIndexedIndirect>;
/// The movable casters as the last dispatch saw them, by the object's row
/// (`GpuInstanceData::object_row`): the order of `movable_draws` is another one
/// whenever the batch is built again, an object's row stays.
@group(0) @binding(2) var<storage, read_write>    history: array<Previous>;
@group(0) @binding(3) var<storage, read>          shadow_matrices:    array<LightMatrix>;
/// Per-face dirty flag (0 = clean, 1 = dirty). Also used as clear-draw count by ShadowPass.
@group(0) @binding(4) var<storage, read_write>    face_dirty:     array<atomic<u32>>;
/// Per-face draw counts that drive multi_draw_indexed_indirect_count, in three
/// MAX_FACES regions: movable, static and transmissive casters. 0 = clean face
/// (no draws); a dirty face gets the list's live count (draw every caster).
/// ShadowPass draws a face it does not know to be dirty with these counts, so
/// a face nothing dirtied runs no vertices at all.
@group(0) @binding(5) var<storage, read_write>    face_geom_count: array<atomic<u32>>;
@group(0) @binding(6) var<uniform>                uniforms:       ShadowDirtyUniforms;
/// Per-caster flags written by ShadowMatrixPass when a light matrix changes.
@group(0) @binding(7) var<storage, read_write>     light_dirty:    array<atomic<u32>>;

/// `hash`: what the caster draws and where, then the dispatch that saw it (0: none).
struct Previous { bounds:vec4f, hash:vec4u }
@group(0) @binding(8) var<storage,read> spaces:array<mat4x4f>;
/// Object Batch's GPU counts, written this frame (`ObjectBatchFrameData::
/// draw_counts_gpu`); word 2 is the movable shadow-caster count.
@group(0) @binding(9) var<storage,read> batch_counts:array<u32>;

/// Per-face 8x8 page masks of the dynamic layer, two words per face (rows 0-3
/// then rows 4-7; bit `row * 8 + column`, rows counted up from the bottom of
/// clip space). `ShadowPass` clears a face's words once it has redrawn it.
@group(0) @binding(11) var<storage, read_write> face_pages: array<atomic<u32>>;

/// The skin cache's instance table (`helio_mesh_api::SKIN_CACHE_ROWS`): a
/// skinned caster's `pose` changes when its silhouette does, which its
/// transform alone does not show. (`skin_cache` is declared for the
/// `mesh_skinning` snippet; this pass reads no vertex of it.)
@group(0) @binding(14) var<storage, read> skin_cache_rows: array<SkinCacheRow>;
@group(0) @binding(15) var<storage, read> skin_cache: array<SkinnedVertex>;

/// The skinned casters a shadow can reach (`SKIN_SHADOW_REACH`): listed by
/// `detect` while the skin cache asks, marked by `reach`, read back by the
/// cache. A stand-in of one entry (never asked) without skinned meshes.
@group(0) @binding(16) var<storage, read_write> skin_reach: SkinReach;

/// Live draw calls in `movable_draws` this frame.
fn movable_count()->u32 { return batch_counts[2]; }
/// Live static and transmissive shadow-caster draws this frame.
fn static_count()->u32 { return batch_counts[1]; }
fn transmissive_count()->u32 { return batch_counts[3]; }

// ── Main ──────────────────────────────────────────────────────────────────────


fn hash_matrix(m:mat4x4f,h:u32)->u32 {
    var result=h;
    for(var c=0u;c<4u;c++){for(var r=0u;r<4u;r++){result=(result^bitcast<u32>(m[c][r]))*16777619u;}}
    return result;
}
/// `face_dirty` bits: the layer of the shadow atlas that must be redrawn.
const DIRTY_DYNAMIC: u32 = 1u;
const DIRTY_STATIC: u32 = 2u;
/// A movable caster moved, appeared or vanished: only the dynamic layer holds
/// movable casters, so the cached static layer (and glass) is left alone.
fn dirty_dynamic_pages(face:u32, pages:vec2u) {
    atomicOr(&face_dirty[face],DIRTY_DYNAMIC);
    atomicStore(&face_geom_count[face],movable_count());
    atomicOr(&face_pages[face*2u],pages.x);
    atomicOr(&face_pages[face*2u+1u],pages.y);
}
fn dirty_dynamic(face:u32) { dirty_dynamic_pages(face,ALL_PAGES); }
/// The light itself changed: both layers are drawn from its matrix.
fn dirty_all(face:u32) {
    atomicOr(&face_dirty[face],DIRTY_DYNAMIC|DIRTY_STATIC);
    atomicStore(&face_geom_count[face],movable_count());
    atomicOr(&face_pages[face*2u],ALL_PAGES.x);
    atomicOr(&face_pages[face*2u+1u],ALL_PAGES.y);
    atomicStore(&face_geom_count[MAX_FACES+face],static_count());
    atomicStore(&face_geom_count[2u*MAX_FACES+face],transmissive_count());
}

/// A movable caster that came, went or changed this frame: the bounds it has now
/// and the ones it had, kept for `touch` to test against every face's frustum.
/// `has`: whether it has bounds now, and whether it had.
struct Changed { bounds: vec4f, previous: vec4f, has: vec4u }
@group(0) @binding(12) var<storage, read_write> changed: array<Changed>;
@group(0) @binding(13) var<storage, read_write> changed_count: array<atomic<u32>>;

fn face_total() -> u32 { return min(uniforms.face_count, arrayLength(&shadow_matrices)); }

// The work is seven small dispatches in this order, so no thread loops over
// every face or every caster:
//   casters -> detect -> vanished -> faces -> pairs -> touch -> reach

/// One thread per light caster (six faces): a face whose matrix changed (its
/// bit of the caster's word) is dirtied in both layers. A movable caster that
/// comes, goes or moves dirties only the faces that see it (`touch`), unless
/// the frame asks for all (`every_face`).
@compute @workgroup_size(64)
fn casters(@builtin(global_invocation_id) gid:vec3u) {
    let caster=gid.x;let count=face_total();
    if caster*6u>=count {return;}
    let moved=atomicExchange(&light_dirty[caster],0u);
    for(var f=caster*6u;f<min(caster*6u+6u,count);f++) {
        if (moved&(1u<<(f-caster*6u)))!=0u {dirty_all(f);} else if uniforms.every_face!=0u {dirty_dynamic(f);}
    }
}

fn add_changed(entry:Changed) {
    let slot=atomicAdd(&changed_count[0],1u);
    if slot<arrayLength(&changed) {changed[slot]=entry;}
}

/// One thread per movable draw, which is one object's: hash what it draws and,
/// if that changed or the object is new, add it to the changed list.
@compute @workgroup_size(64)
fn detect(@builtin(global_invocation_id) gid:vec3u) {
    let tid=gid.x;
    if tid>=min(movable_count(),arrayLength(&movable_draws)) {return;}
    let draw=movable_draws[tid];
    if draw.instance_count==0u {return;}
    let inst=instances[draw.first_instance];
    let row=inst.object_row;
    if row>=arrayLength(&history) {return;}
    // Not `first_instance`: an object that comes or goes shifts the others'.
    var hash=((draw.index_count^2166136261u)*16777619u)^draw.first_index;
    hash=(hash*16777619u)^bitcast<u32>(draw.base_vertex);
    let space=spaces[instance_coordinate_space(inst.flags)];
    hash=hash_matrix(space*inst.transform,hash);
    hash=(hash^inst.flags^inst.mesh_id^inst.material_id)*16777619u;
    if (inst.flags&INSTANCE_FLAG_SKINNED)!=0u && inst.mesh_id<arrayLength(&skin_cache_rows) {
        hash=(hash^skin_cache_rows[inst.mesh_id].pose)*16777619u;
    }
    let bounds=placed_sphere(space,inst.bounds);
    // Listed whether it changed or not: a still caster a face reaches
    // must stay skinned.
    if (inst.flags&INSTANCE_FLAG_SKINNED)!=0u && skin_reach.enabled!=0u {
        let entry=atomicAdd(&skin_reach.count,1u);
        if entry<arrayLength(&skin_reach.entries) {
            skin_reach.entries[entry].sphere=bounds;
            skin_reach.entries[entry].mesh_id=inst.mesh_id;
            atomicStore(&skin_reach.entries[entry].hit,0u);
        }
    }
    let previous=history[row];
    history[row]=Previous(bounds,vec4u(hash,uniforms.frame,0u,0u));
    let seen=previous.hash.y!=0u;
    if seen && previous.hash.x==hash && all(previous.bounds==bounds) {return;}
    add_changed(Changed(bounds,previous.bounds,vec4u(1u,select(0u,1u,seen),0u,0u)));
}

/// One thread per object row: a caster that `detect` saw last time and not now
/// has gone, and its silhouette must be erased.
@compute @workgroup_size(64)
fn vanished(@builtin(global_invocation_id) gid:vec3u) {
    let row=gid.x;
    if row>=arrayLength(&history) {return;}
    let seen=history[row].hash.y;
    if seen==0u || seen==uniforms.frame {return;}
    add_changed(Changed(vec4f(0),history[row].bounds,vec4u(0u,1u,0u,0u)));
    history[row]=Previous(vec4f(0),vec4u(0u));
}

/// One thread per face: keep a face that was dirtied earlier and deferred by
/// the shadow budget drawing to this frame's counts.
@compute @workgroup_size(64)
fn faces(@builtin(global_invocation_id) gid:vec3u) {
    let f=gid.x;
    if f>=face_total() {return;}
    let pending=atomicLoad(&face_dirty[f]);
    if (pending&DIRTY_DYNAMIC)!=0u {
        atomicStore(&face_geom_count[f],movable_count());
    }
    if (pending&DIRTY_STATIC)!=0u {
        atomicStore(&face_geom_count[MAX_FACES+f],static_count());
        atomicStore(&face_geom_count[2u*MAX_FACES+f],transmissive_count());
    }
}

fn changed_total()->u32 {return min(atomicLoad(&changed_count[0]),arrayLength(&changed));}
fn listed_total()->u32 {return min(atomicLoad(&skin_reach.count),arrayLength(&skin_reach.entries));}

/// Casters and faces of one workgroup of `touch` and `reach`: 64 pairs.
const PAIR_CASTERS: u32 = 8u;
const PAIR_FACES: u32 = 8u;
/// The most workgroups a dispatch takes along one axis (WebGPU's limit): more
/// casters than that goes on along z.
const AXIS_GROUPS: u32 = 65535u;

/// Indirect dispatch arguments of `touch`, then of `reach`. Bound by `pairs`
/// alone, since a dispatch cannot write the arguments it reads.
@group(1) @binding(0) var<storage, read_write> pair_args: array<u32>;

fn write_pairs(at:u32,casters:u32) {
    let groups=(casters+PAIR_CASTERS-1u)/PAIR_CASTERS;
    pair_args[at]=min(groups,AXIS_GROUPS);
    pair_args[at+1u]=(face_total()+PAIR_FACES-1u)/PAIR_FACES;
    pair_args[at+2u]=(groups+AXIS_GROUPS-1u)/AXIS_GROUPS;
}

@compute @workgroup_size(1)
fn pairs() {
    write_pairs(0u,changed_total());
    write_pairs(3u,listed_total());
}

/// The caster a thread of `touch` or `reach` tests.
fn pair_caster(group:vec3u,local:vec3u)->u32 {
    return (group.z*AXIS_GROUPS+group.x)*PAIR_CASTERS+local.x;
}

/// One thread per changed caster and face: dirty the pages of the face the caster
/// touches. Test both positions: moving OUT of a page must erase the old
/// silhouette there. Anything else in the face keeps its cached depth.
@compute @workgroup_size(PAIR_CASTERS,PAIR_FACES)
fn touch(
    @builtin(workgroup_id) group:vec3u,
    @builtin(local_invocation_id) local:vec3u,
    @builtin(global_invocation_id) gid:vec3u,
) {
    let i=pair_caster(group,local);let f=gid.y;
    if i>=changed_total() || f>=face_total() || shadow_matrices[f].atlas.z==0.0 {return;}
    // Nothing is left to add to a face that is redrawn whole.
    if face_has(f,ALL_PAGES) {return;}
    let c=changed[i];
    let has_bounds=c.has.x!=0u;
    let has_previous=c.has.y!=0u;
    let m=shadow_matrices[f].mat;
    let planes=extract_frustum_planes(m);
    let now=has_bounds && sphere_vs_frustum(c.bounds.xyz,c.bounds.w,planes);
    let before=has_previous && sphere_vs_frustum(c.previous.xyz,c.previous.w,planes);
    if !(now || before) {return;}
    var pages=ALL_PAGES;
    if uniforms.pages!=0u {
        pages=vec2u(0u);
        if has_bounds {pages|=sphere_pages(m,c.bounds.xyz,c.bounds.w);}
        if has_previous {pages|=sphere_pages(m,c.previous.xyz,c.previous.w);}
    }
    // A crowd dirties the same few pages: only the first of it writes them.
    if !face_has(f,pages) {dirty_dynamic_pages(f,pages);}
}

/// Whether the face's dynamic layer is already dirty in all of `pages`.
fn face_has(face:u32,pages:vec2u)->bool {
    let held=vec2u(atomicLoad(&face_pages[face*2u]),atomicLoad(&face_pages[face*2u+1u]));
    return (atomicLoad(&face_dirty[face])&DIRTY_DYNAMIC)!=0u && all((held&pages)==pages);
}

/// One thread per listed skinned caster and face: mark the casters a face
/// draws, whose shadows are on screen.
@compute @workgroup_size(PAIR_CASTERS,PAIR_FACES)
fn reach(
    @builtin(workgroup_id) group:vec3u,
    @builtin(local_invocation_id) local:vec3u,
    @builtin(global_invocation_id) gid:vec3u,
) {
    let i=pair_caster(group,local);let f=gid.y;
    if i>=listed_total() || f>=face_total() || shadow_matrices[f].atlas.z==0.0 {return;}
    if atomicLoad(&skin_reach.entries[i].hit)!=0u {return;}
    let sphere=skin_reach.entries[i].sphere;
    if sphere_vs_frustum(sphere.xyz,sphere.w,extract_frustum_planes(shadow_matrices[f].mat)) {
        atomicStore(&skin_reach.entries[i].hit,1u);
    }
}
