/// Retires the faces `ShadowPass` serviced this frame, after their depth has
/// been drawn: publishes each face's matrix and clears its dirty state. One
/// dispatch for all of them, where the pass used to record a buffer copy and
/// five buffer clears per face.
/// `LightMatrix` is six `vec4<u32>`s (96 bytes); its matrix the first four.
const MATRIX_VECS: u32 = 4u;
const FACE_VECS: u32 = 6u;

/// `jobs[0]` is the face count, `jobs[1]` the faces a region of `face_geom_count`
/// holds (it has three regions: movable, static and transmissive casters), and
/// `jobs[2 + i]` the i-th serviced face, with how it was drawn above
/// `MODE_SHIFT`:
/// - drawn in place: its matrix is published;
/// - held (`spread.rs`): only its dynamic layer was drawn, against the
///   published matrix, which stays. Its bits clear only if the light's matrix
///   is that matrix still; otherwise the face stays dirty;
/// - swapped: a spread redraw reached the atlas, drawn against `frozen`, which
///   is published. Its bits clear only if the light's matrix has not moved on.
@group(0) @binding(0) var<storage, read> jobs: array<u32>;
@group(0) @binding(1) var<storage, read> desired: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> published: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> face_dirty: array<u32>;
@group(0) @binding(4) var<storage, read_write> face_pages: array<u32>;
@group(0) @binding(5) var<storage, read_write> face_geom_count: array<u32>;
@group(0) @binding(6) var<storage, read> frozen: array<vec4<u32>>;

const MODE_SHIFT: u32 = 16u;
const HELD: u32 = 1u;
const SWAPPED: u32 = 2u;
const ALL_LAYERS: u32 = 3u;
const ALL_PAGES: u32 = 0xffffffffu;

@compute @workgroup_size(64)
fn retire(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= jobs[0] { return; }
    let face = jobs[2u + gid.x] & ((1u << MODE_SHIFT) - 1u);
    let mode = jobs[2u + gid.x] >> MODE_SHIFT;
    let max_faces = jobs[1];
    var moved = false;
    for (var i = 0u; i < MATRIX_VECS; i++) {
        let at = face * FACE_VECS + i;
        if mode == HELD {
            moved = moved || any(desired[at] != published[at]);
        } else if mode == SWAPPED {
            moved = moved || any(desired[at] != frozen[at]);
            published[at] = frozen[at];
        } else {
            published[at] = desired[at];
        }
    }
    if moved {
        if mode == SWAPPED {
            face_dirty[face] = ALL_LAYERS;
            face_pages[face * 2u] = ALL_PAGES;
            face_pages[face * 2u + 1u] = ALL_PAGES;
        }
        return;
    }
    face_dirty[face] = 0u;
    face_pages[face * 2u] = 0u;
    face_pages[face * 2u + 1u] = 0u;
    face_geom_count[face] = 0u;
    face_geom_count[max_faces + face] = 0u;
    face_geom_count[2u * max_faces + face] = 0u;
}
