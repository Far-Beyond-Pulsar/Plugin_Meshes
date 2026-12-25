// The part of the culled draws this run of the texture feedback measures
// (`helio_mats::feedback::FeedbackSlice`): each indirect record again, drawing
// one in `share` of its instances. The records keep their places, so the
// material segments' offsets and counts hold for the copy.

struct DrawIndexedIndirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

struct Params {
    // Records the segments span.
    records: u32,
    slice: u32,
    share: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> draws: array<DrawIndexedIndirect>;
@group(0) @binding(2) var<storage, read_write> sliced: array<DrawIndexedIndirect>;

// `n * k / share` without the product's overflow.
fn part(n: u32, k: u32) -> u32 {
    return (n / params.share) * k + (n % params.share) * k / params.share;
}

@compute @workgroup_size(64)
fn cs_slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let record = id.x;
    if record >= params.records {
        return;
    }
    var draw = draws[record];
    let k = (params.slice + draw.first_instance) % params.share;
    let first = part(draw.instance_count, k);
    draw.instance_count = part(draw.instance_count, k + 1u) - first;
    draw.first_instance += first;
    sliced[record] = draw;
}
