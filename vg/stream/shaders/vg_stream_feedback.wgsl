// Virtual geometry streaming: GPU->CPU page feedback (compute stages only; needs
// the read-write vg_feedback binding). Include after vg_stream.wgsl. The layout
// and the classes are `feedback.rs`.

// The class of an error `ratio` times the threshold it may reach: 0 below it (a
// prefetch), then one every half octave.
fn vg_error_class(ratio: f32) -> u32 {
    if !(ratio > 1.0) { return 0u; }
    return min(u32(2.0 * log2(min(ratio, 1.0e6))) + 1u, 15u);
}

// Record that a page is wanted, and the error on screen without it as a multiple
// of the threshold: the streamer loads the largest first, and keeps by the same
// measure what is in the pool. Bits only accumulate until the host copies and
// clears the buffer, so a page already wanted this much costs one load.
fn vg_want_page(global_page: u32, ratio: f32) {
    let shift = (global_page & 1u) * 16u;
    let error_class = vg_error_class(ratio);
    let word = global_page >> 1u;
    if (((atomicLoad(&vg_feedback[word]) >> shift) & 0xffffu) >> error_class) != 0u { return; }
    atomicOr(&vg_feedback[word], 1u << (shift + error_class));
}

// Resolve a page for drawing: records that it is wanted and returns its slot, or
// VG_PAGE_NOT_RESIDENT (draw the resident parent instead).
fn vg_use_page(global_page: u32, ratio: f32) -> u32 {
    vg_want_page(global_page, ratio);
    return vg_residency[global_page];
}
