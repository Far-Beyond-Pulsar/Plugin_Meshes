// Sizes the seeding dispatch of a virtual geometry cull whose instances are a
// query's result (`cs_seed_instances` in `vg_cull.wgsl`): one thread reads how
// many instance rows the producer wrote this frame and writes the dispatch's
// indirect arguments and the live count. So the seeding costs the instances
// that exist this frame, not the rows the buffer can hold.
//
// Composed in Rust (`seed_args_source()`): the generated `VGC_SEED_*`
// constants, then this file. It reads nothing else of the cull.

// The run's instance count buffer (`helio_vg_format::VgRun::instance_count`):
// word `VGC_SEED_COUNT_WORD` is the rows written this frame.
@group(0) @binding(0) var<storage, read> seed_counts: array<u32>;
// `VgSeed` of `vg_cull.wgsl`, as words: the dispatch (x, y, z), then the live
// rows.
@group(0) @binding(1) var<storage, read_write> seed_out: array<u32, 4>;
// x: the rows the instance buffer holds (the count is clamped to it).
@group(0) @binding(2) var<uniform> seed_limits: vec4<u32>;

@compute @workgroup_size(1)
fn cs_seed_args() {
    var live = 0u;
    if VGC_SEED_COUNT_WORD < arrayLength(&seed_counts) {
        live = min(seed_counts[VGC_SEED_COUNT_WORD], seed_limits.x);
    }
    let groups = (live + 63u) / 64u;
    seed_out[0] = min(groups, VGC_SEED_ROW_GROUPS);
    seed_out[1] = (groups + VGC_SEED_ROW_GROUPS - 1u) / VGC_SEED_ROW_GROUPS;
    seed_out[2] = 1u;
    seed_out[3] = live;
}
