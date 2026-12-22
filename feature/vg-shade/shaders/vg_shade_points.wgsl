// The shade's points as the materials' binning reads them
// (`helio_mats::compute`, `MaterialKernel::points`): the screen's pixels in
// tile order (`vgs_point_of`, `vg_common.wgsl`: `vis_resolve` writes them so), each
// with the program `vis_resolve` found for its surface. A pixel without virtual
// geometry is VGS_INVALID, which is MATERIAL_POINT_NONE.

struct VgPointParams {
    width: u32,
    height: u32,
    flags: u32,
    _p: u32,
    pixel_count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> vg_point_params: VgPointParams;
@group(0) @binding(1) var<storage, read> vg_pixel_program: array<u32>;

fn material_point_count() -> u32 {
    return vg_point_params.pixel_count;
}

fn material_point_program(i: u32) -> u32 {
    return vg_pixel_program[i];
}
