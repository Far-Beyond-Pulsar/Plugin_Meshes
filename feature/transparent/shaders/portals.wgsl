// The portals the layers are drawn through (`portal_shows`): the frame's live
// chains, their stages and holes, and the aperture mask, the frame's own.
@group(0) @binding(22) var<storage, read> portal_chains: array<GpuPortalChain>;
@group(0) @binding(23) var<storage, read> portal_stages: array<GpuPortalStage>;
@group(0) @binding(24) var portal_mask: texture_2d<u32>;
