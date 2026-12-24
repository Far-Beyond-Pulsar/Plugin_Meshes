
// What the lights' full forward evaluation reads
// (`helio_light_api::ForwardLamps`), composed after the program on a device
// with room for it.
@group(0) @binding(13) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(14) var ies_sampler: sampler;
@group(0) @binding(15) var ltc_table: texture_2d<f32>;
@group(0) @binding(16) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(17) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
