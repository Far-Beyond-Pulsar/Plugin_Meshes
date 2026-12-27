//! What the preparation tests share.

use engine_state::settings::{NS_PROJECT, global_config};

/// Sets the project to bake about the smallest atlas it can: 4 by 4 pictures of
/// 64 texels, one sample a texel and one ray of each kind. For tests of when an
/// atlas is made and where it goes, not of how it looks. The default is 144
/// pictures of up to 448 texels, with nine samples a texel and 18 rays each:
/// more than a device that is the CPU traces in a test's time.
///
/// The settings are the process's, so a test that calls this has its file to
/// itself.
pub fn bake_small_impostors() {
    pulsar_settings::register_all_settings(global_config());
    let impostors = global_config()
        .owner_handle(NS_PROJECT, "impostors")
        .expect("the impostor settings");
    for (key, value) in [
        ("bake_views", 4.0),
        ("bake_resolution", 64.0),
        // Every mesh gets `bake_resolution`, whatever its size.
        ("bake_texel_cm", 0.0),
        ("bake_supersample", 1.0),
        ("bake_occlusion_rays", 1.0),
        ("bake_visibility_rays", 1.0),
    ] {
        impostors.set(key, value).expect(key);
    }
}
