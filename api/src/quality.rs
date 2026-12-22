//! The project choices the meshes' settings follow for plants and trees: a group
//! of these names, registered by whoever offers the choices (the foliage
//! plugin's front page), gives the settings that name them their values
//! (`helio_settings::Follows`). Without such a group each has its own.

/// The group that holds the choices.
pub const GROUP: &str = "foliage";

/// How finely a tree close to the camera is drawn: [`LEVELS`].
pub const NEAR_DETAIL: &str = "near_detail";
/// Where a tree turns into its flat stand-in: [`DISTANCES`].
pub const SIMPLIFY_DISTANCE: &str = "simplify_distance";
/// How finely trees far away are drawn: [`LEVELS`].
pub const FAR_DETAIL: &str = "far_detail";
/// How a tree and its stand-in change over: [`HANDOVERS`].
pub const HANDOVER: &str = "handover";

/// The options of a detail choice, besides Custom.
pub const LEVELS: [&str; 4] = ["low", "medium", "high", "ultra"];
/// The options of [`SIMPLIFY_DISTANCE`], besides Custom.
pub const DISTANCES: [&str; 4] = ["near", "medium", "far", "farthest"];
/// The options of [`HANDOVER`], besides Custom.
pub const HANDOVERS: [&str; 4] = ["instant", "short", "smooth", "long"];
