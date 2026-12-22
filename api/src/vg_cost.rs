//! When many small meshes on virtual geometry are worth telling the user about: the one place the
//! limits of that Problems finding are kept, for the mesh objects' check (the meshes' plugin) and
//! the stored foliage layers' (the foliage plugin).
//!
//! The measurement behind them (Pulsar-Native#2232): about 3,900 grass meshes drawn as virtual
//! geometry cost 2.4 to 5.4 ms and made 1.3 million cull jobs, against 178 thousand as impostors.
//! That is roughly 0.6 to 1.4 microseconds of GPU time for each instance.

/// A mesh is small when a sphere of this radius, metres, holds it (at its placed scale): grass,
/// flowers, pebbles, small ferns. Such a mesh covers few pixels at most distances, so cluster
/// culling has little to save and costs about as much as for a large one. A larger mesh is left
/// alone: what virtual geometry saves on it can pay for itself.
pub const SMALL_MESH_RADIUS_M: f32 = 1.0;

/// How many small instances on virtual geometry are many. At the measured cost, 1,000 are about
/// 0.6 to 1.4 ms, around a tenth of a 90 fps frame; fewer are not worth a line in the panel.
pub const MANY_SMALL_INSTANCES: usize = 1000;

/// The measurement, in the words both findings use.
pub const SMALL_MESH_COST: &str = "Each one is culled and drawn cluster by cluster, which costs far more than \
     the little of the screen it covers: in a measured forest, 3,900 grass meshes cost 2.4 to 5.4 ms and made \
     about seven times the culling work they made as impostors.";
