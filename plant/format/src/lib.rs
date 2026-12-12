//! Clade file formats (`.agents/CLADE_PLAN.md`).
//!
//! - [`source`]: the instanced plant source (`.plantsrc`), the cook's input. A plant is
//!   pieces (meshes) gathered into prototypes (a twig or branch with its leaves, or a trunk)
//!   and the prototypes placed by transforms. Assets authored as instances (point instancers,
//!   references) keep that structure; a flat mesh is one prototype placed once.
//! - [`cooked`]: the cooked Clade (`.clade`), the same structure with every mesh's chain of
//!   geometry levels: what the editor prepares and the renderer draws.
//! - [`thinning`]: the stable rank and density rules that thin small pieces (and their temporal
//!   rotation).

pub mod cooked;
pub mod thinning;
pub mod source;

/// FNV-1a 64 over `bytes`: the footer of every Clade file.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
