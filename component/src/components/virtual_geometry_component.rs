//! Per-instance virtual-geometry tuning (plan:
//! `docs/public/docs/engine-dev/geometry/virtual-geometry.md` section 3 items 2 and 7).
//!
//! Whether a mesh uses virtual geometry at all is the static mesh's own
//! `virtual_geometry` property (seeded from its mesh asset when placed), not
//! this component. A VG mesh with **no** `VirtualGeometryComponent` uses the
//! defaults (tier `Auto`, error scale 1, casts shadows); attaching the
//! component tunes those per instance.
//!
//! The component is its own component-instance entity linked to its owner
//! object through `ComponentOwner`, like `LODComponent`. Its authored values
//! reach the GPU as one [`VgOverrideGpu`] row in the variable-length buffer
//! `vg_instance_overrides` (handles in `vg_instance_overrides::handles`,
//! keyed by the component's entity row), derived from the value on every
//! insert, write, removal and replay ([`VirtualGeometryOverrideRow`]), so
//! however a value is written (a literal, a decode, a property edit) its row
//! is its authored values. The virtual-geometry scene
//! derivation ([`crate::virtual_geometry_instances`]) joins it to the
//! owner's static-mesh instances on the GPU.
//!
//! This component declares no `declare_unfinished_component!`: the issue link
//! that declaration requires does not exist for this feature. Until the
//! virtual-geometry passes are wired into the default graph (task T10) its
//! ledger row is `unverified` instead.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::Reflectable;
use serde::{Deserialize, Serialize};

/// Which raster tier an instance is locked to.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Reflectable)]
pub enum VgTierLock {
    /// Each cluster picks its tier from its projected triangle size. A level
    /// saved with the removed dense-overlap tier loads as this.
    #[default]
    #[serde(alias = "Dense")]
    Auto,
    /// Every cluster of the instance is rasterised by the hardware tier.
    HwRaster,
    /// Every cluster of the instance is rasterised by the software
    /// micro-polygon tier.
    SwRaster,
}

/// Smallest and largest per-instance multiplier of the screen-space error
/// threshold. Finer than 1/64 or coarser than 64x is never what an author
/// wants, and bounding it keeps a typo from collapsing or exploding the cut.
pub const LOD_ERROR_SCALE_RANGE: (f32, f32) = (1.0 / 64.0, 64.0);

/// Reflected per-instance tuning for virtual geometry. See the module doc.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
pub struct VirtualGeometryComponent {
    /// Pin the instance to one raster tier instead of choosing per cluster.
    #[property]
    #[serde(default)]
    pub tier_lock: VgTierLock,

    /// Multiplies the screen-space error threshold for this instance: above 1
    /// keeps coarser clusters (cheaper), below 1 keeps finer ones.
    #[property(min = 0.0625, max = 16.0, step = 0.05)]
    #[serde(default = "default_one")]
    pub lod_error_scale: f32,

    /// Draw only the coarsest cut of the cluster hierarchy (useful for
    /// debugging and for very distant fillers).
    #[property]
    #[serde(default)]
    pub force_root_only: bool,

    /// Whether this instance is drawn into shadow maps.
    #[property]
    #[serde(default = "default_true")]
    pub shadow_caster: bool,
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

impl Default for VirtualGeometryComponent {
    fn default() -> Self {
        Self {
            tier_lock: VgTierLock::Auto,
            lod_error_scale: 1.0,
            force_root_only: false,
            shadow_caster: true,
        }
    }
}

#[world_component]
impl VirtualGeometryComponent {}
