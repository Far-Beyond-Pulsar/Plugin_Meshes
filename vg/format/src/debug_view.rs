//! The virtual-geometry debug views: stable ids, names, descriptions and the
//! shared WGSL constants (plan `.agents/plans/virtual-geometry.md` section 12,
//! "Debug views").
//!
//! Every view is a renderer-wide debug mode (`Renderer::set_debug_mode`) that
//! `helio-pass-vg-shade` advertises through `RenderPass::debug_views` under the
//! category [`CATEGORY`]. The ids are stable (never renumbered): `20`/`21` are
//! the original triangle/cluster views, the rest start at [`FIRST_ID`]. The
//! shade pass writes the colours into the G-buffer albedo and says so
//! (`RenderPass::debug_view_unlit`), so lighting shows them as they are.

/// Category shown by the editor's debug-view menu and the demo's cycler.
pub const CATEGORY: &str = "Virtual Geometry";
/// First id of the views added after the original two.
pub const FIRST_ID: u32 = 100;
/// One past the last id reserved for the virtual-geometry views
/// (`FIRST_ID..END_ID`).
pub const END_ID: u32 = 128;
/// Environment variable naming a view (id or [`VgDebugView::key`]) to select
/// at renderer creation; meant for tests and headless captures.
pub const ENV_VAR: &str = "VG_DEBUG_VIEW";

/// One virtual-geometry debug view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VgDebugView {
    /// Hashed colour per physical triangle.
    TriangleId = 20,
    /// Hashed colour per physical cluster.
    ClusterId = 21,
    /// Cluster coarseness (error-derived DAG depth proxy), heat ramp.
    LodLevel = 100,
    /// Selected cluster error relative to the asset extent.
    DetailRatio = 101,
    /// Projected triangle area in pixels.
    TriangleSize = 102,
    /// Raster tier that produced the pixel.
    RasterTier = 103,
    /// Software-raster overdraw per 16x16 tile.
    SwOverdraw = 104,
    /// Software triangles overlapping each tile (the dense-tile trigger).
    DenseOverlap = 105,
    /// The dense-tile mask.
    DenseMask = 106,
    /// Page residency / streaming pressure.
    PageResidency = 107,
    /// Which cull stage the cluster just survived (phase, frustum, cone, error margins).
    CullSurvival = 108,
    /// Projected cluster error divided by tau.
    ErrorVsTau = 109,
    /// Hashed colour per instance.
    Instance = 110,
    /// Resolved barycentrics.
    Barycentrics = 111,
    /// Normal decoded from the vis-buffer triangle.
    VisNormal = 112,
    /// Material bin.
    MaterialBin = 113,
    /// Which pixels the virtual-geometry shade wrote.
    VgMask = 114,
    /// Composed plants: hashed colour per plant piece (the same at every level).
    PlantPart = 115,
    /// Composed plants: the cooked level each piece draws at.
    PlantLevel = 116,
    /// Composed plants: each piece's thinning rank.
    PlantRank = 117,
    /// Composed plants: how much a surviving piece is enlarged.
    PlantGrow = 118,
    /// Composed plants against other virtual geometry.
    PlantTier = 119,
    /// NOT a registered view and not in [`ALL`]: the renderer-wide "Ray Trace vs
    /// Raster" mode ([`RAY_VS_RASTER_MODE`]), which the deferred lighting pass
    /// registers. The shade pass runs the debug pass for it so that virtual
    /// geometry pixels are painted from the per-pixel source `vis_resolve`
    /// recorded ([`pixel_source`]), not guessed from other passes' state.
    RayVsRaster = 33,
    /// NOT a registered view and not in [`ALL`]: an editor's highlight of one prototype of a
    /// composed plant (`composed::ComposedHeader::highlight`). The debug pass darkens every other
    /// virtual-geometry pixel's albedo and leaves the prototype's own; unlike the views its id is
    /// past [`END_ID`], so the picture stays lit.
    PlantHighlight = PLANT_HIGHLIGHT_MODE,
}

/// The renderer debug mode of [`VgDebugView::PlantHighlight`].
pub const PLANT_HIGHLIGHT_MODE: u32 = END_ID;

/// The renderer debug mode of "Ray Trace vs Raster" (registered by the deferred
/// lighting pass; ours only paints the virtual-geometry pixels of it).
pub const RAY_VS_RASTER_MODE: u32 = 33;

/// What produced a pixel's visible surface. `vis_resolve` writes it per pixel
/// from the candidate that actually won, and the debug views read it; mirrored
/// as `VGS_SRC_*` in `vg_common.wgsl`.
pub mod pixel_source {
    /// Not virtual geometry (classic raster, voxel ray tracing, sky).
    pub const NONE: u32 = 0;
    /// Tier 1 hardware raster.
    pub const HW: u32 = 1;
    /// Tier 2 compute micro-raster (64-bit atomic or tiled).
    pub const SW: u32 = 2;
    /// Tier 3 dense-tile depth peel.
    pub const DENSE: u32 = 3;
    /// Tier 3 ray query.
    pub const RT: u32 = 4;
}

/// Every view in menu order.
pub const ALL: [VgDebugView; 22] = [
    VgDebugView::TriangleId,
    VgDebugView::ClusterId,
    VgDebugView::LodLevel,
    VgDebugView::DetailRatio,
    VgDebugView::TriangleSize,
    VgDebugView::RasterTier,
    VgDebugView::SwOverdraw,
    VgDebugView::DenseOverlap,
    VgDebugView::DenseMask,
    VgDebugView::PageResidency,
    VgDebugView::CullSurvival,
    VgDebugView::ErrorVsTau,
    VgDebugView::Instance,
    VgDebugView::Barycentrics,
    VgDebugView::VisNormal,
    VgDebugView::MaterialBin,
    VgDebugView::VgMask,
    VgDebugView::PlantPart,
    VgDebugView::PlantLevel,
    VgDebugView::PlantRank,
    VgDebugView::PlantGrow,
    VgDebugView::PlantTier,
];

impl VgDebugView {
    /// The renderer debug mode of this view.
    pub const fn id(self) -> u32 {
        self as u32
    }

    /// The view for a renderer debug mode, if it is one of ours.
    pub fn from_id(id: u32) -> Option<Self> {
        ALL.iter().copied().find(|view| view.id() == id)
    }

    /// Like [`Self::from_id`] but also the modes we paint without registering:
    /// [`RAY_VS_RASTER_MODE`] and [`PLANT_HIGHLIGHT_MODE`]. Use this to decide whether the
    /// debug pass runs; use [`Self::from_id`] for menus, categories and legends.
    pub fn from_active_id(id: u32) -> Option<Self> {
        Self::from_id(id).or(match id {
            RAY_VS_RASTER_MODE => Some(Self::RayVsRaster),
            PLANT_HIGHLIGHT_MODE => Some(Self::PlantHighlight),
            _ => None,
        })
    }

    /// Menu name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::TriangleId => "Triangle ID",
            Self::ClusterId => "Cluster ID",
            Self::LodLevel => "LOD Level",
            Self::DetailRatio => "Detail vs Root",
            Self::TriangleSize => "Triangle Size",
            Self::RasterTier => "Raster Tier",
            Self::SwOverdraw => "SW Overdraw",
            Self::DenseOverlap => "Dense Tile Overlap",
            Self::DenseMask => "Dense Tile Mask",
            Self::PageResidency => "Page Residency",
            Self::CullSurvival => "Culling Survival",
            Self::ErrorVsTau => "Error vs Tau",
            Self::Instance => "Instance ID",
            Self::Barycentrics => "Barycentrics",
            Self::VisNormal => "Vis Normal",
            Self::MaterialBin => "Material Bin",
            Self::VgMask => "Classic vs VG Mask",
            Self::PlantPart => "Plant Pieces",
            Self::PlantLevel => "Plant Piece Level",
            Self::PlantRank => "Plant Thinning Rank",
            Self::PlantGrow => "Plant Enlargement",
            Self::PlantTier => "Composed Plants",
            Self::RayVsRaster => "Ray Trace vs Raster",
            Self::PlantHighlight => "Plant Highlight",
        }
    }

    /// Short lowercase key accepted by [`parse`].
    pub const fn key(self) -> &'static str {
        match self {
            Self::TriangleId => "triangle",
            Self::ClusterId => "cluster",
            Self::LodLevel => "lod",
            Self::DetailRatio => "detail",
            Self::TriangleSize => "tri_size",
            Self::RasterTier => "tier",
            Self::SwOverdraw => "sw_overdraw",
            Self::DenseOverlap => "dense_overlap",
            Self::DenseMask => "dense_mask",
            Self::PageResidency => "residency",
            Self::CullSurvival => "cull",
            Self::ErrorVsTau => "error",
            Self::Instance => "instance",
            Self::Barycentrics => "bary",
            Self::VisNormal => "normal",
            Self::MaterialBin => "material",
            Self::VgMask => "mask",
            Self::PlantPart => "plant_part",
            Self::PlantLevel => "plant_level",
            Self::PlantRank => "plant_rank",
            Self::PlantGrow => "plant_grow",
            Self::PlantTier => "plant_tier",
            Self::RayVsRaster => "ray_vs_raster",
            Self::PlantHighlight => "plant_highlight",
        }
    }

    /// One-line description.
    pub const fn description(self) -> &'static str {
        match self {
            Self::TriangleId => "Hashed colour per physical triangle of the selected cut",
            Self::ClusterId => "Hashed colour per physical cluster of the selected cut",
            Self::LodLevel => {
                "Coarseness of the selected cluster (error-derived DAG depth): blue finest, red coarsest"
            }
            Self::DetailRatio => {
                "Selected cluster error relative to its asset's extent: blue near full detail, red near the root"
            }
            Self::TriangleSize => {
                "Projected triangle area in pixels: red sub-pixel, green a few pixels, blue large"
            }
            Self::RasterTier => {
                "Raster tier: blue hardware (shade by cluster size), green micro-triangle software, orange dense, magenta ray traced"
            }
            Self::SwOverdraw => {
                "Software-raster depth complexity per 16x16 tile (pixel hits / 256); drives dense-tile selection"
            }
            Self::DenseOverlap => {
                "Software triangles overlapping each 16x16 tile; drives dense-tile selection"
            }
            Self::DenseMask => "Tiles classified dense this frame (orange) over the software-tile coverage (grey)",
            Self::PageResidency => {
                "Streaming: green refined, teal leaf, red fallback parent awaiting its child page (brighter = more urgent)"
            }
            Self::CullSurvival => {
                "Cull survivors: green phase 0, yellow phase-1 recovery after occlusion; cyan frustum edge, magenta backface edge, red near the error limit"
            }
            Self::ErrorVsTau => {
                "Projected error divided by tau: blue far from refining, red about to refine, magenta above tau (fallback)"
            }
            Self::Instance => "Hashed colour per virtual-geometry instance",
            Self::Barycentrics => "Resolved perspective-correct barycentrics as RGB",
            Self::VisNormal => "World-space normal decoded from the vis-buffer triangle",
            Self::MaterialBin => "Material bin the pixel is shaded in",
            Self::VgMask => "Green pixels were shaded by virtual geometry, grey by the classic path",
            Self::PlantPart => "Composed plants: one colour per twig, spray or leaf, the same at every level; other virtual geometry grey",
            Self::PlantLevel => "Composed plants: the cooked level each piece draws at, blue full detail to red the coarsest (level 7+)",
            Self::PlantRank => "Composed plants: each piece's thinning rank, blue kept first to red dropped first (thinned pieces are not drawn)",
            Self::PlantGrow => "Composed plants: how much a surviving piece is enlarged to keep its covered area, blue none to red 4x and more",
            Self::PlantTier => "Green composed plant pieces, blue other virtual geometry",
            Self::RayVsRaster => {
                "Per-pixel source of the visible surface: warm = rasterized, cool = ray traced (see legend)"
            }
            Self::PlantHighlight => "One building block of a composed plant as it is, everything else dark",
        }
    }
}

/// `VG_DEBUG_VIEW` style text: a decimal id (`"100"`) or a [`VgDebugView::key`].
pub fn parse(text: &str) -> Option<VgDebugView> {
    let text = text.trim();
    if let Ok(id) = text.parse::<u32>() {
        return VgDebugView::from_id(id);
    }
    let lower = text.to_ascii_lowercase();
    ALL.iter().copied().find(|view| view.key() == lower)
}

/// The view named by [`ENV_VAR`], if set and valid.
pub fn from_env() -> Option<VgDebugView> {
    parse(&std::env::var(ENV_VAR).ok()?)
}

/// `VGDBG_*` WGSL constants generated from the Rust ids so the two cannot drift.
pub fn wgsl_constants() -> String {
    use std::fmt::Write;
    let mut s = String::new();
    for view in ALL {
        let name = view.key().to_ascii_uppercase();
        let _ = writeln!(s, "const VGDBG_{name}: u32 = {}u;", view.id());
    }
    // Painted but not registered by us (see [`VgDebugView::RayVsRaster`]).
    let _ = writeln!(
        s,
        "const VGDBG_RAY_VS_RASTER: u32 = {}u;",
        RAY_VS_RASTER_MODE
    );
    let _ = writeln!(
        s,
        "const VGDBG_PLANT_HIGHLIGHT: u32 = {PLANT_HIGHLIGHT_MODE}u;"
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_stable_and_in_range() {
        let mut ids: Vec<u32> = ALL.iter().map(|v| v.id()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), ALL.len());
        for view in ALL {
            assert!(
                view.id() == 20 || view.id() == 21 || (FIRST_ID..END_ID).contains(&view.id()),
                "{view:?}"
            );
            assert_eq!(VgDebugView::from_id(view.id()), Some(view));
            assert_eq!(parse(view.key()), Some(view));
            assert_eq!(parse(&view.id().to_string()), Some(view));
            assert!(!view.name().is_empty());
        }
        // The original F3/F4 modes keep their ids.
        assert_eq!(VgDebugView::TriangleId.id(), 20);
        assert_eq!(VgDebugView::ClusterId.id(), 21);
        assert_eq!(parse("nonsense"), None);
        assert_eq!(parse("7"), None);
    }

    #[test]
    fn ray_vs_raster_is_painted_but_not_registered() {
        assert!(!ALL.contains(&VgDebugView::RayVsRaster));
        assert_eq!(VgDebugView::from_id(33), None);
        assert_eq!(
            VgDebugView::from_active_id(33),
            Some(VgDebugView::RayVsRaster)
        );
        assert_eq!(VgDebugView::RayVsRaster.id(), RAY_VS_RASTER_MODE);
        assert_eq!(parse("33"), None);
        assert!(wgsl_constants().contains("const VGDBG_RAY_VS_RASTER: u32 = 33u;"));
        // The highlight is painted, in no menu, and past the ids lighting shows unlit.
        assert!(!ALL.contains(&VgDebugView::PlantHighlight));
        assert_eq!(VgDebugView::from_id(PLANT_HIGHLIGHT_MODE), None);
        assert_eq!(
            VgDebugView::from_active_id(PLANT_HIGHLIGHT_MODE),
            Some(VgDebugView::PlantHighlight)
        );
        assert!(!(FIRST_ID..END_ID).contains(&PLANT_HIGHLIGHT_MODE));
        // The five pixel sources are distinct, stable codes.
        let codes = [
            pixel_source::NONE,
            pixel_source::HW,
            pixel_source::SW,
            pixel_source::DENSE,
            pixel_source::RT,
        ];
        assert_eq!(codes, [0, 1, 2, 3, 4]);
    }
}
