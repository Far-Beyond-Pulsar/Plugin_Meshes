//! The project's `virtual_geometry` settings group: static meshes drawn as clusters of triangles
//! streamed at the detail each one's size on screen needs (plan:
//! `.agents/plans/virtual-geometry.md` sections 3 item 5 and 7).
//!
//! [`VirtualGeometrySettings`] is the typed view the renderer's integration reads every frame and
//! pushes to the passes; the renderer maps [`VirtualGeometryMode`] onto `helio_vg_format::VgMode`.
//! The allowed error is in display pixels; each graph converts it (`helio_vg_stream::VgSettings`).

use helio_settings::{
    Group, Resolved, WasUnit, advanced, after_restart, choice, display_pixels, integer, live,
    number, only_when, pick, replaces, toggle,
};
use pulsar_config::ConfigManager;

/// Largest visible-cluster ceiling the visibility id layout can address
/// (`helio_vg_format::MAX_VISIBLE_CLUSTERS`, 25 bits).
pub const MAX_VISIBLE_CLUSTERS_LIMIT: u32 = 1 << 25;
const MIN_VISIBLE_CLUSTERS: u32 = 4096;

/// Which virtual-geometry pipeline runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VirtualGeometryMode {
    /// Each cluster takes the raster its size on screen suits.
    #[default]
    Auto,
    /// Everything through hardware raster (a debugging and comparison mode).
    ForceHwRaster,
    /// Virtual geometry off: every mesh draws through the classic path.
    Off,
}

impl VirtualGeometryMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::ForceHwRaster, Self::Off];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ForceHwRaster => "force_hw_raster",
            Self::Off => "off",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == value)
    }

    /// Whether any instance may be virtual-geometry active.
    pub fn is_on(self) -> bool {
        self != Self::Off
    }
}

const PAGE: &str = "Detail";
const LIMITS: &str = "Limits";
const MEMORY: &str = "Detail Memory";

/// A host lists this with its other settings groups.
pub static VIRTUAL_GEOMETRY: Group = Group {
    key: "virtual_geometry",
    title: "Virtual Geometry",
    description: "Very detailed static meshes drawn at the detail their size on screen needs, for meshes with Virtual Geometry on",
    settings: &[
        advanced(live(pick(
            "mode",
            "Mode",
            PAGE,
            &[
                choice("auto", "On"),
                choice("force_hw_raster", "On, Plain Drawing (for comparing)"),
                choice("off", "Off"),
            ],
            "auto",
            "Off draws every mesh in full, whatever its own Virtual Geometry switch says. Near trees of foliage layers are not affected: Clade is their switch. Plain Drawing is for finding a fault",
        ))),
        advanced(display_pixels(replaces(
            "tau_pixels",
            WasUnit::RenderPixels,
            live(number(
                "shape_error",
                "Shape Error",
                PAGE,
                (0.1, 16.0, 0.01),
                1.33,
                "How far a simplified mesh may be from its real shape on the display. Higher draws fewer triangles and looks coarser; half the value draws up to four times as many",
            )),
        ))),
        advanced(live(number(
            "plant_detail",
            "Plant Detail",
            PAGE,
            (0.1, 1.0, 0.05),
            helio_vg_format::DEFAULT_CROWDED_ERROR as f64,
            "How fine plants are drawn, and any other mesh with more triangles than the pixels it covers, the more of them the coarser. At 1 even the worst leaf keeps to Shape Error; at 0.35 nearly all still do, and plants take about a quarter of the triangles and less memory. Shadows and reflections stay as they are",
        ))),
        advanced(live(number(
            "level_hysteresis",
            "Level Hysteresis",
            PAGE,
            (0.0, 1.0, 0.05),
            0.25,
            "How much closer to the threshold a part of a mesh must get before it changes back to the coarser level, so a camera that wavers about one distance does not make it flip. Higher keeps fine detail a little longer and draws somewhat more. 0: the level depends only on the view",
        ))),
        advanced(live(number(
            "level_fade_band",
            "Level Cross-fade",
            PAGE,
            (0.0, 1.0, 0.05),
            0.0,
            "While a level is about to change, both levels draw complementary pixels: the change spreads over this share of the threshold past it instead of popping at it. Costs the triangles of both levels for those parts, and replaces Level Hysteresis while it is on. 0: off",
        ))),
        advanced(live(number(
            "prefetch_factor",
            "Load Ahead",
            PAGE,
            (1.0, 8.0, 0.25),
            2.0,
            "How early finer detail is loaded before it is needed. Higher shows fewer moments of coarse shapes as you approach and keeps more in video memory. 1: only when needed",
        ))),
        advanced(live(toggle(
            "ask_in_view",
            "Load Only What Is in View",
            MEMORY,
            false,
            "Close to a large mesh, parts beside the picture ask for full detail too; on, they do not, which takes less memory. Off: as before. A picture that stands still is the same; when the camera turns, the edge can be coarse for a moment",
        ))),
        advanced(only_when(
            "ask_in_view",
            "true",
            live(number(
                "ask_margin",
                "Margin Around the View (%)",
                MEMORY,
                (0.0, 50.0, 1.0),
                10.0,
                "How far beside the picture detail still loads, as a share of its width and height on every side. Higher keeps the edge sharper in a turn and takes more memory",
            )),
        )),
        advanced(live(number(
            "fallback_relative_error",
            "Simple Copy Error",
            PAGE,
            (0.0001, 0.25, 0.001),
            0.01,
            "How far, as a share of the mesh's radius, its simple copy may be from the real shape. The copy is what shadows and rays see, and what shows until the detail has loaded. Lower is closer and takes more video memory. A mesh can set its own in the mesh viewer",
        ))),
        advanced(after_restart(toggle(
            "keep_thin_shapes",
            "Keep Thin Shapes",
            PAGE,
            false,
            "Simplified vines, roots and grass are widened so that they do not get thinner and fade out with distance; close to it their outline is a little less exact. Turning it on or off prepares every mesh with virtual geometry again. Meshes too intricate for the ordinary way always do this",
        ))),
        advanced(live(number(
            "fallback_largest_error",
            "Simple Copy Error, Large Meshes (m)",
            PAGE,
            (0.001, 10.0, 0.001),
            0.02,
            "How far a simple copy may be from the real shape, however large the mesh. Terrain and cliffs need it: a share of their radius is metres, and their dips would lie in the shadow of the copy. Kept as far as Simple Copies Memory allows, the furthest off first. A mesh that sets its own error is not held to it",
        ))),
        advanced(live(number(
            "coarsest_copy_error",
            "Coarsest Copy",
            PAGE,
            (0.0, 0.25, 0.01),
            0.0,
            "Saves video memory: how far, as a share of the mesh's radius, a simple copy may be from the real shape where that keeps at least 80 % of the surface. Shadows and reflections of most meshes get rougher; the meshes themselves do not. 0.05 takes about half the memory. 0: off, copies are as close as Simple Copy Error says",
        ))),
        advanced(live(integer(
            "fallback_budget_mb",
            "Simple Copies Memory (MiB)",
            LIMITS,
            (0, 16_384),
            0,
            "Video memory for the simple copies of all meshes together. When they need more, copies get rougher one by one, the ones it shows least on first, but never rougher than Simple Copy Error allows, even over this limit. The structure ray tracing keeps over each copy comes on top. 0: automatic, what that needs and 256 MiB more",
        ))),
        advanced(live(toggle(
            "two_phase_occlusion",
            "Leave Out What Is Hidden",
            PAGE,
            true,
            "Pieces that lie behind others are not drawn: checked against the last frame and again against this one, so nothing appears a frame late. Off: they are drawn too, in a dense scene about three times as many. The picture is the same; for finding a fault",
        ))),
        advanced(live(toggle(
            "fit_cut_outs",
            "Trimmed Cut-Out Drawing",
            PAGE,
            true,
            "Pieces of leaves, grass and two-sided surfaces cost only the triangles they hold. Off: each costs as much as a full piece. The picture is the same; for finding a fault",
        ))),
        advanced(live(number(
            "compute_edge",
            "Small Triangles Up To (pixels)",
            PAGE,
            (0.0, 32.0, 1.0),
            4.0,
            "Pieces of solid surfaces whose triangles are all shorter than this on screen are drawn by a compute shader, which is faster for tiny ones and slower for larger ones. The picture is the same. 0: never. Which value is fastest depends on the card",
        ))),
        advanced(live(number(
            "compute_edge_leaves",
            "Small Triangles of Leaves Up To (pixels)",
            PAGE,
            (0.0, 32.0, 1.0),
            4.0,
            "The same for leaves, grass and other cut-out or two-sided surfaces, which cost the compute shader more for each pixel. The picture is the same. 0: never",
        ))),
        advanced(live(number(
            "tile_density_limit",
            "Crowded Spot Limit",
            LIMITS,
            (0.0, 256.0, 1.0),
            helio_vg_format::DEFAULT_TILE_DENSITY_LIMIT as f64,
            "The most triangles per pixel in one spot of the screen before the meshes there get coarser. It only acts where very many overlap and keeps such spots from stalling the frame. 0: no limit",
        ))),
        advanced(live(integer(
            "page_budget_mb",
            "Detail Memory (MiB)",
            MEMORY,
            (0, 65_536),
            0,
            "The most video memory loaded detail may take; only what the view needs is used. Too little and meshes stay coarse, evenly over the picture. 0: automatic, what the card has free, but at least 512. At most about 2,000 on any card",
        ))),
        advanced(live(toggle(
            "coarser_when_full",
            "Coarser When Memory Is Full",
            MEMORY,
            false,
            "When the view needs more than Detail Memory, all meshes get a little coarser together until it fits. Off: Shape Error stays, and the pieces that show least wait. Shadows and reflections keep their own copies",
        ))),
        advanced(display_pixels(only_when(
            "coarser_when_full",
            "true",
            live(number(
                "coarser_limit",
                "Coarsest Shape Error When Full",
                MEMORY,
                (1.0, 64.0, 0.5),
                16.0,
                "How far Shape Error may rise while Detail Memory is full. Never below Shape Error itself",
            )),
        ))),
        advanced(live(integer(
            "page_uploads",
            "Detail Loaded per Frame (pages)",
            MEMORY,
            (1, 256),
            16,
            "How many pieces of 128 KiB one frame loads. Higher shows full detail sooner after a move or a cut, and can cost frame time while it loads",
        ))),
        advanced(live(integer(
            "swap_budget_ms",
            "Loading Budget (ms a frame)",
            MEMORY,
            (0, 1000),
            4,
            "The most time a frame spends switching meshes over to their loaded detail. Lower avoids hitches while a level loads, higher finishes sooner. 0: all at once",
        ))),
        advanced(live(integer(
            "max_visible_clusters",
            "Most Clusters Drawn",
            LIMITS,
            (
                MIN_VISIBLE_CLUSTERS as i64,
                MAX_VISIBLE_CLUSTERS_LIMIT as i64,
            ),
            4_194_304,
            "The most pieces of 128 triangles one frame may draw. Memory grows only as a scene needs it; too low and pieces of meshes are missing",
        ))),
    ],
};

/// Typed view of [`VIRTUAL_GEOMETRY`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualGeometrySettings {
    pub mode: VirtualGeometryMode,
    /// Error threshold on screen, in display pixels.
    pub tau_pixels: f32,
    /// Prefetch band: child pages are requested while the projected error exceeds
    /// `tau_pixels / prefetch_factor`, so fine pages are resident before the cut
    /// needs them. 1 requests only when the cut needs the page.
    pub prefetch_factor: f32,
    /// Hysteresis of the level choice (`VgCullConfig::level_hysteresis`).
    pub level_hysteresis: f32,
    /// Width of the cross-fade between levels (`VgCullConfig::level_fade_band`).
    pub level_fade_band: f32,
    /// Overdraw valve: triangles per covered pixel one 16x16 screen tile may hold
    /// before the clusters over it are coarsened (0 = off). Only engages on
    /// pathological overdraw.
    pub tile_density_limit: f32,
    /// The most resident cluster pages may take, in MiB; 0: automatic
    /// (`helio_vg_stream::pool_size`).
    pub page_budget_mb: u32,
    /// Raise the error of everything drawn while the views need more than the pool holds
    /// (`helio_vg_stream::pressure`), up to `coarser_limit` display pixels.
    pub coarser_when_full: bool,
    pub coarser_limit: f32,
    /// Cluster pages uploaded a frame at the most.
    pub page_uploads: u32,
    /// Ceiling on visible clusters per frame (a ceiling, not an allocation).
    pub max_visible_clusters: u32,
    /// Meshes are prepared so that thin things keep what they cover
    /// (`helio_vg_build::build_vgeo_observed`).
    pub keep_thin_shapes: bool,
    /// Two-phase (previous-frame then current-frame Hi-Z) occlusion culling.
    pub two_phase_occlusion: bool,
    /// Cut-out and two-sided clusters are drawn with the vertices their triangles need.
    pub fit_cut_outs: bool,
    /// The least the stored errors of plants and other crowded meshes count (`VgCullConfig::crowded_error`).
    pub plant_detail: f32,
    /// Finer detail is asked for only in the view and `ask_margin` percent of it on every side
    /// (`VgCullConfig::ask_in_view`).
    pub ask_in_view: bool,
    pub ask_margin: f32,
    /// Longest triangle edge the compute raster draws, in pixels.
    pub compute_edge: f32,
    /// The same of cut-out and two-sided surfaces.
    pub compute_edge_leaves: f32,
    /// Error bound of a mesh's fallback, as a fraction of its bounding
    /// radius: the classic stand-in an instance keeps on the GPU while its
    /// full classic geometry is released (drawn until its virtual geometry
    /// is ready, and by shadows and rays). The project default; a mesh asset
    /// may set its own (`MeshAssetSettings::vg_fallback_error`).
    pub fallback_relative_error: f32,
    /// The most a fallback may be off in metres where its mesh is placed,
    /// whatever its radius; a mesh asset with its own error is exempt.
    pub fallback_largest_error: f32,
    /// The share of its radius a fallback may be off where that keeps its
    /// surface, to save memory; 0: no more than `fallback_relative_error`.
    pub coarsest_copy_error: f32,
    /// MiB of all fallbacks' vertices and indices together, 0: automatic
    /// (`crate::copy_budget`).
    pub fallback_budget_mb: u32,
    /// Most milliseconds of a frame spent swapping instances to their
    /// fallbacks and back (each swap rewrites the instance's mesh). 0 swaps
    /// every instance in one frame. The rest wait for the next frame.
    pub swap_budget_ms: u32,
}

impl Default for VirtualGeometrySettings {
    fn default() -> Self {
        Self::from_settings(&VIRTUAL_GEOMETRY.defaults())
    }
}

impl VirtualGeometrySettings {
    /// A fallback's error bound, as a fraction of its mesh's bounding radius:
    /// from 0.01 % (close to the source) to 25 % (a rough silhouette).
    pub const FALLBACK_RELATIVE_ERROR_RANGE: (f32, f32) = (0.0001, 0.25);

    /// A fixed Detail Memory under this keeps little more than the meshes' coarsest levels.
    pub const LEAST_PAGE_BUDGET_MB: u32 = 64;

    /// The values `settings` (of [`VIRTUAL_GEOMETRY`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &VIRTUAL_GEOMETRY));
        let f = |key: &str| settings.number(key) as f32;
        let n = |key: &str| settings.number(key).max(0.0) as u32;
        Self {
            mode: VirtualGeometryMode::parse(settings.text("mode")).unwrap_or_default(),
            tau_pixels: f("shape_error"),
            prefetch_factor: f("prefetch_factor"),
            level_hysteresis: f("level_hysteresis"),
            level_fade_band: f("level_fade_band"),
            tile_density_limit: f("tile_density_limit"),
            page_budget_mb: n("page_budget_mb"),
            page_uploads: n("page_uploads"),
            coarser_when_full: settings.bool("coarser_when_full"),
            coarser_limit: f("coarser_limit"),
            max_visible_clusters: n("max_visible_clusters"),
            keep_thin_shapes: settings.bool("keep_thin_shapes"),
            two_phase_occlusion: settings.bool("two_phase_occlusion"),
            fit_cut_outs: settings.bool("fit_cut_outs"),
            plant_detail: f("plant_detail"),
            ask_in_view: settings.bool("ask_in_view"),
            ask_margin: f("ask_margin"),
            compute_edge: f("compute_edge"),
            compute_edge_leaves: f("compute_edge_leaves"),
            fallback_relative_error: f("fallback_relative_error"),
            fallback_largest_error: f("fallback_largest_error"),
            coarsest_copy_error: f("coarsest_copy_error"),
            fallback_budget_mb: n("fallback_budget_mb"),
            swap_budget_ms: n("swap_budget_ms"),
        }
    }

    /// The bounds on fallbacks.
    pub fn copies(&self) -> crate::copy_budget::CopySettings {
        crate::copy_budget::CopySettings {
            relative_error: self.fallback_relative_error,
            largest_error: self.fallback_largest_error,
            coarsest: self.coarsest_copy_error,
            budget_bytes: match self.fallback_budget_mb {
                0 => None,
                mb => Some(u64::from(mb) << 20),
            },
        }
    }

    /// The values in effect in `cfg`.
    pub fn from_config(cfg: &ConfigManager) -> Self {
        Self::from_settings(&pulsar_settings::project::rendering::resolve(
            cfg,
            &VIRTUAL_GEOMETRY,
        ))
    }

    /// Every number in the range its setting has (values a tool or a test made
    /// by hand); one that is not finite becomes the default.
    pub fn sanitized(mut self) -> Self {
        let held = |key: &str, value: f32| {
            let setting = VIRTUAL_GEOMETRY
                .setting(key)
                .expect("a setting of the group");
            setting
                .accept(helio_settings::Value::Number(f64::from(value)))
                .or_else(|| Some(setting.default.clone()))
                .and_then(|v| v.number())
                .expect("a number") as f32
        };
        self.tau_pixels = held("shape_error", self.tau_pixels);
        self.prefetch_factor = held("prefetch_factor", self.prefetch_factor);
        self.level_hysteresis = held("level_hysteresis", self.level_hysteresis);
        self.level_fade_band = held("level_fade_band", self.level_fade_band);
        self.plant_detail = held("plant_detail", self.plant_detail);
        self.ask_margin = held("ask_margin", self.ask_margin);
        self.compute_edge = held("compute_edge", self.compute_edge);
        self.compute_edge_leaves = held("compute_edge_leaves", self.compute_edge_leaves);
        self.tile_density_limit = held("tile_density_limit", self.tile_density_limit);
        self.fallback_relative_error =
            held("fallback_relative_error", self.fallback_relative_error);
        self.fallback_largest_error = held("fallback_largest_error", self.fallback_largest_error);
        self.coarsest_copy_error = held("coarsest_copy_error", self.coarsest_copy_error);
        self.fallback_budget_mb = held("fallback_budget_mb", self.fallback_budget_mb as f32) as u32;
        self.page_budget_mb = match held("page_budget_mb", self.page_budget_mb as f32) as u32 {
            0 => 0,
            mb => mb.max(Self::LEAST_PAGE_BUDGET_MB),
        };
        self.coarser_limit = held("coarser_limit", self.coarser_limit).max(self.tau_pixels);
        self.page_uploads = held("page_uploads", self.page_uploads as f32) as u32;
        self.swap_budget_ms = held("swap_budget_ms", self.swap_budget_ms as f32) as u32;
        self.max_visible_clusters = self
            .max_visible_clusters
            .clamp(MIN_VISIBLE_CLUSTERS, MAX_VISIBLE_CLUSTERS_LIMIT);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Applies, Kind, Value};

    fn with(key: &str, value: Value) -> VirtualGeometrySettings {
        VirtualGeometrySettings::from_settings(
            &VIRTUAL_GEOMETRY.resolve(|k| (k == key).then(|| value.clone())),
        )
    }

    #[test]
    fn a_project_without_keys_reads_the_documented_defaults() {
        let s = VirtualGeometrySettings::default();
        assert_eq!(s.mode, VirtualGeometryMode::Auto);
        // One render pixel at the default render scale of 0.75, as before sizes were in display pixels.
        assert_eq!(s.tau_pixels, 1.33);
        assert_eq!(s.prefetch_factor, 2.0);
        assert_eq!(s.level_hysteresis, 0.25, "the hold the cut always had");
        assert_eq!(s.level_fade_band, 0.0, "a level change is a step unless asked");
        assert_eq!(
            s.tile_density_limit,
            helio_vg_format::DEFAULT_TILE_DENSITY_LIMIT
        );
        assert_eq!((s.page_budget_mb, s.page_uploads), (0, 16), "automatic");
        assert_eq!((s.coarser_when_full, s.coarser_limit), (false, 16.0));
        assert_eq!(s.max_visible_clusters, 4_194_304);
        assert!(s.two_phase_occlusion && s.fit_cut_outs && !s.keep_thin_shapes);
        assert_eq!((s.compute_edge, s.compute_edge_leaves), (4.0, 4.0));
        assert_eq!(s.plant_detail, helio_vg_format::DEFAULT_CROWDED_ERROR);
        assert_eq!((s.ask_in_view, s.ask_margin), (false, 10.0));
        assert_eq!(
            s.fallback_relative_error,
            helio_vg_stream::ProxyOptions::DEFAULT_RELATIVE_ERROR
        );
        assert_eq!(
            s.fallback_largest_error,
            helio_vg_stream::ProxyOptions::DEFAULT_LARGEST_ERROR
        );
        assert_eq!((s.coarsest_copy_error, s.fallback_budget_mb), (0.0, 0));
        assert_eq!(s.copies().budget_bytes, None, "automatic");
        assert_eq!(s.swap_budget_ms, 4);
        assert_eq!(s.sanitized(), s, "the defaults are inside their own ranges");
        assert_eq!(
            VirtualGeometrySettings::from_config(&ConfigManager::new()),
            s,
            "an empty database"
        );
    }

    /// Each setting reaches the values, and none rebuilds the renderer (the host reads them every frame).
    #[test]
    fn every_setting_reaches_the_values_without_a_rebuild() {
        for s in VIRTUAL_GEOMETRY.settings {
            assert_eq!(
                s.accept(s.default.clone()).as_ref(),
                Some(&s.default),
                "{}",
                s.key
            );
            assert_ne!(s.applies, Applies::Rebuild, "{}", s.key);
            let other = match (s.kind, &s.default) {
                (_, Value::Bool(on)) => Value::Bool(!on),
                (Kind::Number { max, .. }, _) => Value::Number(max),
                (Kind::Integer { max, .. }, _) => Value::Number(max as f64),
                _ => Value::Text("off".into()),
            };
            assert_ne!(
                with(s.key, other),
                VirtualGeometrySettings::default(),
                "{}",
                s.key
            );
        }
    }

    #[test]
    fn every_mode_is_a_choice() {
        for mode in VirtualGeometryMode::ALL {
            assert_eq!(with("mode", Value::Text(mode.as_str().into())).mode, mode);
        }
        assert!(!VirtualGeometryMode::Off.is_on());
    }

    #[test]
    fn numbers_made_by_hand_are_held_to_their_ranges() {
        let s = VirtualGeometrySettings {
            tau_pixels: f32::NAN,
            prefetch_factor: 1000.0,
            tile_density_limit: 0.0,
            max_visible_clusters: 1 << 30,
            page_budget_mb: 5,
            page_uploads: 0,
            coarser_limit: 0.5,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(s.tau_pixels, 1.33);
        assert_eq!(s.prefetch_factor, 8.0);
        assert_eq!(s.tile_density_limit, 0.0, "0 turns the valve off and stays");
        assert_eq!(s.max_visible_clusters, MAX_VISIBLE_CLUSTERS_LIMIT);
        assert_eq!((s.page_budget_mb, s.page_uploads), (64, 1));
        assert_eq!(s.coarser_limit, s.tau_pixels, "no finer than Shape Error");
        let (lo, hi) = VirtualGeometrySettings::FALLBACK_RELATIVE_ERROR_RANGE;
        assert_eq!(
            with("fallback_relative_error", Value::Number(0.0)).fallback_relative_error,
            lo
        );
        assert_eq!(
            with("fallback_relative_error", Value::Number(4.0)).fallback_relative_error,
            hi
        );
    }
}
