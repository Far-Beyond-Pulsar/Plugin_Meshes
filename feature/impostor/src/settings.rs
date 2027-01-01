//! The impostors' host settings ([`IMPOSTORS`], `helio_settings`).
//!
//! An impostor is a mesh's flat stand-in: pictures of it from many sides, baked
//! into an atlas, that a pixel looks through as if the mesh were there. All of
//! this group is advanced: what most projects choose is on the page of whoever
//! offers [`helio_mesh_api::quality`]'s choices, which three settings here follow.
//!
//! Sizes on screen are in display pixels ([`DisplayPixels`]); the passes convert
//! them each frame. The sections: Hand-Over (which meshes draw as impostors),
//! Drawing (the march), Baking (what an atlas holds: a change bakes every atlas
//! again), Memory, Shadows and Debug.

use helio_core::DisplayPixels;
use helio_impostor_bake::{square_side, BakeOptions, REFERENCE_OCCLUSION_RANGE};
use helio_impostor_format::ViewMapping;
use helio_mesh_api::quality;
use helio_settings::{
    advanced, choice, display_pixels, following, integer, live, metres, number, only_when, pick,
    replaces, toggle, Choice, Fixed, Follows, Group, Resolved, WasUnit,
};

const HANDOVER: &str = "Hand-Over";
const DRAWING: &str = "Drawing";
const BAKING: &str = "Baking";
const MEMORY: &str = "Memory";
const SHADOWS: &str = "Shadows";
const DEBUG: &str = "Debug";

const VIEW_MAPPINGS: &[Choice] = &[
    choice("hemisphere", "From Above"),
    choice("sphere", "From All Around"),
];

const RANGE_CLAMPS: &[Choice] = &[
    choice("off", "Off"),
    choice("tiles", "Skip Empty Parts"),
    choice("tiles_depth", "Skip Empty Parts and Depths"),
];

const FAR_PROXIES: &[Choice] = &[
    choice("rectangle", "Rectangle"),
    choice("hexagon", "Hexagon"),
];

const MARCH_PATHS: &[Choice] = &[
    choice("raster", "One Plant After Another"),
    choice("compute", "Nearest First Per Pixel"),
];

/// The widths [`quality::SIMPLIFY_DISTANCE`] stands for.
const SWITCH_SIZES: Follows = Follows {
    group: quality::GROUP,
    key: quality::SIMPLIFY_DISTANCE,
    values: &[
        (quality::DISTANCES[0], Fixed::Number(900.0)),
        (quality::DISTANCES[1], Fixed::Number(680.0)),
        (quality::DISTANCES[2], Fixed::Number(500.0)),
        (quality::DISTANCES[3], Fixed::Number(340.0)),
    ],
};

/// The views a ray may ask that [`quality::FAR_DETAIL`] stands for.
const VIEWS_PER_RAY: Follows = Follows {
    group: quality::GROUP,
    key: quality::FAR_DETAIL,
    values: &[
        (quality::LEVELS[0], Fixed::Number(2.0)),
        (quality::LEVELS[1], Fixed::Number(3.0)),
        (quality::LEVELS[2], Fixed::Number(3.0)),
        (quality::LEVELS[3], Fixed::Number(3.0)),
    ],
};

/// The bands [`quality::HANDOVER`] stands for.
const DISSOLVE_BANDS: Follows = Follows {
    group: quality::GROUP,
    key: quality::HANDOVER,
    values: &[
        (quality::HANDOVERS[0], Fixed::Number(0.0)),
        (quality::HANDOVERS[1], Fixed::Number(0.1)),
        (quality::HANDOVERS[2], Fixed::Number(0.25)),
        (quality::HANDOVERS[3], Fixed::Number(0.5)),
    ],
};

/// The widest hand-over band: every mesh in it is drawn twice.
pub const DISSOLVE_BAND_MAX: f64 = 0.5;

/// A host lists this with its other settings groups.
pub static IMPOSTORS: Group = Group {
    key: "impostors",
    title: "Mesh Impostors",
    description: "Flat stand-ins that replace meshes with Impostor on once they are small on screen. They are baked once and drawn for a fraction of the cost",
    settings: &[
        // ── Hand-Over ──────────────────────────────────────────────────
        advanced(toggle(
            "enabled",
            "Mesh Impostors",
            HANDOVER,
            true,
            "Replace distant meshes with their stand-ins. Off, every tree is drawn in full at any distance, which costs many times more in a forest",
        )),
        advanced(display_pixels(following(SWITCH_SIZES, replaces("switch_pixels", WasUnit::RenderPixels, integer(
            "switch_size",
            "Switch Size",
            HANDOVER,
            (64, 4096),
            680,
            "A mesh narrower than this on the display is drawn as its stand-in. At 680 on a 1080-line display a tree 10 m across changes about 19 m away (45 degree view). Larger changes closer to you: faster, and near trees look softer. Smaller keeps full trees farther out: half the size is twice the distance and about four times as many full trees",
        ))))),
        advanced(following(DISSOLVE_BANDS, number(
            "dissolve_band",
            "Hand-Over Band",
            HANDOVER,
            (0.0, DISSOLVE_BAND_MAX, 0.05),
            0.0,
            "How gradually a mesh fades into its stand-in, as a share of the switch size. 0 changes at once, which can be seen as a small jump. 0.25 fades between the switch size and a quarter more. Every mesh in the band is drawn twice and shows a fine dot pattern, so keep it narrow",
        ))),
        advanced(metres(number(
            "draw_distance",
            "Draw Distance",
            HANDOVER,
            (0.0, 100_000.0, 10.0),
            0.0,
            "Stand-ins farther away than this are not drawn, so distant hills go bare. Saves time in very large worlds. 0: no limit",
        ))),
        // ── Drawing ──────────────────────────────────────────────────
        advanced(metres(number(
            "far_quad_distance",
            "Simple Outline Distance",
            DRAWING,
            (0.0, 5000.0, 10.0),
            192.0,
            "Stored plants farther away than this are drawn inside a flat outline instead of a box. The picture is the same for a third of the corner points. 0: boxes everywhere",
        ))),
        advanced(live(toggle(
            "drawn_leaf_normals",
            "Leaf Sparkle",
            DRAWING,
            true,
            "Light each speck of a stand-in as a leaf of its own, which keeps distant crowns as bright as near ones. It adds fine noise that the upscaler or anti-aliasing smooths. Off: calmer and darker crowns. No cost either way",
        ))),
        advanced(number(
            "depth_shell",
            "Hidden Depth",
            DRAWING,
            (0.05, 1.0, 0.01),
            0.12,
            "How far behind a leaf a pixel still counts as hidden by it, as a share of the mesh's radius; past that the next baked picture is asked what is there. Deeper closes more gaps in a dense crown and costs a little more",
        )),
        advanced(following(VIEWS_PER_RAY, integer(
            "views_per_ray",
            "Pictures per Pixel",
            DRAWING,
            (1, 3),
            3,
            "How many of the three baked pictures around your view a pixel may look through: where a leaf hides what is behind it in one, the next one sees it. 3: the fullest crowns. 1: the fastest, with holes in dense crowns",
        ))),
        advanced(number(
            "mip_bias",
            "Sharpness Offset",
            DRAWING,
            (-2.0, 2.0, 0.05),
            -0.75,
            "Below 0 stand-ins look sharper and shimmer more while you move; above 0 they look softer and calmer. Sharper reads more texture memory",
        )),
        advanced(toggle(
            "settle_magnified_coverage",
            "Clean Edges Up Close",
            DRAWING,
            true,
            "Draw a stand-in seen closer than it was baked for with a clean edge and calm shading. Off: its edge and bark break up into dots, which only a still camera hides",
        )),
        advanced(toggle(
            "trilinear",
            "Smooth Sharpness Changes",
            DRAWING,
            true,
            "Blend between the sharp and the blurry version of a stand-in as it moves away. Off: a visible step in sharpness, for two fewer texture reads a pixel",
        )),
        advanced(toggle(
            "skip_empty_tiles",
            "Skip Empty Parts",
            DRAWING,
            true,
            "Do no work for pixels that look past the plant. The picture is the same and faster; turn it off only to compare",
        )),
        advanced(toggle(
            "near_hull",
            "Tight Near Outline",
            DRAWING,
            false,
            "Try only the pixels inside the outline of what the stand-in's pictures hold, not inside the plant's box. The picture is the same; each plant costs more corner work and each atlas about 1 MB of video memory. Shadows keep the box",
        )),
        advanced(pick(
            "march_range_clamp",
            "Search Only Filled Parts",
            DRAWING,
            RANGE_CLAMPS,
            "tiles_depth",
            "Search for the surface only where the stand-in holds something. The picture is the same; Skip Empty Parts and Depths leaves out the most work",
        )),
        advanced(display_pixels(replaces("flat_below_pixels", WasUnit::RenderPixels, integer(
            "flat_below_size",
            "Flat Below",
            DRAWING,
            (0, 64),
            0,
            "A plant narrower than this on the display is drawn as a flat card. Much faster for distant forests; its shadows and outline change slightly. 0: never",
        )))),
        advanced(display_pixels(replaces("small_plant_pixels", WasUnit::RenderPixels, integer(
            "small_plant_size",
            "Small Plant Below",
            DRAWING,
            (0, 256),
            0,
            "A plant narrower than this on the display looks through one baked picture only (Pictures per Pixel 1): faster, with a few more holes in distant crowns. 0: never",
        )))),
        advanced(toggle(
            "coherent_view_pick",
            "One Picture per Plant",
            DRAWING,
            false,
            "Draw a plant from the one baked picture nearest to your view instead of mixing three. Faster; plants visibly jump to another picture as you move around them",
        )),
        advanced(pick(
            "far_proxy",
            "Far Outline Shape",
            DRAWING,
            FAR_PROXIES,
            "rectangle",
            "The flat outline of plants past Simple Outline Distance. A hexagon fits a crown closer, so fewer pixels are tried for a few more corner points. The picture is the same",
        )),
        advanced(pick(
            "march_path",
            "Drawing Order",
            DRAWING,
            MARCH_PATHS,
            "raster",
            "How overlapping stand-ins are drawn. Nearest First Per Pixel stops at the first surface a pixel meets, which is meant for dense forests and takes extra video memory. The picture is the same. Graphics cards that cannot do it, and the debug views, use the first",
        )),
        advanced(only_when("march_path", "compute", integer(
            "compute_max_instances",
            "Nearest First: Most Plants",
            DRAWING,
            (1024, 1_048_576),
            262_144,
            "The most stand-ins Nearest First draws in a frame; more than that and some are missing. 208 bytes of video memory each",
        ))),
        advanced(only_when("march_path", "compute", integer(
            "compute_tile_refs",
            "Nearest First: List Size (thousands)",
            DRAWING,
            (64, 16_384),
            2048,
            "Room for the lists of which plant covers which part of the screen, 4 bytes an entry. Too small and plants are missing in places",
        ))),
        advanced(only_when("march_path", "compute", integer(
            "compute_max_per_tile",
            "Nearest First: Most Plants in One Spot",
            DRAWING,
            (64, crate::compute::MOST_PER_TILE as i64),
            1024,
            "The most plants looked at behind one 8 by 8 pixel spot. Too small and plants are missing where the forest is deepest; larger costs time there",
        ))),
        // ── Baking ──────────────────────────────────────────────────
        advanced(live(integer(
            "bake_views",
            "Pictures per Side",
            BAKING,
            (4, 32),
            12,
            "A stand-in is baked from this many directions along each side of a grid: 12 makes 144 pictures. More turns more smoothly as you walk past; memory grows with the square. Every stand-in is baked again, which takes minutes in a large project",
        ))),
        advanced(live(integer(
            "bake_resolution",
            "Picture Size (texels)",
            BAKING,
            (64, 1024),
            256,
            "The size of each baked picture while Baked Detail is 0. Larger is sharper up close; memory and baking time grow with the square. Every stand-in is baked again",
        ))),
        advanced(live(number(
            "bake_texel_cm",
            "Baked Detail (cm)",
            BAKING,
            (0.0, 50.0, 0.5),
            5.5,
            "The smallest detail a stand-in keeps, so large and small plants are equally sharp at the same distance. Halving it takes four times the memory. 0: every mesh gets Picture Size. Every stand-in is baked again",
        ))),
        advanced(live(integer(
            "bake_max_resolution",
            "Largest Picture (texels)",
            BAKING,
            (64, 1024),
            448,
            "The limit on the picture size Baked Detail may give a big mesh. Higher keeps large trees sharper for more memory. Every stand-in is baked again",
        ))),
        advanced(live(integer(
            "bake_min_resolution",
            "Smallest Picture (texels)",
            BAKING,
            (32, 1024),
            192,
            "The least picture size Baked Detail may give a small mesh. Every mesh changes to its stand-in at the same width on screen, so a grass tuft with a small picture shows as coarse blocks. Higher is sharper; the memory of each small mesh grows with the square. Stand-ins of small meshes are baked again",
        ))),
        advanced(live(pick(
            "bake_views_from",
            "Baked Directions",
            BAKING,
            VIEW_MAPPINGS,
            "hemisphere",
            "From Above suits anything standing on the ground. From All Around also covers views from below, for floating or tumbling things, with half the detail from above. Every stand-in is baked again",
        ))),
        advanced(live(integer(
            "bake_supersample",
            "Baking Smoothness",
            BAKING,
            (1, 4),
            3,
            "Samples across each baked texel. More gives smoother edges and a longer bake (3 takes nine times as long as 1); drawing costs the same. Every stand-in is baked again",
        ))),
        advanced(live(integer(
            "bake_occlusion_rays",
            "Inner Shading Samples",
            BAKING,
            (0, 16),
            6,
            "Darkens the inside of a crown, which light on the stand-in cannot reach by itself. 0 bakes none: crowns look flatter and a little brighter. Longer bakes only. Every stand-in is baked again",
        ))),
        advanced(live(integer(
            "bake_visibility_rays",
            "Sky Shading Samples",
            BAKING,
            (0, 32),
            12,
            "Makes the inside of a crown take less skylight than its open top. 0: Inner Shading alone. Longer bakes only. Every stand-in is baked again",
        ))),
        advanced(live(number(
            "bake_occlusion_range",
            "Inner Shading Reach",
            BAKING,
            (0.05, 1.0, 0.05),
            REFERENCE_OCCLUSION_RANGE,
            "How far leaves darken each other, as a share of the mesh's radius. Larger makes darker crowns. Every stand-in is baked again",
        ))),
        advanced(live(integer(
            "bake_batches_per_submission",
            "Baking Speed",
            BAKING,
            (1, 12),
            4,
            "How much baking is handed to the graphics card at once. More finishes sooner; less keeps the editor smooth while it bakes",
        ))),
        advanced(live(integer(
            "bakes_at_once",
            "Loaded at Once",
            BAKING,
            (1, 8),
            2,
            "How many stand-ins load or bake together while a level opens. More is ready sooner and holds more memory meanwhile",
        ))),
        // ── Memory ──────────────────────────────────────────────────
        advanced(live(integer(
            "atlas_upload_mb",
            "Loading Budget (MiB a frame)",
            MEMORY,
            (0, 256),
            4,
            "How much of a loaded stand-in goes to video memory each frame. Lower avoids hitches; until one is there its mesh is drawn in full. 0: all at once, which stalls that frame",
        ))),
        advanced(live(toggle(
            "atlas_compression",
            "Compress Stand-Ins",
            MEMORY,
            true,
            "Store stand-ins in about a fifth of the video memory, with small errors in colour and depth. Off only to compare. They all load again",
        ))),
        advanced(live(integer(
            "atlas_budget_mb",
            "Stand-In Memory (MiB)",
            MEMORY,
            (0, 65_536),
            0,
            "The most video memory all stand-ins may take. Past it, stand-ins keep only the resolution the view samples, and ones out of view a small version; the Problems panel names those kept softer than the view asks. 0: no limit",
        ))),
        // ── Shadows ──────────────────────────────────────────────────
        advanced(live(toggle(
            "cast_shadows",
            "Stand-Ins Cast Far Shadows",
            SHADOWS,
            true,
            "Draw the sun's far shadows from the stand-ins. Off: from the full meshes, exact and much slower where there are many",
        ))),
        advanced(toggle(
            "shadow_early_depth",
            "Skip Hidden Shadow Work",
            SHADOWS,
            false,
            "Leave out shadow work that something nearer covers. Meant to be faster where many trees stand behind each other seen from the sun; a shadow can change where a tree crosses the edge of the shadowed area",
        )),
        advanced(toggle(
            "traced_shadows",
            "Traced Tree Shadows",
            SHADOWS,
            true,
            "Find the sun's shadow of distant trees per pixel instead of drawing them into shadow maps: crowns shade each other in detail and nothing is redrawn as you move. Fog and other effects that read the shadow maps no longer see those trees. Off: softer, coarser forest shadows",
        )),
        advanced(only_when("traced_shadows", "true", toggle(
            "traced_coverage_once",
            "Count Each Crown Once",
            SHADOWS,
            false,
            "Let a traced shadow ray from inside a tree crown take the crown's coverage once instead of at every layer of its depth. On: more sun reaches the crown's own leaves; shade inside a crown has less depth. The ground and neighbouring trees take it once either way",
        ))),
        advanced(only_when("traced_shadows", "true", toggle(
            "traced_shadows_in_reflections",
            "Traced Shadows in Reflections",
            SHADOWS,
            false,
            "Trace the distant trees' sun shadows in water reflections too. Off: only the main view traces them. On costs a ray per reflected pixel while reflective water is in view",
        ))),
        advanced(only_when("traced_shadows", "true", toggle(
            "fog_shadows",
            "Traced Tree Shadows in Fog",
            SHADOWS,
            false,
            "Give ray fog the distant trees' sun shadows from a small map of the sun's shadow, which fog reads without tracing. Only where ray fog reads the shadow maps (no ray tracing). Off: fog does not see trees that are traced",
        ))),
        advanced(only_when("fog_shadows", "true", integer(
            "fog_shadow_resolution",
            "Fog Shadow Map Size",
            SHADOWS,
            (256, 1024),
            512,
            "Texels along a side of the fog's sun map. More sharpens the shafts and takes four times the memory and work at double the size",
        ))),
        advanced(metres(only_when("fog_shadows", "true", integer(
            "fog_shadow_reach",
            "Fog Shadow Reach",
            SHADOWS,
            (128, 1024),
            512,
            "How far each way from the camera fog sees the traced trees. Farther spreads the same texels over more ground, so the shafts are softer",
        )))),
        advanced(only_when("traced_shadows", "true", integer(
            "traced_shadow_first_cascade",
            "Near Range Kept in Shadow Maps",
            SHADOWS,
            (0, 4),
            2,
            "How many of the nearest shadow ranges keep the full meshes' shadows (1: the nearest, 2: the nearest two). The ranges follow how near and how far the surfaces on screen are, so their reach in metres changes with the view. More gives sun flecks through leaves farther out and redraws them as you move. 0: every tree is traced",
        ))),
        advanced(metres(only_when("traced_shadows", "true", integer(
            "traced_cell_metres",
            "Traced Shadow Reach",
            SHADOWS,
            (4, 32),
            8,
            "The size of the grid cell trees are looked up in. It sets how far traced shadows reach: 8 gives 1.8 km, 16 gives 3.8 km. Larger costs more for every pixel in the sun",
        )))),
        advanced(live(only_when("traced_shadows", "true", integer(
            "traced_shadow_block",
            "Traced Shadow Sharing",
            SHADOWS,
            (1, 2),
            1,
            "1 traces every drawn pixel each frame. 2 traces one in four and keeps the rest from the frames before: faster, noisier and slower to settle",
        )))),
        // ── Debug ──────────────────────────────────────────────────
        advanced(live(toggle(
            "count_pixels",
            "Count Stand-In Pixels",
            DEBUG,
            false,
            "Add how many pixels the stand-ins try and draw to the frame statistics. Costs some time while on",
        ))),
    ],
};

/// How a pixel marches an atlas (Drawing): pipeline constants of every pass
/// that marches (`impostor_views.wgsl`, `impostor_march.wgsl`), so a change
/// rebuilds the graph. The default is the march as it was built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorMarch {
    /// How far behind a surface of a view, in radii, a ray is hidden by it.
    pub shell: f32,
    /// How many of the three views around a ray it may go through.
    pub views: u32,
    /// Added to the level a pixel's size reads.
    pub mip_bias: f32,
    /// Colour, normal and material from two blended levels.
    pub trilinear: bool,
    /// The coverage threshold settles to its middle for a magnified atlas.
    pub settle_magnified: bool,
    /// Rays that pass only empty tiles are not marched.
    pub skip_empty: bool,
    /// Samples outside occupied tiles are not taken: 0 none, 1 tiles, 2 tiles
    /// and depths.
    pub range_clamp: u32,
    /// Plants narrower than this take one sample; 0: none.
    pub flat_size: DisplayPixels,
    /// Plants narrower than this go through one view; 0: none.
    pub small_size: DisplayPixels,
    /// One view a plant.
    pub coherent_view: bool,
}

impl Default for ImpostorMarch {
    fn default() -> Self {
        ImpostorSettings::default().march
    }
}

impl ImpostorMarch {
    /// The march's pipeline constants, for a pipeline whose module includes
    /// `impostor_views.wgsl` and `impostor_march.wgsl`.
    pub fn constants(&self) -> [(&'static str, f64); 10] {
        [
            ("IMPOSTOR_SHELL", f64::from(self.shell)),
            ("IMPOSTOR_VIEWS", f64::from(self.views)),
            ("IMPOSTOR_LOD_BIAS", f64::from(self.mip_bias)),
            ("IMPOSTOR_TRILINEAR", f64::from(u8::from(self.trilinear))),
            (
                "IMPOSTOR_SETTLE_MAGNIFIED",
                f64::from(u8::from(self.settle_magnified)),
            ),
            ("IMPOSTOR_SKIP_EMPTY", f64::from(u8::from(self.skip_empty))),
            ("IMPOSTOR_RANGE_CLAMP", f64::from(self.range_clamp)),
            ("IMPOSTOR_FLAT_SIZE", f64::from(self.flat_size.0)),
            ("IMPOSTOR_SMALL_SIZE", f64::from(self.small_size.0)),
            (
                "IMPOSTOR_COHERENT_VIEW",
                f64::from(u8::from(self.coherent_view)),
            ),
        ]
    }
}

/// The compute march (`impostors.march_path` and its bounds), a graph setting
/// like the march.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpostorCompute {
    pub enabled: bool,
    /// Instances binned a frame.
    pub max_instances: u32,
    /// Tile references held a frame.
    pub max_refs: u32,
    /// References of one tile.
    pub max_per_tile: u32,
}

impl Default for ImpostorCompute {
    fn default() -> Self {
        ImpostorSettings::default().compute
    }
}

/// Whether impostor shadow casters declare conservative depth over front faces
/// (`impostors.shadow_early_depth`), a graph setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpostorShadowEarlyDepth(pub bool);

/// Whether near proxies are the outline of the atlas's near hull
/// (`impostors.near_hull`), a graph setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpostorNearHull(pub bool);

/// Whether far proxies are the silhouette hexagon (`impostors.far_proxy`), a
/// graph setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpostorFarHexagon(pub bool);

/// How atlases are loaded and baked (Baking, Memory): read by the impostor host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorBakeSettings {
    pub options: BakeOptions,
    /// The least square frame, in texels, that a texel size gives a mesh
    /// ([`Self::options_for`]).
    pub min_resolution: u32,
    pub batches_per_submission: u32,
    pub at_once: usize,
    /// Bytes the resident atlases may take; 0: no limit.
    pub budget_bytes: u64,
    /// Block compress atlases where the device samples BC.
    pub compress: bool,
}

impl ImpostorBakeSettings {
    /// The options to bake a mesh of bounding `radius` with. Every mesh changes to
    /// its impostor at one width on screen (`impostors.switch_size`), so one that
    /// the texel size gives fewer than [`Self::min_resolution`] texels would be
    /// magnified more than the larger ones: it gets a frame of that many instead.
    pub fn options_for(&self, radius: f32) -> BakeOptions {
        let least = self.min_resolution.min(self.options.max_resolution);
        if self.options.texel > 0.0 && square_side(&self.options, radius) < least {
            return BakeOptions {
                texel: 0.0,
                resolution: least,
                ..self.options
            };
        }
        self.options
    }
}

impl Default for ImpostorBakeSettings {
    fn default() -> Self {
        ImpostorSettings::default().bake
    }
}

/// [`IMPOSTORS`] as read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorSettings {
    pub enabled: bool,
    pub switch_size: DisplayPixels,
    /// The switch's dissolve band, as a fraction of its width; 0: none.
    pub dissolve_band: f32,
    /// Metres past which no impostor draws; 0: no limit.
    pub draw_distance: f32,
    /// Metres past which stored foliage impostors draw as a rectangle, not a box; 0: never.
    pub far_quad_distance: f32,
    pub drawn_leaf_normals: bool,
    pub march: ImpostorMarch,
    pub compute: ImpostorCompute,
    pub far_hexagon: bool,
    /// Near proxies are the atlases' near hulls (G-buffer only).
    pub near_hull: bool,
    pub shadow_early_depth: bool,
    pub bake: ImpostorBakeSettings,
    pub cast_shadows: bool,
    pub count_pixels: bool,
    /// Bytes of atlas texels uploaded a frame; 0: all at once.
    pub atlas_upload_bytes: u64,
    pub traced_shadows: bool,
    /// A traced ray takes a crown's coverage once.
    pub traced_coverage_once: bool,
    pub traced_shadow_block: u32,
    /// Captures (reflections) trace too.
    pub traced_shadows_in_reflections: bool,
    /// The coarse sun map fog reads: side (texels) and reach (m).
    pub fog_shadows: bool,
    pub fog_shadow_resolution: u32,
    pub fog_shadow_reach: f32,
    /// The first sun cascade traced casters leave.
    pub traced_first_cascade: u32,
    /// A traced grid cell's side (m).
    pub traced_cell_metres: f32,
}

impl Default for ImpostorSettings {
    fn default() -> Self {
        Self::from_settings(&IMPOSTORS.defaults())
    }
}

impl ImpostorSettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &IMPOSTORS));
        let whole = |key: &str| settings.number(key).max(0.0);
        Self {
            enabled: settings.bool("enabled"),
            switch_size: DisplayPixels(whole("switch_size") as f32),
            dissolve_band: whole("dissolve_band") as f32,
            draw_distance: whole("draw_distance") as f32,
            far_quad_distance: whole("far_quad_distance") as f32,
            drawn_leaf_normals: settings.bool("drawn_leaf_normals"),
            march: ImpostorMarch {
                shell: settings.number("depth_shell") as f32,
                views: whole("views_per_ray") as u32,
                mip_bias: settings.number("mip_bias") as f32,
                trilinear: settings.bool("trilinear"),
                settle_magnified: settings.bool("settle_magnified_coverage"),
                skip_empty: settings.bool("skip_empty_tiles"),
                range_clamp: match settings.text("march_range_clamp") {
                    "off" => 0,
                    "tiles" => 1,
                    _ => 2,
                },
                flat_size: DisplayPixels(whole("flat_below_size") as f32),
                small_size: DisplayPixels(whole("small_plant_size") as f32),
                coherent_view: settings.bool("coherent_view_pick"),
            },
            compute: ImpostorCompute {
                enabled: settings.text("march_path") == "compute",
                max_instances: whole("compute_max_instances") as u32,
                max_refs: whole("compute_tile_refs") as u32 * 1000,
                max_per_tile: whole("compute_max_per_tile") as u32,
            },
            far_hexagon: settings.text("far_proxy") == "hexagon",
            near_hull: settings.bool("near_hull"),
            shadow_early_depth: settings.bool("shadow_early_depth"),
            bake: ImpostorBakeSettings {
                options: BakeOptions {
                    mapping: match settings.text("bake_views_from") {
                        "sphere" => ViewMapping::Sphere,
                        _ => ViewMapping::Hemisphere,
                    },
                    grid: whole("bake_views") as u32,
                    resolution: whole("bake_resolution") as u32,
                    texel: (settings.number("bake_texel_cm") / 100.0) as f32,
                    max_resolution: whole("bake_max_resolution") as u32,
                    supersample: whole("bake_supersample") as u32,
                    occlusion_rays: whole("bake_occlusion_rays") as u32,
                    occlusion_range: settings.number("bake_occlusion_range") as f32,
                    visibility_rays: whole("bake_visibility_rays") as u32,
                },
                min_resolution: whole("bake_min_resolution") as u32,
                batches_per_submission: whole("bake_batches_per_submission").max(1.0) as u32,
                at_once: whole("bakes_at_once").max(1.0) as usize,
                budget_bytes: (whole("atlas_budget_mb") as u64) << 20,
                compress: settings.bool("atlas_compression"),
            },
            cast_shadows: settings.bool("cast_shadows"),
            count_pixels: settings.bool("count_pixels"),
            atlas_upload_bytes: (whole("atlas_upload_mb") as u64) << 20,
            traced_shadows: settings.bool("traced_shadows"),
            traced_coverage_once: settings.bool("traced_coverage_once"),
            traced_shadow_block: settings.number("traced_shadow_block").max(1.0) as u32,
            traced_shadows_in_reflections: settings.bool("traced_shadows_in_reflections"),
            fog_shadows: settings.bool("fog_shadows"),
            // The build shader runs 8x8 texels a group.
            fog_shadow_resolution: (settings.number("fog_shadow_resolution").max(8.0) as u32) & !7,
            fog_shadow_reach: settings.number("fog_shadow_reach").max(1.0) as f32,
            traced_first_cascade: settings.number("traced_shadow_first_cascade").max(0.0) as u32,
            traced_cell_metres: settings.number("traced_cell_metres").max(1.0) as f32,
        }
    }

    /// What the meshes' geometry cull and the impostor cull switch at.
    pub fn switch(&self) -> helio_mesh_api::ImpostorSwitch {
        helio_mesh_api::ImpostorSwitch {
            size: if self.enabled {
                self.switch_size
            } else {
                DisplayPixels(0.0)
            },
            dissolve_band: self.dissolve_band,
        }
    }
}

/// Whether a traced shadow ray takes a crown's coverage once
/// (`impostors.traced_coverage_once`), a graph setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpostorTracedCoverageOnce(pub bool);

/// The impostor cull's view range ([`ImpostorSettings::draw_distance`]), a
/// graph setting like the switch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImpostorDrawDistance(pub f32);

/// The distance past which a source's far plants draw as rectangles
/// ([`ImpostorSettings::far_quad_distance`]), a graph setting like the draw distance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImpostorFarQuads(pub f32);

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Applies, Kind, Value};

    fn with(key: &str, value: Value) -> ImpostorSettings {
        ImpostorSettings::from_settings(&IMPOSTORS.resolve(|k| (k == key).then(|| value.clone())))
    }

    #[test]
    fn a_project_without_keys_keeps_the_built_in_behaviour() {
        let s = ImpostorSettings::default();
        assert!(s.enabled);
        // 510 render pixels at the default render scale of 0.75 (512 before sizes were in display pixels).
        assert_eq!(s.switch().size, DisplayPixels(680.0));
        assert_eq!(s.switch().size.at(0.75), 510.0);
        assert_eq!(s.dissolve_band, 0.0);
        assert_eq!(s.draw_distance, 0.0);
        assert_eq!(s.far_quad_distance, 192.0);
        assert!(s.drawn_leaf_normals);
        // The march's constants as `impostor_views.wgsl` and
        // `impostor_march.wgsl` declare them.
        assert_eq!(
            s.march,
            ImpostorMarch {
                shell: 0.12,
                views: 3,
                mip_bias: -0.75,
                trilinear: true,
                settle_magnified: true,
                skip_empty: true,
                range_clamp: 2,
                flat_size: DisplayPixels(0.0),
                small_size: DisplayPixels(0.0),
                coherent_view: false,
            }
        );
        assert!(!s.compute.enabled);
        assert!(!s.far_hexagon);
        assert!(!s.near_hull);
        assert!(!s.shadow_early_depth);
        // Texel-size atlases by default (5.5 cm) with the reference's occlusion
        // (6 rays), every other bake option the bake's own default (whose
        // texel 0, a fixed frame size, 4 rays and reach 0.25 are what atlases
        // baked before the settings existed are keyed by).
        let o = s.bake.options;
        let d = BakeOptions {
            texel: 0.055,
            occlusion_rays: 6,
            occlusion_range: 0.15,
            visibility_rays: 12,
            ..BakeOptions::default()
        };
        assert_eq!(o, d);
        assert_eq!(s.bake.min_resolution, 192);
        assert_eq!(s.bake.batches_per_submission, 4);
        assert_eq!(s.bake.at_once, 2);
        assert_eq!(s.bake.budget_bytes, 0);
        assert!(s.bake.compress);
        assert!(s.cast_shadows);
        assert!(!s.count_pixels);
        assert_eq!(s.atlas_upload_bytes, 4 << 20);
        assert!(s.traced_shadows);
        assert!(!s.traced_coverage_once);
        assert!(!s.traced_shadows_in_reflections);
        assert!(!s.fog_shadows);
        assert_eq!(s.fog_shadow_resolution, 512);
        assert_eq!(s.fog_shadow_reach, 512.0);
        assert_eq!(s.traced_shadow_block, 1);
        assert_eq!(s.traced_first_cascade, 2);
    }

    #[test]
    fn the_wgsl_declares_the_march_defaults() {
        let views = include_str!("../shaders/impostor_views.wgsl");
        let march = include_str!("../shaders/impostor_march.wgsl");
        for line in [
            "override IMPOSTOR_SHELL: f32 = 0.12;",
            "override IMPOSTOR_LOD_BIAS: f32 = -0.75;",
            "override IMPOSTOR_TRILINEAR: bool = true;",
            "override IMPOSTOR_SETTLE_MAGNIFIED: bool = true;",
        ] {
            assert!(views.contains(line), "{line}");
        }
        for line in [
            "override IMPOSTOR_VIEWS: u32 = 3u;",
            "override IMPOSTOR_RANGE_CLAMP: u32 = 2u;",
            "override IMPOSTOR_FLAT_SIZE: f32 = 0.0;",
            "override IMPOSTOR_SMALL_SIZE: f32 = 0.0;",
            "override IMPOSTOR_COHERENT_VIEW: bool = false;",
        ] {
            assert!(march.contains(line), "{line}");
        }
        for (name, _) in ImpostorMarch::default().constants() {
            assert!(
                views.contains(&format!("override {name}:"))
                    || march.contains(&format!("override {name}:")),
                "{name}"
            );
        }
    }

    #[test]
    fn every_key_changes_its_value() {
        let base = ImpostorSettings::default();
        let cases: &[(&str, Value)] = &[
            ("enabled", Value::Bool(false)),
            ("switch_size", Value::Number(384.0)),
            ("dissolve_band", Value::Number(0.5)),
            ("draw_distance", Value::Number(2000.0)),
            ("far_quad_distance", Value::Number(400.0)),
            ("drawn_leaf_normals", Value::Bool(false)),
            ("depth_shell", Value::Number(0.3)),
            ("views_per_ray", Value::Number(2.0)),
            ("mip_bias", Value::Number(0.0)),
            ("trilinear", Value::Bool(false)),
            ("settle_magnified_coverage", Value::Bool(false)),
            ("skip_empty_tiles", Value::Bool(false)),
            ("near_hull", Value::Bool(true)),
            ("bake_views", Value::Number(16.0)),
            ("bake_resolution", Value::Number(448.0)),
            ("bake_texel_cm", Value::Number(8.0)),
            ("bake_max_resolution", Value::Number(512.0)),
            ("bake_min_resolution", Value::Number(128.0)),
            ("bake_views_from", Value::Text("sphere".into())),
            ("bake_supersample", Value::Number(2.0)),
            ("bake_occlusion_rays", Value::Number(8.0)),
            ("bake_occlusion_range", Value::Number(0.5)),
            ("bake_visibility_rays", Value::Number(4.0)),
            ("bake_batches_per_submission", Value::Number(8.0)),
            ("bakes_at_once", Value::Number(4.0)),
            ("atlas_upload_mb", Value::Number(16.0)),
            ("atlas_budget_mb", Value::Number(1024.0)),
            ("atlas_compression", Value::Bool(false)),
            ("cast_shadows", Value::Bool(false)),
            ("traced_shadows", Value::Bool(false)),
            ("traced_coverage_once", Value::Bool(true)),
            ("traced_shadow_block", Value::Number(2.0)),
            ("traced_shadows_in_reflections", Value::Bool(true)),
            ("traced_shadow_first_cascade", Value::Number(0.0)),
            ("fog_shadows", Value::Bool(true)),
            ("fog_shadow_resolution", Value::Number(1024.0)),
            ("fog_shadow_reach", Value::Number(256.0)),
            ("traced_cell_metres", Value::Number(16.0)),
            ("near_hull", Value::Bool(true)),
            ("count_pixels", Value::Bool(true)),
            ("march_range_clamp", Value::Text("off".into())),
            ("flat_below_size", Value::Number(16.0)),
            ("small_plant_size", Value::Number(16.0)),
            ("coherent_view_pick", Value::Bool(true)),
            ("far_proxy", Value::Text("hexagon".into())),
            ("march_path", Value::Text("compute".into())),
            ("compute_max_instances", Value::Number(65536.0)),
            ("compute_tile_refs", Value::Number(512.0)),
            ("compute_max_per_tile", Value::Number(256.0)),
            ("shadow_early_depth", Value::Bool(true)),
            ("near_hull", Value::Bool(true)),
            ("traced_shadows_in_reflections", Value::Bool(true)),
        ];
        for setting in IMPOSTORS.settings {
            assert!(
                cases.iter().any(|(k, _)| *k == setting.key),
                "{} has no case",
                setting.key
            );
        }
        for (key, value) in cases {
            assert_ne!(with(key, value.clone()), base, "{key} changes nothing");
        }
        assert_eq!(with("mip_bias", Value::Number(0.0)).march.mip_bias, 0.0);
        assert!(with("near_hull", Value::Bool(true)).near_hull);
        assert_eq!(
            with("bake_resolution", Value::Number(448.0))
                .bake
                .options
                .resolution,
            448
        );
        assert_eq!(
            with("bake_views_from", Value::Text("sphere".into()))
                .bake
                .options
                .mapping,
            ViewMapping::Sphere
        );
        assert_eq!(
            with("atlas_budget_mb", Value::Number(1024.0))
                .bake
                .budget_bytes,
            1 << 30
        );
    }

    /// A band past half the switch size draws whole stands of trees twice: a
    /// project that stored one gets the widest that makes sense.
    #[test]
    fn the_band_ends_where_it_still_makes_sense() {
        assert_eq!(with("dissolve_band", Value::Number(2.0)).dissolve_band, 0.5);
    }

    #[test]
    fn values_out_of_range_are_clamped() {
        let s = with("views_per_ray", Value::Number(100_000.0));
        assert_eq!(s.march.views, 3);
        let s = with("depth_shell", Value::Number(-4.0));
        assert_eq!(s.march.shell, 0.05);
        let s = with("bakes_at_once", Value::Number(0.0));
        assert_eq!(s.bake.at_once, 1);
    }

    #[test]
    fn every_setting_is_described_bounded_and_in_a_section() {
        let sections = [HANDOVER, DRAWING, BAKING, MEMORY, SHADOWS, DEBUG];
        let mut keys = std::collections::HashSet::new();
        for s in IMPOSTORS.settings {
            assert!(keys.insert(s.key), "{} twice", s.key);
            assert!(
                !s.label.is_empty() && s.description.len() > 40,
                "{} is not described",
                s.key
            );
            assert!(sections.contains(&s.page), "{} is in no section", s.key);
            match s.kind {
                Kind::Number { min, max, step } => assert!(min < max && step > 0.0, "{}", s.key),
                Kind::Integer { min, max } => assert!(min < max, "{}", s.key),
                Kind::Choice(options) => assert!(options.len() > 1, "{}", s.key),
                Kind::Toggle | Kind::Color => {}
            }
            assert_eq!(
                s.accept(s.default.clone()).as_ref(),
                Some(&s.default),
                "{}: default out of range",
                s.key
            );
            assert!(
                s.advanced,
                "{}: the front page is the choices' owner's",
                s.key
            );
            if let Some((key, _)) = s.enabled_when {
                assert!(
                    IMPOSTORS.setting(key).is_some(),
                    "{} waits for {key}",
                    s.key
                );
            }
        }
    }

    #[test]
    fn a_small_mesh_gets_the_least_frame_and_a_larger_one_keeps_its_own() {
        let bake = ImpostorBakeSettings::default();
        let side =
            |bake: &ImpostorBakeSettings, radius| square_side(&bake.options_for(radius), radius);
        // A grass tuft, which the texel size alone gives 64 texels.
        assert_eq!(square_side(&bake.options, 1.7), 64);
        assert_eq!(side(&bake, 1.7), 192);
        // A tree keeps the options, and so its stored atlas.
        assert_eq!(bake.options_for(8.0), bake.options);
        assert_eq!(side(&bake, 8.0), 320);
        // The largest picture and a fixed size win.
        let mut other = bake;
        other.options.max_resolution = 128;
        assert_eq!(side(&other, 1.7), 128);
        other.options.texel = 0.0;
        assert_eq!(other.options_for(1.7), other.options);
    }

    #[test]
    fn what_rebuilds_and_what_applies_live() {
        let rebuilds = |key: &str| IMPOSTORS.setting(key).unwrap().applies == Applies::Rebuild;
        // Pipeline constants and graph settings.
        for key in [
            "enabled",
            "switch_size",
            "dissolve_band",
            "draw_distance",
            "far_quad_distance",
            "depth_shell",
            "views_per_ray",
            "mip_bias",
            "trilinear",
            "settle_magnified_coverage",
            "skip_empty_tiles",
            "near_hull",
            "march_range_clamp",
            "flat_below_size",
            "small_plant_size",
            "coherent_view_pick",
            "far_proxy",
            "march_path",
            "compute_max_instances",
            "compute_tile_refs",
            "compute_max_per_tile",
            "shadow_early_depth",
            "traced_shadows",
            "traced_coverage_once",
            "traced_shadows_in_reflections",
            "fog_shadows",
            "fog_shadow_resolution",
            "fog_shadow_reach",
            "traced_shadow_first_cascade",
            "traced_cell_metres",
        ] {
            assert!(rebuilds(key), "{key}");
        }
        // Read by the host each frame.
        for key in [
            "drawn_leaf_normals",
            "bake_batches_per_submission",
            "bakes_at_once",
            "atlas_upload_mb",
            "atlas_budget_mb",
            "atlas_compression",
            "cast_shadows",
            "bake_views",
            "bake_resolution",
            "bake_texel_cm",
            "bake_max_resolution",
            "bake_min_resolution",
            "bake_views_from",
            "bake_supersample",
            "bake_occlusion_rays",
            "bake_occlusion_range",
            "bake_visibility_rays",
            "traced_shadow_block",
            "count_pixels",
        ] {
            assert!(!rebuilds(key), "{key}");
        }
    }
}
