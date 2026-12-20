//! The impostors' host settings ([`IMPOSTORS`], `helio_settings`).
//!
//! Every default is the constant the code used before the key existed, except
//! three the user approved on 2026-12-06 for parity with SmartImposter: the
//! level bias -0.75 with blended levels, compressed atlases and traced impostor
//! sun shadows (`a_project_without_keys_keeps_the_built_in_behaviour`); and the
//! divergence audit of 2026-12-09 returned the shell (0.12), the most march
//! steps (40) and the baked occlusion (6 rays, reach 0.15 radii) to the
//! references' values (`.agents/FOLIAGE_STORED_PLAN.md`, "Divergence ledger").
//! The sections:
//! Selection (which meshes draw as impostors), Quality (the march), Bake (what
//! an atlas holds: a change bakes every atlas again), Memory, Shadows and
//! Debug.

use helio_impostor_bake::BakeOptions;
use helio_impostor_format::ViewMapping;
use helio_settings::{choice, integer, live, number, pick, toggle, Choice, Group, Resolved};

const SELECTION: &str = "Selection";
const QUALITY: &str = "Quality";
const BAKE: &str = "Bake";
const MEMORY: &str = "Memory";
const SHADOWS: &str = "Shadows";
const DEBUG: &str = "Debug";

const VIEW_MAPPINGS: &[Choice] = &[
    choice("hemisphere", "Upper hemisphere"),
    choice("sphere", "Full sphere"),
];

const RANGE_CLAMPS: &[Choice] = &[
    choice("off", "Off"),
    choice("tiles", "Occupied tiles"),
    choice("tiles_depth", "Occupied tiles and depths"),
];

const FAR_PROXIES: &[Choice] = &[
    choice("rectangle", "Rectangle"),
    choice("hexagon", "Silhouette hexagon"),
];

const MARCH_PATHS: &[Choice] = &[
    choice("raster", "Raster (a march a proxy fragment)"),
    choice("compute", "Compute (a march a pixel)"),
];

/// A host lists this with its other settings groups.
pub static IMPOSTORS: Group = Group {
    key: "impostors",
    title: "Mesh Impostors",
    description: "Meshes with impostors on are drawn from a baked atlas where they are small on screen",
    settings: &[
        // ── Selection ───────────────────────────────────────────────────────
        toggle(
            "enabled",
            "Mesh Impostors",
            SELECTION,
            true,
            "Draw meshes that have impostors on from their baked atlas where they are small on screen",
        ),
        integer(
            "switch_pixels",
            "Switch Size (pixels)",
            SELECTION,
            (8, 4096),
            512,
            "A mesh whose bounds are no wider on screen than this is drawn as its impostor. A larger number switches nearer the camera: less geometry to draw, softer trees past the atlas's frame size (Bake / Frame Resolution)",
        ),
        number(
            "dissolve_band",
            "Switch Dissolve Band",
            SELECTION,
            (0.0, 2.0, 0.05),
            0.0,
            "A band outside the switch size, as a fraction of it, in which a mesh and its impostor both draw and dissolve into each other pixel by pixel, so the hand-over does not pop. 0: an instant hand-over. 0.25 spreads it over the sizes from the switch to 1.25 times it. The band costs the geometry and the impostor over it, and lets the switch size be smaller",
        ),
        number(
            "draw_distance",
            "Draw Distance (metres)",
            SELECTION,
            (0.0, 100_000.0, 10.0),
            0.0,
            "Impostors farther from the camera than this are not drawn at all (their meshes neither): fewer instances to cull and march in very large worlds. 0: no limit",
        ),
        number(
            "far_quad_distance",
            "Far Rectangle Distance (metres)",
            QUALITY,
            (0.0, 5000.0, 10.0),
            192.0,
            "Stored foliage impostors farther from the camera than this are drawn from a camera-facing rectangle of two triangles that covers the baked box's silhouette, in place of the box's twelve: the same march and the same picture, a third of the vertices. Only plants a depth band holds wholly beyond this distance use it. 0: boxes everywhere",
        ),
        // ── Quality ─────────────────────────────────────────────────────────
        live(toggle(
            "drawn_leaf_normals",
            "Per-Sample Leaf Normals",
            QUALITY,
            true,
            "Draw each sample's normal from the atlas texel's spread, which keeps foliage as bright as its triangles at the cost of noise a temporal resolve removes. Off: one averaged normal a texel, smoother and darker",
        )),
        number(
            "depth_shell",
            "Depth Shell (radii)",
            QUALITY,
            (0.05, 1.0, 0.01),
            0.12,
            "How deep the solid behind a baked surface is, as a fraction of the mesh's bounding radius: the depth a ray must cross to hit (default 0.12, as SmartImposter marches). Thinner shows more gaps in a crown seen from the side and from below and costs more march steps (a step moves at most 0.8 of the shell in depth); thicker fills more of the crown, smears trunks seen from the side and is cheaper. Changing it rebuilds the renderer",
        ),
        integer(
            "max_march_steps",
            "Most March Steps",
            QUALITY,
            (8, 128),
            40,
            "The most depth samples one pixel's march takes through an impostor's box (default 40, as SmartImposter marches). Fewer cost less GPU time at grazing views and can miss thin parts. Changing it rebuilds the renderer",
        ),
        integer(
            "refine_steps",
            "Surface Refinement Steps",
            QUALITY,
            (0, 10),
            6,
            "Halvings that place a hit between the last two march samples: each halves the depth error of the surface. Changing it rebuilds the renderer",
        ),
        number(
            "mip_bias",
            "Atlas Level Bias",
            QUALITY,
            (-2.0, 2.0, 0.05),
            -0.75,
            "Added to the atlas level a pixel reads (default -0.75, as SmartImposter reads). Negative reads finer levels: sharper impostors, more shimmer under motion. Positive reads coarser ones: softer and steadier. Changing it rebuilds the renderer",
        ),
        toggle(
            "settle_magnified_coverage",
            "Settle Magnified Impostor Edges",
            QUALITY,
            true,
            "A plant nearer than its atlas was baked for (a pixel smaller than an atlas texel) draws its edge where the atlas's coverage crosses one half instead of at a random level: no dither band as wide as the texel is in pixels. The same for the normal: its draw across the texel's spread narrows toward the texel's own normal, so a trunk or crown seen close up is not salt-and-pepper shaded (a little brighter or darker than the spread's average there). Off: the random level and the whole spread everywhere, which the temporal resolve averages only while the camera is still. Changing it rebuilds the renderer",
        ),
        toggle(
            "trilinear",
            "Blend Atlas Levels",
            QUALITY,
            true,
            "Read colour, normal and material from the two atlas levels around a pixel's size and blend them, instead of one whole level a mesh: no step in sharpness as a mesh moves away, three more texture reads a hit. The march's depth stays on the nearest whole level. Changing it rebuilds the renderer",
        ),
        toggle(
            "skip_empty_tiles",
            "Skip Empty Tiles",
            QUALITY,
            true,
            "Drop a pixel's march where the ray passes only parts of the atlas view that hold nothing (a 32 by 32 occupancy a view and level, built on the GPU when the atlas loads). The picture is the same; fewer depth samples for misses, a few buffer reads more for hits. Off: every ray that meets the view's content box marches. Changing it rebuilds the renderer",
        ),
        pick(
            "march_range_clamp",
            "Clamp March To Occupied Tiles",
            QUALITY,
            RANGE_CLAMPS,
            "tiles_depth",
            "Take only the march samples that can lie in a part of the atlas view that holds something: by the 32 by 32 occupancy the ray passes over, and by the depths of those parts too. The samples stay where they were, so the picture is the same; fewer depth reads for a few buffer reads. Changing it rebuilds the renderer",
        ),
        integer(
            "flat_below_pixels",
            "Flat Impostor Below (pixels)",
            QUALITY,
            (0, 64),
            0,
            "A plant narrower on screen than this takes one coverage sample on the middle of its atlas view and no march, with that plane's depth: much less GPU time on distant plants, a flat depth a plant (traced shadows on distant crowns change) and slightly different silhouettes. 0: every plant marches. Changing it rebuilds the renderer",
        ),
        integer(
            "small_plant_pixels",
            "Small Plant Size (pixels)",
            QUALITY,
            (0, 256),
            0,
            "A plant narrower on screen than this refines its hits with Small Plant Refinement Steps instead of Surface Refinement Steps: less GPU time, a coarser depth on distant plants. 0: none. Changing it rebuilds the renderer",
        ),
        integer(
            "small_plant_refine_steps",
            "Small Plant Refinement Steps",
            QUALITY,
            (0, 10),
            3,
            "Halvings that place a hit of a plant narrower than Small Plant Size; unused while that is 0. Changing it rebuilds the renderer",
        ),
        toggle(
            "coherent_view_pick",
            "One View Per Plant",
            QUALITY,
            false,
            "Draw every pixel of a plant from one of its atlas views, chosen once a plant, instead of blending the three nearest views by a random pick a pixel: the march reads fewer texture blocks; a plant can pop as the view angle changes and neighbouring views no longer blend. Changing it rebuilds the renderer",
        ),
        pick(
            "far_proxy",
            "Far Proxy Shape",
            QUALITY,
            FAR_PROXIES,
            "rectangle",
            "What far stored foliage (past Far Rectangle Distance) rasterizes: a rectangle that covers the baked box, or the box's silhouette as a hexagon of four triangles, which launches fewer fragments for six more vertices a plant. The picture is the same. A source that does not ask for the vertex count keeps the rectangle. Changing it rebuilds the renderer",
        ),
        pick(
            "march_path",
            "March Path",
            QUALITY,
            MARCH_PATHS,
            "raster",
            "Raster: each proxy box's fragments march and the depth test keeps the nearest hit. Compute: impostors are binned into screen tiles, each pixel marches them nearest first and stops at the first that can no longer be in front, and each covered pixel is shaded once. Needs texture binding arrays; without them, past the binding array limit of atlases and while a debug view or pixel counting is on, the raster path draws. Changing it rebuilds the renderer",
        ),
        integer(
            "compute_max_instances",
            "Compute March: Most Instances",
            QUALITY,
            (1024, 1_048_576),
            262_144,
            "The most impostor instances the compute march bins in a frame (208 bytes of video memory each); those past it are not drawn. Unused on the raster path. Changing it rebuilds the renderer",
        ),
        integer(
            "compute_tile_refs",
            "Compute March: Tile References (thousands)",
            QUALITY,
            (64, 16_384),
            2048,
            "How many thousand instance-to-screen-tile references the compute march holds in a frame (4 bytes each); past it some plants are missing from some tiles. Unused on the raster path. Changing it rebuilds the renderer",
        ),
        integer(
            "compute_max_per_tile",
            "Compute March: Most Instances Per Tile",
            QUALITY,
            (64, 8192),
            1024,
            "The most instances one 8 by 8 pixel tile of the compute march lists; past it some plants are missing from that tile. Bounds the work of one tile. Unused on the raster path. Changing it rebuilds the renderer",
        ),
        // ── Bake ────────────────────────────────────────────────────────────
        live(integer(
            "bake_views",
            "Views per Side",
            BAKE,
            (4, 32),
            12,
            "The atlas holds this many views a side of its view grid (12: 144 views). More views: less ghosting between neighbouring views, more memory (it grows with the square). Changing it bakes every atlas again",
        )),
        live(integer(
            "bake_resolution",
            "Frame Resolution (texels)",
            BAKE,
            (64, 1024),
            256,
            "Texels across one view's square frame, rounded up to 32 (frames are then cropped to the mesh). Sharper impostors near the switch at the cost of memory and bake time, both growing with the square. Changing it bakes every atlas again",
        )),
        live(number(
            "bake_texel_cm",
            "Texel Size (cm)",
            BAKE,
            (0.0, 50.0, 0.5),
            5.5,
            "Above 0: the size of one atlas texel on the mesh, so a mesh's frame resolution follows its size and every mesh is as sharp at the same distance (5.5 cm gives a 16 m tree 448 texels). 0: every mesh gets Frame Resolution texels whatever its size. Changing it bakes every atlas again",
        )),
        live(integer(
            "bake_max_resolution",
            "Most Frame Resolution (texels)",
            BAKE,
            (64, 1024),
            448,
            "The largest frame a Texel Size may give a big mesh: bounds the memory and bake time of one atlas. Changing it bakes every atlas again",
        )),
        live(pick(
            "bake_views_from",
            "Views Captured From",
            BAKE,
            VIEW_MAPPINGS,
            "hemisphere",
            "Upper hemisphere: views from above the horizon only, all the atlas's resolution where rooted meshes (trees, rocks, buildings) are seen from. Full sphere: views from below as well, for meshes seen from any side (floating, flying or upside-down), at half the views above. Changing it bakes every atlas again",
        )),
        live(integer(
            "bake_supersample",
            "Sub-samples per Texel (per axis)",
            BAKE,
            (1, 4),
            3,
            "Rays a texel is traced with along each axis (3: 9 rays): smoother edges and coverage, bake time grows with the square. Changing it bakes every atlas again",
        )),
        live(integer(
            "bake_occlusion_rays",
            "Occlusion Rays",
            BAKE,
            (0, 16),
            6,
            "Ambient occlusion rays a sample traces into the mesh itself (default 6, as SmartImposter bakes): darkens the inside of a crown, which no light of the frame can reach from outside the impostor's box. 0: no occlusion baked, so an impostor takes the same light as its mesh, whose leaves carry only their material's occlusion; the crown then has no dark inside. Above 0 the impostor reads darker than the geometry it hands over from. Changing it bakes every atlas again (bake time only; the march reads the same texel)",
        )),
        live(integer(
            "bake_visibility_rays",
            "Sky Visibility Rays",
            BAKE,
            (0, 32),
            12,
            "Rays a sample traces through the whole mesh in every direction (default 12, as SmartImposter bakes): how much sky a texel sees, weighted towards up, scales its baked occlusion by 0.7 to 1, so the inside of a crown takes less of the sky's light than its open top. 0: the occlusion rays alone. Changing it bakes every atlas again (bake time only; the march reads the same texel)",
        )),
        live(number(
            "bake_occlusion_range",
            "Occlusion Reach (radii)",
            BAKE,
            (0.05, 1.0, 0.05),
            0.15,
            "How far an occlusion ray looks for the mesh, as a fraction of its bounding radius (default 0.15: SmartImposter reaches 1.5 m scaled by the radius over 8 m, kept between 0.2 and 1, which is 0.12 to 0.19 of a 8 to 12 m crown's radius). Changing it bakes every atlas again",
        )),
        live(integer(
            "bake_batches_per_submission",
            "Bake Batches per Submission",
            BAKE,
            (1, 12),
            4,
            "How many batches of a bake the GPU is given at once. More prepares atlases sooner; fewer leaves the editor's own drawing smoother while one bakes",
        )),
        live(integer(
            "bakes_at_once",
            "Atlases Loaded at Once",
            BAKE,
            (1, 8),
            2,
            "How many atlases are loaded or baked at the same time while a level opens. More readies a level's impostors sooner and holds more memory meanwhile (a loading atlas holds its file and its levels)",
        )),
        // ── Memory ──────────────────────────────────────────────────────────
        live(integer(
            "atlas_upload_mb",
            "Atlas Upload Budget (MiB a frame)",
            MEMORY,
            (0, 256),
            4,
            "How many megabytes of a loaded atlas go up to the GPU in a 60 Hz frame (slower frames carry more, so an atlas is up in a bounded time). An atlas is drawn once all of it is up (its meshes draw their geometry until then). 0: all of it in one frame, which stalls that frame",
        )),
        live(toggle(
            "atlas_compression",
            "Compress Atlases",
            MEMORY,
            true,
            "Keep atlases block compressed on the GPU: colour and material BC7, depth and normal BC5, the material map a level coarser. 3.25 bytes a texel against 16 (an atlas takes about a fifth of the memory) and less bandwidth for the march; small block errors in colour and depth. Needs a device that samples BC; others keep the raw atlas. Changing it loads every atlas again",
        )),
        live(integer(
            "atlas_budget_mb",
            "Atlas Memory Budget (MiB)",
            MEMORY,
            (0, 65_536),
            0,
            "The most video memory the resident atlases may take together. A mesh whose atlas would go past it keeps drawing its geometry, and the Problems panel says so. 0: no limit",
        )),
        // ── Shadows ─────────────────────────────────────────────────────────
        live(toggle(
            "cast_shadows",
            "Impostor Shadow Casters",
            SHADOWS,
            true,
            "Cast the sun's far shadows from the atlases where no mesh could shadow itself through them and a shadow texel is no finer than an atlas texel. Off: every shadow is cast by the triangles, exact and more GPU time over many meshes",
        )),
        toggle(
            "shadow_early_depth",
            "Early Depth In Impostor Shadow Casters",
            SHADOWS,
            false,
            "Impostor shadow casters rasterize the front faces of their boxes and declare the depth conservative, so a hidden shadow texel is not marched (today they rasterize the back faces, which cannot reject). Can differ where a box crosses a shadow view's near plane. Needs early depth control on the device. Changing it rebuilds the renderer",
        ),
        // Rebuilds the graph: the tracer asks for the frame's history where
        // its pass stands, which only building the graph does.
        toggle(
            "traced_shadows",
            "Traced Impostor Sun Shadows",
            SHADOWS,
            true,
            "Static meshes with a ready atlas cast no sun shadow maps: a ray from every surface towards the sun marches their atlases instead, averaged over frames. Fog and other readers of the shadow maps lose their shadows. Needs the deferred pipeline and binding arrays. Changing it rebuilds the renderer",
        ),
        integer(
            "traced_shadow_first_cascade",
            "First Traced Cascade",
            SHADOWS,
            (0, 4),
            2,
            "With traced shadows, the sun's cascades nearer than this one keep the meshes' own shadows (cascade 0 reaches 16 m, 1 reaches 80 m): the leaves' gaps make sun flecks on the ground near the camera, and those cascades redraw when the camera moves. 0: every tree is traced (no redraws, no flecks near the camera). Changing it rebuilds the renderer",
        ),
        integer(
            "traced_cell_metres",
            "Traced Shadow Cell (m)",
            SHADOWS,
            (4, 32),
            8,
            "The side of a cell of the grid the traced sun shadows look casters up in; the grid is 512 cells across, so its reach from the eye grows with the cell (8 m: 1.8 km, 16 m: 3.8 km) and so do the casters it lists (with the square) and those a ray tests in a cell. Past the reach the sun's far cover stands in (shadows.sun_far_cover_from should start there). Changing it rebuilds the renderer",
        ),
        live(integer(
            "traced_shadow_block",
            "Traced Shadow Block (pixels)",
            SHADOWS,
            (1, 2),
            1,
            "1: every pixel traces a ray every frame. 2: one pixel of each 2x2 a frame, the others keep their reprojected history: less GPU time, noisier and slower to settle",
        )),
        // ── Debug ───────────────────────────────────────────────────────────
        live(toggle(
            "count_pixels",
            "Count Impostor Pixels",
            DEBUG,
            false,
            "Count the impostors' marched fragments, shaded pixels and march samples into the frame statistics (an estimate from one fragment in sixteen). Some GPU time while on; the impostor debug views the drawer paints count too",
        )),
    ],
};

/// How a pixel marches an atlas (Quality): pipeline constants of every pass
/// that marches (`impostor_views.wgsl`, `impostor_march.wgsl`), so a change
/// rebuilds the graph. The default is the march as it was built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorMarch {
    /// Depth of the solid behind a baked surface, in radii.
    pub shell: f32,
    pub max_steps: u32,
    pub refine_steps: u32,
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
    /// Plants narrower than this (pixels) take one sample; 0: none.
    pub flat_pixels: u32,
    /// Plants narrower than this (pixels) refine with `small_refine`; 0: none.
    pub small_pixels: u32,
    pub small_refine: u32,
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
    pub fn constants(&self) -> [(&'static str, f64); 12] {
        [
            ("IMPOSTOR_SHELL", f64::from(self.shell)),
            ("IMPOSTOR_MAX_STEPS", f64::from(self.max_steps)),
            ("IMPOSTOR_REFINE_STEPS", f64::from(self.refine_steps)),
            ("IMPOSTOR_LOD_BIAS", f64::from(self.mip_bias)),
            ("IMPOSTOR_TRILINEAR", f64::from(u8::from(self.trilinear))),
            ("IMPOSTOR_SETTLE_MAGNIFIED", f64::from(u8::from(self.settle_magnified))),
            ("IMPOSTOR_SKIP_EMPTY", f64::from(u8::from(self.skip_empty))),
            ("IMPOSTOR_RANGE_CLAMP", f64::from(self.range_clamp)),
            ("IMPOSTOR_FLAT_PIXELS", f64::from(self.flat_pixels)),
            ("IMPOSTOR_SMALL_PIXELS", f64::from(self.small_pixels)),
            ("IMPOSTOR_SMALL_REFINE", f64::from(self.small_refine)),
            ("IMPOSTOR_COHERENT_VIEW", f64::from(u8::from(self.coherent_view))),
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

/// Whether far proxies are the silhouette hexagon (`impostors.far_proxy`), a
/// graph setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpostorFarHexagon(pub bool);

/// How atlases are loaded and baked (Bake, Memory): read by the impostor host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorBakeSettings {
    pub options: BakeOptions,
    pub batches_per_submission: u32,
    pub at_once: usize,
    /// Bytes the resident atlases may take; 0: no limit.
    pub budget_bytes: u64,
    /// Block compress atlases where the device samples BC.
    pub compress: bool,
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
    pub switch_pixels: u32,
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
    pub shadow_early_depth: bool,
    pub bake: ImpostorBakeSettings,
    pub cast_shadows: bool,
    pub count_pixels: bool,
    /// Bytes of atlas texels uploaded a frame; 0: all at once.
    pub atlas_upload_bytes: u64,
    pub traced_shadows: bool,
    pub traced_shadow_block: u32,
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
            switch_pixels: whole("switch_pixels") as u32,
            dissolve_band: whole("dissolve_band") as f32,
            draw_distance: whole("draw_distance") as f32,
            far_quad_distance: whole("far_quad_distance") as f32,
            drawn_leaf_normals: settings.bool("drawn_leaf_normals"),
            march: ImpostorMarch {
                shell: settings.number("depth_shell") as f32,
                max_steps: whole("max_march_steps") as u32,
                refine_steps: whole("refine_steps") as u32,
                mip_bias: settings.number("mip_bias") as f32,
                trilinear: settings.bool("trilinear"),
                settle_magnified: settings.bool("settle_magnified_coverage"),
                skip_empty: settings.bool("skip_empty_tiles"),
                range_clamp: match settings.text("march_range_clamp") {
                    "off" => 0,
                    "tiles" => 1,
                    _ => 2,
                },
                flat_pixels: whole("flat_below_pixels") as u32,
                small_pixels: whole("small_plant_pixels") as u32,
                small_refine: whole("small_plant_refine_steps") as u32,
                coherent_view: settings.bool("coherent_view_pick"),
            },
            compute: ImpostorCompute {
                enabled: settings.text("march_path") == "compute",
                max_instances: whole("compute_max_instances") as u32,
                max_refs: whole("compute_tile_refs") as u32 * 1000,
                max_per_tile: whole("compute_max_per_tile") as u32,
            },
            far_hexagon: settings.text("far_proxy") == "hexagon",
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
                batches_per_submission: whole("bake_batches_per_submission").max(1.0) as u32,
                at_once: whole("bakes_at_once").max(1.0) as usize,
                budget_bytes: (whole("atlas_budget_mb") as u64) << 20,
                compress: settings.bool("atlas_compression"),
            },
            cast_shadows: settings.bool("cast_shadows"),
            count_pixels: settings.bool("count_pixels"),
            atlas_upload_bytes: (whole("atlas_upload_mb") as u64) << 20,
            traced_shadows: settings.bool("traced_shadows"),
            traced_shadow_block: settings.number("traced_shadow_block").max(1.0) as u32,
            traced_first_cascade: settings.number("traced_shadow_first_cascade").max(0.0) as u32,
            traced_cell_metres: settings.number("traced_cell_metres").max(1.0) as f32,
        }
    }

    /// What the meshes' geometry cull and the impostor cull switch at.
    pub fn switch(&self) -> helio_mesh_api::ImpostorSwitch {
        helio_mesh_api::ImpostorSwitch {
            pixels: if self.enabled {
                self.switch_pixels as f32
            } else {
                0.0
            },
            dissolve_band: self.dissolve_band,
        }
    }
}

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
        assert_eq!(s.switch_pixels, 512);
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
                max_steps: 40,
                refine_steps: 6,
                mip_bias: -0.75,
                trilinear: true,
                settle_magnified: true,
                skip_empty: true,
                range_clamp: 2,
                flat_pixels: 0,
                small_pixels: 0,
                small_refine: 3,
                coherent_view: false,
            }
        );
        assert!(!s.compute.enabled);
        assert!(!s.far_hexagon);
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
        assert_eq!(s.bake.batches_per_submission, 4);
        assert_eq!(s.bake.at_once, 2);
        assert_eq!(s.bake.budget_bytes, 0);
        assert!(s.bake.compress);
        assert!(s.cast_shadows);
        assert!(!s.count_pixels);
        assert_eq!(s.atlas_upload_bytes, 4 << 20);
        assert!(s.traced_shadows);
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
            "override IMPOSTOR_MAX_STEPS: u32 = 40u;",
            "override IMPOSTOR_REFINE_STEPS: u32 = 6u;",
            "override IMPOSTOR_RANGE_CLAMP: u32 = 2u;",
            "override IMPOSTOR_FLAT_PIXELS: f32 = 0.0;",
            "override IMPOSTOR_SMALL_PIXELS: f32 = 0.0;",
            "override IMPOSTOR_SMALL_REFINE: u32 = 3u;",
            "override IMPOSTOR_COHERENT_VIEW: bool = false;",
        ] {
            assert!(march.contains(line), "{line}");
        }
        for (name, _) in ImpostorMarch::default().constants() {
            assert!(
                views.contains(&format!("override {name}:")) || march.contains(&format!("override {name}:")),
                "{name}"
            );
        }
    }

    #[test]
    fn every_key_changes_its_value() {
        let base = ImpostorSettings::default();
        let cases: &[(&str, Value)] = &[
            ("enabled", Value::Bool(false)),
            ("switch_pixels", Value::Number(384.0)),
            ("dissolve_band", Value::Number(0.5)),
            ("draw_distance", Value::Number(2000.0)),
            ("far_quad_distance", Value::Number(400.0)),
            ("drawn_leaf_normals", Value::Bool(false)),
            ("depth_shell", Value::Number(0.3)),
            ("max_march_steps", Value::Number(64.0)),
            ("refine_steps", Value::Number(3.0)),
            ("mip_bias", Value::Number(0.0)),
            ("trilinear", Value::Bool(false)),
            ("settle_magnified_coverage", Value::Bool(false)),
            ("skip_empty_tiles", Value::Bool(false)),
            ("bake_views", Value::Number(16.0)),
            ("bake_resolution", Value::Number(448.0)),
            ("bake_texel_cm", Value::Number(8.0)),
            ("bake_max_resolution", Value::Number(512.0)),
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
            ("traced_shadow_block", Value::Number(2.0)),
            ("traced_shadow_first_cascade", Value::Number(0.0)),
            ("traced_cell_metres", Value::Number(16.0)),
            ("count_pixels", Value::Bool(true)),
            ("march_range_clamp", Value::Text("off".into())),
            ("flat_below_pixels", Value::Number(16.0)),
            ("small_plant_pixels", Value::Number(16.0)),
            ("small_plant_refine_steps", Value::Number(2.0)),
            ("coherent_view_pick", Value::Bool(true)),
            ("far_proxy", Value::Text("hexagon".into())),
            ("march_path", Value::Text("compute".into())),
            ("compute_max_instances", Value::Number(65536.0)),
            ("compute_tile_refs", Value::Number(512.0)),
            ("compute_max_per_tile", Value::Number(256.0)),
            ("shadow_early_depth", Value::Bool(true)),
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
        assert_eq!(with("bake_resolution", Value::Number(448.0)).bake.options.resolution, 448);
        assert_eq!(
            with("bake_views_from", Value::Text("sphere".into())).bake.options.mapping,
            ViewMapping::Sphere
        );
        assert_eq!(with("atlas_budget_mb", Value::Number(1024.0)).bake.budget_bytes, 1 << 30);
    }

    #[test]
    fn values_out_of_range_are_clamped() {
        let s = with("max_march_steps", Value::Number(100_000.0));
        assert_eq!(s.march.max_steps, 128);
        let s = with("depth_shell", Value::Number(-4.0));
        assert_eq!(s.march.shell, 0.05);
        let s = with("bakes_at_once", Value::Number(0.0));
        assert_eq!(s.bake.at_once, 1);
    }

    #[test]
    fn every_setting_is_described_bounded_and_in_a_section() {
        let sections = [SELECTION, QUALITY, BAKE, MEMORY, SHADOWS, DEBUG];
        let mut keys = std::collections::HashSet::new();
        for s in IMPOSTORS.settings {
            assert!(keys.insert(s.key), "{} twice", s.key);
            assert!(!s.label.is_empty() && s.description.len() > 40, "{} is not described", s.key);
            assert!(sections.contains(&s.page), "{} is in no section", s.key);
            match s.kind {
                Kind::Number { min, max, step } => assert!(min < max && step > 0.0, "{}", s.key),
                Kind::Integer { min, max } => assert!(min < max, "{}", s.key),
                Kind::Choice(options) => assert!(options.len() > 1, "{}", s.key),
                Kind::Toggle | Kind::Color => {}
            }
            assert!(s.accept(s.default.clone()).is_some(), "{}: default out of range", s.key);
        }
    }

    #[test]
    fn what_rebuilds_and_what_applies_live() {
        let rebuilds = |key: &str| IMPOSTORS.setting(key).unwrap().applies == Applies::Rebuild;
        // Pipeline constants and graph settings.
        for key in ["enabled", "switch_pixels", "dissolve_band", "draw_distance", "far_quad_distance", "depth_shell",
            "max_march_steps", "refine_steps", "mip_bias", "trilinear", "settle_magnified_coverage", "skip_empty_tiles", "march_range_clamp", "flat_below_pixels",
            "small_plant_pixels", "small_plant_refine_steps", "coherent_view_pick", "far_proxy", "march_path", "compute_max_instances", "compute_tile_refs", "compute_max_per_tile", "shadow_early_depth", "traced_shadows", "traced_shadow_first_cascade", "traced_cell_metres"] {
            assert!(rebuilds(key), "{key}");
        }
        // Read by the host each frame.
        for key in ["drawn_leaf_normals", "bake_batches_per_submission", "bakes_at_once",
            "atlas_upload_mb", "atlas_budget_mb", "atlas_compression", "cast_shadows", "bake_views", "bake_resolution", "bake_texel_cm", "bake_max_resolution",
            "bake_views_from", "bake_supersample", "bake_occlusion_rays", "bake_occlusion_range", "bake_visibility_rays", "traced_shadow_block", "count_pixels"] {
            assert!(!rebuilds(key), "{key}");
        }
    }
}
