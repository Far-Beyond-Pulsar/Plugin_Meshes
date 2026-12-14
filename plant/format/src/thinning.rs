//! The thinning rules of plant pieces (`.agents/CLADE_PLAN.md`, section 3.5 L3, and "As built",
//! M2): a stable rank per piece, the density a piece is drawn at from its projected size, the
//! enlargement that keeps a thinned set's expected covered area, and the per-frame rotation that
//! lets the temporal pass resolve every piece. The cook's CPU twin and the GPU cull use these; the
//! smart-parts code of virtual geometry re-exports them (one owner).

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Stable thinning rank of instance `i`.
pub fn rank_of(i: u32) -> u32 {
    (splitmix(i as u64) >> 32) as u32
}

/// True when an instance with this rank is drawn at density `d` (0..1].
pub fn survives(rank: u32, density: f32) -> bool {
    f64::from(rank) < f64::from(density.clamp(0.0, 1.0)) * 4294967296.0
}

/// Scale of a surviving instance at density `d`: the covered area is kept.
pub fn survivor_scale(density: f32) -> f32 {
    1.0 / density.clamp(1e-4, 1.0).sqrt()
}

/// Density at which leaves of projected size `leaf_px` are thinned so survivors stay at
/// `min_leaf_px`: `(leaf_px / min_leaf_px)^2`, at least `1 / max_boost^2`, at most 1.
pub fn density_for(leaf_px: f32, min_leaf_px: f32, max_boost: f32) -> f32 {
    (leaf_px / min_leaf_px.max(1e-3)).powi(2).clamp(1.0 / (max_boost * max_boost).max(1.0), 1.0)
}

/// The GPU twin of these rules (`mp_rank_of`, `mp_survives_at`, `mp_density_for`, ...), for the
/// passes that cull plant pieces to include.
pub const THINNING_WGSL: &str = include_str!("shaders/thinning.wgsl");

/// The golden ratio's fractional part in units of `2^32`: one frame's rotation of the ranks.
pub const GOLDEN_STEP: u32 = 0x9e37_79b9;

/// A density in `0..=1` as the rank below which a piece is drawn (`f32` arithmetic, as the GPU does
/// it: the largest `f32` under `2^32` for a density of one).
pub fn threshold(density: f32) -> u32 {
    (density.clamp(0.0, 1.0) * 4_294_967_040.0) as u32
}

/// Whether a piece of stable rank `rank` is drawn at density `density` in frame `frame`: the rank
/// rotated by `frame` golden-ratio steps of `2^32` when the thinning is temporal, under the
/// density's threshold. Nested in the density at any one frame; over frames every piece is drawn in
/// its density's share of them, evenly spaced, so the temporal pass resolves the whole set. `None`:
/// the same survivors every frame. Integer arithmetic only, so the GPU twin (`mp_survives_at`) gives
/// the same answer bit for bit.
pub fn survives_at(rank: u32, density: f32, frame: Option<u32>) -> bool {
    if density >= 1.0 {
        return true;
    }
    let u = match frame {
        Some(f) => rank.wrapping_add(f.wrapping_mul(GOLDEN_STEP)),
        None => rank,
    };
    u < threshold(density)
}

/// One level of a piece as the decision reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceLevel {
    /// Object-space error (growth and widening included), in the piece's units.
    pub error: f32,
    pub triangles: u32,
    /// The level's own tube widening (1 for anything but a tube).
    pub widen: f32,
}

/// What a piece is, as the decision reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceKind {
    /// Bounding-sphere radius, the piece's units.
    pub radius: f32,
    /// A bark tube's mean radius; 0 for anything else.
    pub tube_radius: f32,
    /// An elongated foliage piece: thinned survivors widen across its axis.
    pub needle: bool,
    /// No foliage at all (bark): its pixel error is scaled by `solid_error_scale`.
    pub solid: bool,
    /// Foliage only: thinned by `min_part_px`.
    pub foliage: bool,
    /// What the cook chose for the piece's plant ([`PlantTuning`]; [`PlantTuning::NONE`]: the settings alone).
    pub plant: PlantTuning,
}

/// The cook's exponent grid: multiples of 1/256 in [`EXPONENT_RANGE`] (257 values, 9 bits).
pub const EXPONENT_STEP: f32 = 1.0 / 256.0;
pub const EXPONENT_RANGE: (f32, f32) = (0.5, 1.5);

/// An exponent on the cook's grid (clamped to [`EXPONENT_RANGE`]).
pub fn quantize_exponent(x: f32) -> f32 {
    (x.clamp(EXPONENT_RANGE.0, EXPONENT_RANGE.1) / EXPONENT_STEP).round() * EXPONENT_STEP
}

/// The twig caps a cook may choose: code `c` (1..=3) is `2 << c`.
pub const TWIG_CAPS: [f32; 3] = [4.0, 8.0, 16.0];
/// The foliage thinning sizes a cook may choose, in pixels at the default `min_part_px` of 2: code
/// `c` (1..=4) is `2.25 - 0.25 c`.
pub const PART_PX: [f32; 4] = [2.0, 1.75, 1.5, 1.25];

/// What the cook chose for one plant (`.agents/CLADE_PLAN.md`, "As built", M8), as the decision reads
/// it. [`PlantTuning::NONE`] decides bit for bit as before per-plant values existed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantTuning {
    /// Survivors' enlargement exponents, leaves then twigs, on the 1/256 grid: a thinned survivor
    /// is enlarged by the area-keeping factor raised to this power (below 1 where pieces overlap
    /// within a pixel). Exactly 1 skips the power.
    pub exponents: [f32; 2],
    /// Twigs widen at most `min(Tuning::max_twig_widen, twig_cap)` times; one of [`TWIG_CAPS`], or 0
    /// for the setting alone.
    pub twig_cap: f32,
    /// Foliage is thinned under `Tuning::min_part_px x part_px / 2` pixels (the setting stays a
    /// global override: at its default of 2 this is the plant's choice); one of [`PART_PX`], or 0
    /// for the setting alone.
    pub part_px: f32,
}

impl Default for PlantTuning {
    fn default() -> Self {
        Self::NONE
    }
}

fn exponent_code(x: f32) -> u32 {
    ((quantize_exponent(x) - EXPONENT_RANGE.0) / EXPONENT_STEP).round() as u32 ^ 128
}

fn code_exponent(c: u32) -> f32 {
    EXPONENT_RANGE.0 + ((c & 0x1ff) ^ 128) as f32 * EXPONENT_STEP
}

impl PlantTuning {
    pub const NONE: Self = Self { exponents: [1.0; 2], twig_cap: 0.0, part_px: 0.0 };

    /// The word the GPU reads (`MpPieceKind.plant`, decoded by `mp_exponents`, `mp_twig_cap`,
    /// `mp_part_px`): leaf exponent code in bits 0-8, twig in 9-17 (each its grid index XOR 128, so
    /// 1 codes as 0), twig cap code in 18-19, thinning size code in 20-22. [`Self::NONE`] is 0.
    /// Integers only: no device needs a float16 capability to read it.
    pub fn word(&self) -> u32 {
        let cap = TWIG_CAPS.iter().position(|&c| c == self.twig_cap).map_or(0, |i| i as u32 + 1);
        let part = PART_PX.iter().position(|&p| p == self.part_px).map_or(0, |i| i as u32 + 1);
        exponent_code(self.exponents[0]) | exponent_code(self.exponents[1]) << 9 | cap << 18 | part << 20
    }

    /// [`Self::word`] read back. `None` for a word no cook writes (a code out of range).
    pub fn from_word(w: u32) -> Option<Self> {
        let (cap, part) = ((w >> 18) & 3, (w >> 20) & 7);
        if w >> 23 != 0 || part > PART_PX.len() as u32 || ((w & 0x1ff) ^ 128) > 256 || (((w >> 9) & 0x1ff) ^ 128) > 256 {
            return None;
        }
        Some(Self {
            exponents: [code_exponent(w), code_exponent(w >> 9)],
            twig_cap: if cap == 0 { 0.0 } else { (2u32 << cap) as f32 },
            part_px: if part == 0 { 0.0 } else { 2.25 - 0.25 * part as f32 },
        })
    }

    /// Whether these are values a cook writes (each on its grid or list).
    pub fn is_valid(&self) -> bool {
        Self::from_word(self.word()) == Some(*self)
    }

    /// The foliage thinning size under `t` (`mp_part_px`).
    pub fn part_px(&self, t: &Tuning) -> f32 {
        if self.part_px > 0.0 {
            t.min_part_px * self.part_px / 2.0
        } else {
            t.min_part_px
        }
    }

    /// The twig widening cap under `t` (`mp_twig_cap`).
    pub fn twig_cap(&self, t: &Tuning) -> f32 {
        if self.twig_cap > 0.0 {
            t.max_twig_widen.min(self.twig_cap)
        } else {
            t.max_twig_widen
        }
    }
}

/// The draw-time settings of the decision (the `clade` group once its pass registers it;
/// defaults measured in `.agents/CLADE_PLAN.md`, "As built", M2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// A piece's level is the cheapest whose error projects under this many pixels.
    pub pixel_error: f32,
    pub solid_error_scale: f32,
    /// Foliage whose bounding diameter projects under this many pixels is thinned (0: off).
    pub min_part_px: f32,
    pub max_boost: f32,
    /// Bark tubes whose width projects under this many pixels are thinned (0: off)...
    pub min_twig_px: f32,
    /// ...when their bounding diameter projects under this many pixels.
    pub max_twig_len_px: f32,
    pub max_twig_widen: f32,
}

impl Tuning {
    /// The quality-first defaults, measured in `.agents/CLADE_PLAN.md` ("As built", M2 and M8): with
    /// temporal rotation and the plant's cooked exponents ([`PlantTuning`]), beech_B and hazel_B
    /// stay within the quarter-pixel floor at all 48 cameras while beech at its hand-over draws about
    /// 347 k triangles (twigs widened up to 16 times). 1 px of error on leaves fails the floor.
    pub const DEFAULT: Self = Self { pixel_error: 0.5, solid_error_scale: 1.0, min_part_px: 2.0, max_boost: 3.0, min_twig_px: 1.0, max_twig_len_px: 32.0, max_twig_widen: 16.0 };

    /// The WGSL `MpTuning` row (`THINNING_WGSL`): the fields in order, then a pad.
    pub fn to_gpu(&self) -> [f32; 8] {
        [self.pixel_error, self.solid_error_scale, self.min_part_px, self.max_boost, self.min_twig_px, self.max_twig_len_px, self.max_twig_widen, 0.0]
    }
}

/// What a piece draws this frame: a level, its enlargement (0: thinned out; across its axis only
/// when `across`) and its tube widening (radius multiplier, the level's own included).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub level: u32,
    pub scale: f32,
    pub widen: f32,
    pub across: bool,
}

/// The decision for one placed piece: `levels` its chain (finest first), `px_per_unit` how many
/// pixels one of its units covers at its nearest point to the eye, `rank` its stable rank, `frame`
/// the frame when thinning is temporal. The cheapest level (fewest triangles, the first of equals)
/// whose error projects under the pixel error, level 0 when none does; then foliage thinning by its
/// projected size and tube thinning by its projected width. The GPU twin is `mp_decide`.
pub fn decide(levels: &[PieceLevel], kind: &PieceKind, px_per_unit: f32, rank: u32, frame: Option<u32>, t: &Tuning) -> Decision {
    let pe = pixel_error_of(kind, t);
    let mut level = 0usize;
    let mut best = u32::MAX;
    for (l, lv) in levels.iter().enumerate() {
        if lv.error * px_per_unit <= pe && lv.triangles < best {
            best = lv.triangles;
            level = l;
        }
    }
    let (scale, widen, across) = thin(kind, levels.get(level).map_or(1.0, |l| l.widen), px_per_unit, rank, frame, t);
    Decision { level: level as u32, scale, widen, across }
}

/// The pixel error a piece's level is chosen under (bark's scaled by `solid_error_scale`).
pub fn pixel_error_of(kind: &PieceKind, t: &Tuning) -> f32 {
    if kind.solid {
        t.pixel_error * t.solid_error_scale
    } else {
        t.pixel_error
    }
}

/// The thinning half of [`decide`], after the level is chosen (`level_widen` its own tube
/// widening): (scale, widen, across). The GPU twin is `mp_thin`.
pub fn thin(kind: &PieceKind, level_widen: f32, px_per_unit: f32, rank: u32, frame: Option<u32>, t: &Tuning) -> (f32, f32, bool) {
    let (mut scale, mut widen, mut across) = (1.0f32, level_widen, false);
    let diameter_px = 2.0 * kind.radius * px_per_unit;
    if t.min_part_px > 0.0 && kind.foliage {
        let density = density_for(diameter_px, kind.plant.part_px(t), t.max_boost);
        // A needle keeps its length: all of the area goes into its width.
        across = kind.needle && density < 1.0;
        let grown = if across { 1.0 / density } else { survivor_scale(density) };
        let grown = if kind.plant.exponents[0] != 1.0 { grown.powf(kind.plant.exponents[0]) } else { grown };
        scale = if survives_at(rank, density, frame) { grown } else { 0.0 };
    }
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        // Widened by the level's own factor first: that is the width the tube is drawn at.
        let width_px = 2.0 * kind.tube_radius * widen * px_per_unit;
        let density = (width_px / t.min_twig_px).clamp(1.0 / kind.plant.twig_cap(t).max(1.0), 1.0);
        if survives_at(rank, density, frame) {
            widen = if kind.plant.exponents[1] != 1.0 { widen * (1.0 / density).powf(kind.plant.exponents[1]) } else { widen / density };
        } else {
            scale = 0.0;
        }
    }
    (scale, widen, across)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rotated by frame, every piece is drawn in its density's share of the frames, and at any
    /// one frame the survivors of a lower density are a subset of a higher one's.
    /// At exponents 1 the thinning is the rule before exponents existed, bit for bit (the rule as it
    /// was, copied here).
    #[test]
    fn exponents_of_one_change_nothing() {
        fn before(kind: &PieceKind, level_widen: f32, px: f32, rank: u32, frame: Option<u32>, t: &Tuning) -> (f32, f32, bool) {
            let (mut scale, mut widen, mut across) = (1.0f32, level_widen, false);
            let diameter_px = 2.0 * kind.radius * px;
            if t.min_part_px > 0.0 && kind.foliage {
                let density = density_for(diameter_px, t.min_part_px, t.max_boost);
                across = kind.needle && density < 1.0;
                let grown = if across { 1.0 / density } else { survivor_scale(density) };
                scale = if survives_at(rank, density, frame) { grown } else { 0.0 };
            }
            if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
                let width_px = 2.0 * kind.tube_radius * widen * px;
                let density = (width_px / t.min_twig_px).clamp(1.0 / t.max_twig_widen.max(1.0), 1.0);
                if survives_at(rank, density, frame) {
                    widen /= density;
                } else {
                    scale = 0.0;
                }
            }
            (scale, widen, across)
        }
        let mut x = 12345u64;
        let mut unit = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 40) as f32 / (1u64 << 24) as f32
        };
        let t = Tuning::DEFAULT;
        for i in 0..20_000u32 {
            let k = i % 4;
            let kind = PieceKind { radius: 0.01 + unit(), tube_radius: if k == 0 { 0.001 + unit() * 0.03 } else { 0.0 }, needle: k == 1, solid: k == 0 || k == 3, foliage: k == 1 || k == 2, plant: PlantTuning::NONE };
            let (lw, px, frame) = (1.0 + unit(), unit() * unit() * 400.0, Some(i % 7));
            let (a, b) = (thin(&kind, lw, px, rank_of(i), frame, &t), before(&kind, lw, px, rank_of(i), frame, &t));
            assert_eq!((a.0.to_bits(), a.1.to_bits(), a.2), (b.0.to_bits(), b.1.to_bits(), b.2), "{kind:?} {px}");
        }
    }

    /// Every value a cook writes packs into the word and back exactly; NONE is 0; a word no cook
    /// writes is refused.
    #[test]
    fn plant_tuning_packs_exactly() {
        assert_eq!(PlantTuning::NONE.word(), 0);
        for i in 0..=256 {
            let e = quantize_exponent(EXPONENT_RANGE.0 + i as f32 * EXPONENT_STEP);
            for (k, &cap) in [0.0].iter().chain(&TWIG_CAPS).enumerate() {
                let part = [0.0, 2.0, 1.75, 1.5, 1.25][(i as usize + k) % 5];
                let p = PlantTuning { exponents: [e, quantize_exponent(2.0 - e)], twig_cap: cap, part_px: part };
                assert!(p.is_valid(), "{p:?}");
                assert_eq!(PlantTuning::from_word(p.word()), Some(p));
            }
        }
        assert_eq!(quantize_exponent(0.9), 0.8984375);
        assert!(!PlantTuning { exponents: [0.9, 1.0], ..PlantTuning::NONE }.is_valid());
        assert!(!PlantTuning { twig_cap: 5.0, ..PlantTuning::NONE }.is_valid());
        assert_eq!(PlantTuning::from_word(5 << 20), None);
        assert_eq!(PlantTuning::from_word(1 << 23), None);
    }

    #[test]
    fn temporal_thinning_draws_every_piece_its_share() {
        let (d, frames) = (0.25f32, 64u32);
        for i in 0..2000u32 {
            let n = (0..frames).filter(|&f| survives_at(rank_of(i), d, Some(f))).count() as f32;
            assert!((n / frames as f32 - d).abs() <= 2.0 / frames as f32, "{i}: {n}");
            for f in 0..4 {
                assert!(!survives_at(rank_of(i), 0.1, Some(f)) || survives_at(rank_of(i), 0.3, Some(f)));
            }
        }
    }
}
