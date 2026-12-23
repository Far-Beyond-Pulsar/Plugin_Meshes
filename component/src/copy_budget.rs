//! How far a virtual-geometry mesh's simple copy (its fallback, what shadows and rays see:
//! `crate::virtual_geometry_host`) may be off its real shape.
//!
//! Two bounds hold together: a share of the mesh's radius, which fits small meshes, and a length in
//! the world, which fits large ones (1 % of a 500 m terrain tile is more than its hills are high, so
//! its dips lay in the shadow of its own copy). The length is one number for the whole scene. When
//! the copies together would take more than their budget it is doubled until they fit, so every large
//! mesh gives up the same visible accuracy, in whatever order they load, and none becomes coarser
//! than its share of the radius says. What is left of the error the ray tracer knows
//! (`helio_mesh_api::RayInstance::copy_error`).

use helio_vg_stream::CutCosts;

/// Doublings of the length limit, at most: from 2 cm to 5 m, past which the share of the radius rules.
const MOST_DOUBLINGS: i32 = 8;

/// Part of the budget a finer limit must leave free before it is taken again, so a scene at the edge
/// of its budget does not cut its copies back and forth.
const SLACK: f64 = 0.1;

/// The project's bounds on copies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopySettings {
    /// A fraction of a mesh's bounding radius.
    pub relative_error: f32,
    /// Metres in the world.
    pub largest_error: f32,
    /// Bytes of vertices and indices all copies may take together.
    pub budget_bytes: u64,
}

/// What one mesh's copy costs by its error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyCost {
    /// The error its share of the radius allows, in the mesh's units.
    relative: f32,
    /// The mesh asset sets its own error: the length limit does not apply.
    own_error: bool,
    /// The largest scale it is placed at.
    scale: f32,
    costs: CutCosts,
    bytes_per_triangle: f32,
}

impl CopyCost {
    pub fn new(
        relative_error: f32,
        own_error: bool,
        scale: f32,
        costs: CutCosts,
        bytes: u64,
        triangles: usize,
    ) -> Self {
        Self {
            relative: relative_error * costs.radius,
            own_error,
            scale: scale.max(f32::MIN_POSITIVE),
            costs,
            bytes_per_triangle: bytes as f32 / triangles.max(1) as f32,
        }
    }

    /// The same mesh placed at `scale`.
    pub fn placed_at(self, scale: f32) -> Self {
        Self {
            scale: scale.max(f32::MIN_POSITIVE),
            ..self
        }
    }

    /// The mesh's costs this was made of.
    pub fn costs(&self) -> CutCosts {
        self.costs
    }

    /// The error of the copy, in the mesh's units, under a limit of `limit` metres.
    pub fn error_at(&self, limit: f32) -> f32 {
        if self.own_error {
            self.relative
        } else {
            self.relative.min(limit / self.scale)
        }
    }

    fn bytes_at(&self, limit: f32) -> f64 {
        f64::from(self.costs.triangles_at(self.error_at(limit)))
            * f64::from(self.bytes_per_triangle)
    }
}

/// The length limit in force: `settings`' own, doubled until the copies fit their budget. `current`
/// is the one in force before.
pub fn limit_within_budget(copies: &[CopyCost], settings: &CopySettings, current: f32) -> f32 {
    let step = |doublings: i32| settings.largest_error * 2f32.powi(doublings);
    let bytes = |limit: f32| copies.iter().map(|copy| copy.bytes_at(limit)).sum::<f64>();
    let budget = settings.budget_bytes as f64;
    (0..MOST_DOUBLINGS)
        .map(step)
        .find(|&limit| {
            let allowed = if limit < current {
                budget * (1.0 - SLACK)
            } else {
                budget
            };
            bytes(limit) <= allowed
        })
        .unwrap_or_else(|| step(MOST_DOUBLINGS))
}

/// `scale` rounded up to a power of two, so scaling an object by hand does not cut its copy at every
/// step of the way.
pub fn scale_step(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        2f32.powf(scale.log2().ceil())
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_vg_build::{BuildOptions, MeshInput, build_vgeo};
    use helio_vg_stream::{ProxyBuild, ProxyOptions, VgeoBytes, build_proxy};

    /// `size` metres of ground at 1 m, rolling hills of `height` metres every 20 m.
    fn hills(size: usize, height: f32) -> VgeoBytes {
        let row = size + 1;
        let mut positions = Vec::new();
        for z in 0..row {
            for x in 0..row {
                let wave = |v: usize| (v as f32 * std::f32::consts::TAU / 20.0).sin();
                positions.push([x as f32, 0.5 * height * wave(x) * wave(z), z as f32]);
            }
        }
        let mut indices = Vec::new();
        for z in 0..size {
            for x in 0..size {
                let a = (z * row + x) as u32;
                let b = a + row as u32;
                indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        let input = MeshInput {
            positions: &positions,
            attributes: &[],
            attribute_stride: 0,
            indices: &indices,
            tri_material: &[],
        };
        VgeoBytes::new(build_vgeo(&input, &BuildOptions::default()).expect("build"))
            .expect("a vgeo")
    }

    fn cut(source: &VgeoBytes, options: ProxyOptions) -> ProxyBuild {
        let options = ProxyOptions {
            vertices: helio_vg_stream::ProxyVertexData::Positions,
            ..options
        };
        build_proxy(source, &options, None).expect("a cut")
    }

    fn cost(build: &ProxyBuild, relative: f32, own_error: bool, scale: f32) -> CopyCost {
        let lod = &build.lods[0];
        let bytes = (lod.positions.len() * 32 + lod.indices.len() * 4) as u64;
        CopyCost::new(
            relative,
            own_error,
            scale,
            build.costs,
            bytes,
            lod.triangle_count(),
        )
    }

    const SETTINGS: CopySettings = CopySettings {
        relative_error: 0.01,
        largest_error: 0.02,
        budget_bytes: 256 << 20,
    };

    /// A share of the radius flattens the hills of a large tile; the length limit keeps them.
    #[test]
    fn a_large_tile_keeps_its_hills() {
        let source = hills(256, 0.4);
        let coarse = cut(&source, ProxyOptions::fallback(0.01));
        assert!(
            coarse.lods[0].surface_error > 0.1,
            "off by {}",
            coarse.lods[0].surface_error
        );
        let limited = cut(&source, ProxyOptions::fallback(0.01).at_most(0.02));
        let lod = &limited.lods[0];
        assert!(lod.surface_error <= 0.02, "off by {}", lod.surface_error);
        assert!(lod.triangle_count() > coarse.lods[0].triangle_count());
        let height = lod.positions.iter().map(|p| p[1]).fold(0.0, f32::max);
        assert!(
            (height - 0.2).abs() < 0.03,
            "hills {height} m over the middle"
        );
    }

    /// Flat ground costs nothing whatever its size, and has no error left.
    #[test]
    fn flat_ground_stays_cheap() {
        let source = hills(256, 0.0);
        let build = cut(&source, ProxyOptions::fallback(0.01).at_most(0.02));
        assert!(
            build.lods[0].surface_error < 1e-3,
            "off by {}",
            build.lods[0].surface_error
        );
        assert!(build.lods[0].triangle_count() * 8 < build.source_triangles as usize);
    }

    /// The counted costs are those of the cut, or of one less than twice as fine.
    #[test]
    fn costs_foresee_the_cuts() {
        let source = hills(256, 0.4);
        let build = cut(&source, ProxyOptions::fallback(0.01));
        let mut last = u32::MAX;
        for error in [0.01f32, 0.02, 0.05, 0.2] {
            let real = cut(&source, ProxyOptions::fallback(1.0).at_most(error)).lods[0]
                .triangle_count() as u32;
            let finer = cut(&source, ProxyOptions::fallback(1.0).at_most(error * 0.5)).lods[0]
                .triangle_count() as u32;
            let foreseen = build.costs.triangles_at(error);
            assert!(
                (real..=finer).contains(&foreseen),
                "{foreseen} at {error}: {real} to {finer}"
            );
            assert!(foreseen <= last);
            last = foreseen;
        }
    }

    /// Over the budget the limit doubles until the copies fit, never past what the share of the
    /// radius allows, and comes back only with room to spare.
    #[test]
    fn the_limit_gives_way_to_the_budget() {
        let build = cut(&hills(256, 0.4), ProxyOptions::fallback(0.01).at_most(0.02));
        let copies = [cost(&build, 0.01, false, 1.0); 4];
        assert_eq!(
            limit_within_budget(&copies, &SETTINGS, 0.02),
            0.02,
            "within its budget"
        );
        let all = |limit: f32| copies.iter().map(|c| c.bytes_at(limit)).sum::<f64>();
        let tight = CopySettings {
            budget_bytes: all(0.02) as u64 - 1,
            ..SETTINGS
        };
        let limit = limit_within_budget(&copies, &tight, 0.02);
        assert!(limit > 0.02 && all(limit) <= tight.budget_bytes as f64);
        let just = CopySettings {
            budget_bytes: (all(0.02) * 1.05) as u64,
            ..SETTINGS
        };
        assert_eq!(
            limit_within_budget(&copies, &just, limit),
            limit,
            "no room to spare"
        );
        assert_eq!(limit_within_budget(&copies, &just, 0.02), 0.02);
        let none = CopySettings {
            budget_bytes: 0,
            ..SETTINGS
        };
        let widest = limit_within_budget(&copies, &none, 0.02);
        assert_eq!(
            copies[0].error_at(widest),
            0.01 * build.radius,
            "as coarse as its share, no more"
        );
    }

    /// The limit is in the world: a mesh placed ten times as large is cut ten times as fine. An
    /// error set on the asset stands.
    #[test]
    fn the_limit_is_measured_where_the_mesh_is_placed() {
        let build = cut(&hills(64, 0.4), ProxyOptions::fallback(0.01));
        assert_eq!(cost(&build, 0.01, false, 10.0).error_at(0.02), 0.002);
        assert_eq!(
            cost(&build, 0.01, false, 0.01).error_at(0.02),
            0.01 * build.radius
        );
        assert_eq!(
            cost(&build, 0.05, true, 1.0).error_at(0.02),
            0.05 * build.radius
        );
        assert_eq!(
            [0.9, 1.0, 1.1, 300.0].map(scale_step),
            [1.0, 1.0, 2.0, 512.0]
        );
        assert_eq!([0.0, f32::NAN].map(scale_step), [1.0, 1.0]);
    }
}
