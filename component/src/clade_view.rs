//! How a scene shows its Clades apart from the project's settings: what an editor's private scene of one
//! plant asks for (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`). It is scene data, a component of that scene alone, never a
//! setting: no file and no other scene of the session sees it, a write wakes the scene's renderer like any
//! other, and it ends with the scene.

use helio_clade_format::thinning::Tuning;
use pulsar_scenedb::World;

/// On any one entity of the scene; without it the project's settings stand alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CladeView {
    /// Draw only the placements of this prototype.
    pub only: Option<u32>,
    /// The prototype the highlight debug mode leaves lit
    /// (`helio_vg_format::debug_view::PLANT_HIGHLIGHT_MODE`), of the first plant laid out.
    pub highlight: Option<u32>,
    /// Multiplies every pixel size the levels and the thinning are decided by. A plant `c` metres from the
    /// camera drawn with `d / c` takes the levels and the thinning it has at `d` metres.
    pub coarser: f32,
}

impl Default for CladeView {
    fn default() -> Self {
        Self {
            only: None,
            highlight: None,
            coarser: 1.0,
        }
    }
}

impl CladeView {
    /// The view `world` holds, or the default.
    pub fn of(world: &World) -> Self {
        world
            .query::<&Self>()
            .next()
            .map_or_else(Self::default, |(_, view)| *view)
    }

    /// Makes this the view of `world`. Writes nothing when it is already.
    pub fn show(self, world: &mut World) {
        let held = world
            .query::<&Self>()
            .next()
            .map(|(entity, view)| (entity, *view));
        match held {
            Some((_, view)) if view == self => {}
            Some((entity, _)) => {
                world.insert(entity, self);
            }
            None => {
                let entity = world.spawn();
                world.insert(entity, self);
            }
        }
    }

    /// `tuning` with its pixel sizes multiplied. The enlargement caps are ratios, so they stay.
    pub fn tuning(&self, tuning: Tuning) -> Tuning {
        let by = if self.coarser.is_finite() {
            self.coarser.max(0.0)
        } else {
            1.0
        };
        Tuning {
            pixel_error: tuning.pixel_error * by,
            min_part_px: tuning.min_part_px * by,
            min_twig_px: tuning.min_twig_px * by,
            max_twig_len_px: tuning.max_twig_len_px * by,
            ..tuning
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_format::thinning::{PieceKind, PieceLevel, PlantTuning, decide};

    #[test]
    fn a_scene_holds_one_view_and_an_unchanged_one_writes_nothing() {
        // As every scene has: without a tracker the revision is always 0.
        let mut world = World::new_with_change_tracker(pulsar_scenedb::SharedChangeTracker::new());
        assert_eq!(CladeView::of(&world), CladeView::default());
        let view = CladeView {
            only: Some(2),
            ..Default::default()
        };
        view.show(&mut world);
        let revision = world.revision();
        assert_ne!(revision, 0, "the first view wakes the renderer");
        view.show(&mut world);
        assert_eq!((CladeView::of(&world), world.revision()), (view, revision));
        CladeView::default().show(&mut world);
        assert_eq!(world.query::<&CladeView>().count(), 1);
        assert_ne!(world.revision(), revision, "a change wakes the renderer");
    }

    /// The one claim of `coarser`: near the camera, scaled, every decision is the far one's.
    #[test]
    fn a_near_plant_is_decided_as_it_is_from_far() {
        let levels =
            [(9000, 0.0), (2000, 0.002), (400, 0.01), (90, 0.06)].map(|(triangles, error)| {
                PieceLevel {
                    triangles,
                    error,
                    widen: 1.0,
                }
            });
        let kinds = [
            PieceKind {
                radius: 0.04,
                tube_radius: 0.0,
                foliage: true,
                solid: false,
                needle: false,
                plant: PlantTuning::NONE,
            },
            PieceKind {
                radius: 0.3,
                tube_radius: 0.004,
                foliage: false,
                solid: true,
                needle: false,
                plant: PlantTuning::NONE,
            },
        ];
        let px_at = |metres: f32| 1200.0 / metres;
        let mut differs = false;
        for kind in &kinds {
            for rank in (0..64u32).map(|i| i.wrapping_mul(0x9e37_79b9)) {
                for far in [10.0f32, 25.0, 60.0, 150.0] {
                    let near = 16.0;
                    let tuning = CladeView {
                        coarser: far / near,
                        ..Default::default()
                    }
                    .tuning(Tuning::DEFAULT);
                    let want = decide(&levels, kind, px_at(far), rank, None, &Tuning::DEFAULT);
                    let shown = decide(&levels, kind, px_at(near), rank, None, &tuning);
                    assert_eq!(
                        (shown.level, shown.scale > 0.0),
                        (want.level, want.scale > 0.0),
                        "{far} m, rank {rank}"
                    );
                    assert!(
                        (shown.scale - want.scale).abs() < 1e-3
                            && (shown.widen - want.widen).abs() < 1e-3
                    );
                    differs |= want.level
                        != decide(&levels, kind, px_at(near), rank, None, &Tuning::DEFAULT).level;
                }
            }
        }
        assert!(differs, "the distances do change what is drawn");
    }
}
