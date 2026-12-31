//! Which sets of a level that streams want their mesh.
//!
//! ```text
//! the game, every tick   LEVEL            the level's streaming sizes, held by the session
//! InstancedMeshHost      follow_distance  a group (one mesh and materials) wants its mesh while a
//!                                         cell of one of its sets is wanted; records stay loaded
//! ```
//!
//! A cell is wanted within the level's load range (twice as far for each doubling of the cell
//! size its largest piece needs), and while that piece is at least a pixel across and within the
//! set's `draw_distance`. In doubt it is wanted. A level that does not stream, and the editor,
//! want everything.
//!
//! Nothing is walked until a source has moved a sixteenth of a cell, or a set, the level or the
//! view changed.

use std::sync::{Arc, Mutex, PoisonError, Weak};

use engine_backend::scene::level_streaming::StreamingSettings;
use engine_backend::scene::level_streaming::sources::{StreamingSource, streaming_sources};
use glam::{DMat3, DVec3, Vec3};
use pulsar_scenedb::World;
use pulsar_world_registry::{SessionScope, System, SystemContext};

use super::*;

/// A mesh comes back when a source is within this times the distance it is wanted at, and is
/// released past [`RELEASE`] times it: in between nothing changes.
const RETURN: f64 = 1.25;
const RELEASE: f64 = 1.5;
/// A moving source also wants what it may reach in this many seconds, at most the load range:
/// a mesh takes seconds to load.
const LEAD: f64 = 4.0;
/// Released meshes asked for again in one frame, the nearest first.
const MESHES_A_FRAME: usize = 8;

/// Tells the renderer's sets how the level of a running game streams.
pub const LEVEL: System = System::new("pulsar.meshes.instance_streaming", follow_level);

/// The level's sizes, on the world. It is gone with the session that holds them, so a world that
/// outlives a game (Play in the editor) is not taken for one that streams.
#[derive(Default)]
struct InLevel(Mutex<Weak<StreamingSettings>>);

/// The session's hold on them.
struct Held(Arc<StreamingSettings>);

fn follow_level(ctx: &mut SystemContext<'_>) {
    publish(ctx.world, ctx.runtime.scope_mut());
}

fn publish(world: &World, scope: &mut SessionScope) {
    let Some(now) = StreamingSettings::known_for(scope.settings()) else {
        scope.remove_resource::<Held>();
        return;
    };
    let held = scope.get_or_insert_with(|| Held(Arc::new(now)));
    if *held.0 != now {
        held.0 = Arc::new(now);
    }
    let level = world.extension::<InLevel>();
    *level.0.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(&held.0);
}

fn level_of(world: &World) -> Option<StreamingSettings> {
    let level = world.extension::<InLevel>();
    let held = level.0.lock().unwrap_or_else(PoisonError::into_inner);
    held.upgrade().map(|settings| *settings)
}

/// How far the mesh of a file reaches from its origin, read on a worker.
enum Radius {
    Reading(mpsc::Receiver<Option<f32>>),
    Read(Option<f32>),
}

/// What the sets were last judged by.
#[derive(Default)]
pub(super) struct Distance {
    /// The sets changed, or meshes still wait to be asked for.
    stale: bool,
    level: Option<StreamingSettings>,
    /// Pixels across that a sphere of 1 m radius is at 1 m; `None` before a camera.
    pixels: Option<f32>,
    sources: Vec<StreamingSource>,
    radii: HashMap<String, Radius>,
    /// How many of them are still being read.
    reading: usize,
    /// How often the sets were judged.
    #[cfg(test)]
    judged: u32,
}

#[derive(Clone, Copy)]
enum Verdict {
    /// How near the source that wants it is, in metres.
    Wanted(f64),
    Out,
    /// Its records or its mesh's size are still being read: it stays as it is.
    Unknown,
}

impl Distance {
    /// Whether anything moved far enough, or changed, since the sets were judged.
    fn looks_again(
        &mut self,
        world: &World,
        pixels: Option<f32>,
        changed: bool,
        level: Option<StreamingSettings>,
    ) -> bool {
        let waiting = (self.reading > 0).then_some(&mut self.radii);
        for radius in waiting.into_iter().flat_map(HashMap::values_mut) {
            if let Radius::Reading(rx) = radius {
                match rx.try_recv() {
                    Err(mpsc::TryRecvError::Empty) => {}
                    read => {
                        *radius = Radius::Read(read.ok().flatten());
                        self.reading -= 1;
                        self.stale = true;
                    }
                }
            }
        }
        let mut again = std::mem::take(&mut self.stale) || changed || level != self.level;
        // Meshes may be imported again between games: their sizes are read anew.
        if level.is_none() && self.level.is_some() {
            self.radii.clear();
            self.reading = 0;
        }
        self.level = level;
        // A level that does not stream is judged when its sets change, nothing else.
        let Some(level) = level else {
            return again;
        };
        let sources = streaming_sources(world);
        let step = level.cell_size / 16.0;
        let moved = |(now, was): (&StreamingSource, &StreamingSource)| {
            let apart = DVec3::from(now.position).distance(DVec3::from(was.position));
            let sped = (lead(now, level) - lead(was, level)).abs();
            apart > step || sped > step || now.range_scale != was.range_scale
        };
        let zoomed = match (pixels, self.pixels) {
            (Some(now), Some(was)) => (now / was - 1.0).abs() > 0.05,
            (now, was) => now != was,
        };
        again |= zoomed
            || sources.len() != self.sources.len()
            || sources.iter().zip(&self.sources).any(moved);
        if again {
            self.sources = sources.to_vec();
            self.pixels = pixels;
        }
        again
    }

    fn radius(&mut self, mesh: &str) -> Option<Option<f32>> {
        if !self.radii.contains_key(mesh) {
            let (tx, rx) = mpsc::channel();
            let asset = mesh.to_owned();
            helio_tasks::submit(
                helio_tasks::JobSpec::new(format!(
                    "Read a mesh's size: {}",
                    file_name(std::path::Path::new(mesh))
                ))
                .owner("meshes"),
                move |_| {
                    let _ = tx.send(crate::streaming::file_radius(&asset));
                },
            );
            self.radii.insert(mesh.to_owned(), Radius::Reading(rx));
            self.reading += 1;
        }
        match self.radii.get(mesh) {
            Some(Radius::Read(radius)) => Some(*radius),
            _ => None,
        }
    }

    /// Whether a cell of `set` is wanted, `reach` times as far out as its mesh comes back.
    fn judge(&mut self, world: &World, set: &Set, reach: f64, nearest: bool) -> Verdict {
        let (Some(level), Some(pixels)) = (self.level, self.pixels) else {
            return Verdict::Wanted(0.0);
        };
        // Content shown from somewhere else is not where it stands.
        if pulsar_scene_model::frames::space_of(world, set.owner) != 0
            || world
                .get::<pulsar_scene_model::partitions::ContentSpace>(set.owner)
                .is_some()
        {
            return Verdict::Wanted(0.0);
        }
        let placements = match &set.state {
            // It is not drawn, and says why: left as it was before sets streamed.
            Loading::Failed(_) => return Verdict::Wanted(0.0),
            Loading::Placed {
                placements,
                cells_held,
                ..
            } if *cells_held as usize == placements.cells().len() => placements,
            _ => return Verdict::Unknown,
        };
        let radius = match self.radius(set.authored.mesh_asset.as_str().trim()) {
            None => return Verdict::Unknown,
            Some(None) => return Verdict::Wanted(0.0),
            Some(Some(radius)) => f64::from(radius),
        };
        let [x, y, z] = set.object.map(|row| Vec3::from_slice(&row).as_dvec3());
        let linear = DMat3::from_cols(x, y, z).transpose();
        let offset = DVec3::new(
            f64::from(set.object[0][3]),
            f64::from(set.object[1][3]),
            f64::from(set.object[2][3]),
        );
        let stretch = linear
            .x_axis
            .length()
            .max(linear.y_axis.length())
            .max(linear.z_axis.length());
        let spread = DMat3::from_cols(
            linear.x_axis.abs(),
            linear.y_axis.abs(),
            linear.z_axis.abs(),
        );
        let draw = f64::from(set.authored.fade().1);
        let reaches = placements
            .reach
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let mut found: Option<f64> = None;
        for (cell, held) in placements.cells().iter().zip(reaches.iter()) {
            let held = Vec3::from(*held).as_dvec3();
            // The largest piece the cell may hold.
            let size = radius * held.length() * stretch;
            let doublings = (2.0 * size / level.cell_size)
                .max(1.0)
                .log2()
                .ceil()
                .min(20.0);
            let range = level.load_range * doublings.exp2();
            // A pixel across from here on.
            let mut seen = size * f64::from(pixels);
            if draw > 0.0 {
                seen = seen.min(draw);
            }
            let (min, max) = (
                Vec3::from(cell.min).as_dvec3(),
                Vec3::from(cell.max).as_dvec3(),
            );
            let middle = linear * ((min + max) * 0.5) + offset;
            let half = spread * ((max - min) * 0.5 + held * radius);
            for source in &self.sources {
                let away = ((DVec3::from(source.position) - middle).abs() - half).max(DVec3::ZERO);
                let distance = away.length();
                let wanted = (range * f64::from(source.range_scale.clamp(0.1, 4.0))).max(seen);
                if distance <= wanted * reach + lead(source, level) {
                    found = Some(found.map_or(distance, |held| held.min(distance)));
                }
            }
            if !nearest && found.is_some() {
                break;
            }
        }
        found.map_or(Verdict::Out, Verdict::Wanted)
    }
}

/// How far ahead of a moving source things are wanted.
fn lead(source: &StreamingSource, level: StreamingSettings) -> f64 {
    (DVec3::from(source.velocity).length() * LEAD).min(level.load_range)
}

impl InstancedMeshHost {
    /// Whether a set's object moved a sixteenth of a cell, or turned, since it was judged.
    fn has_drifted(&self, level: StreamingSettings) -> bool {
        let step = (level.cell_size / 16.0) as f32;
        self.sets.values().any(|set| {
            (0..3).any(|row| {
                let (now, was) = (set.object[row], set.judged[row]);
                (now[3] - was[3]).abs() > step || (0..3).any(|k| (now[k] - was[k]).abs() > 0.01)
            })
        })
    }

    /// Withdraws the mesh of the groups no source wants and asks again for those one does.
    /// `changed`: the sets or their records changed since the last frame. True when a set's
    /// mesh was withdrawn or asked for.
    pub(super) fn follow_distance(
        &mut self,
        world: &World,
        pixels: Option<f32>,
        changed: bool,
        writes: &mut Vec<(Entity, Write)>,
    ) -> bool {
        let level = level_of(world);
        let changed = changed || level.is_some_and(|level| self.has_drifted(level));
        let mut distance = std::mem::take(&mut self.distance);
        if !distance.looks_again(world, pixels, changed, level) {
            self.distance = distance;
            return false;
        }
        #[cfg(test)]
        {
            distance.judged += 1;
        }
        for set in self.sets.values_mut() {
            set.judged = set.object;
        }
        let mut groups: HashMap<u128, Vec<Entity>> = HashMap::new();
        for (entity, set) in &self.sets {
            groups.entry(set.want.key()).or_default().push(*entity);
        }
        let mut returning: Vec<(f64, Vec<Entity>)> = Vec::new();
        let mut released = Vec::new();
        for sets in groups.into_values() {
            let out = |entity: &Entity| self.sets[entity].released;
            let held = !sets.iter().all(out);
            let reach = if held { RELEASE } else { RETURN };
            let (mut wanted, mut unknown) = (None::<f64>, false);
            for entity in &sets {
                match distance.judge(world, &self.sets[entity], reach, !held) {
                    Verdict::Wanted(at) => wanted = Some(wanted.map_or(at, |held| held.min(at))),
                    Verdict::Unknown => unknown = true,
                    Verdict::Out => {}
                }
                // One is enough to keep a mesh that is there.
                if held && wanted.is_some() {
                    break;
                }
            }
            match wanted {
                // A set that joins a group that is held takes its mesh at once.
                Some(_) if held => {
                    released.extend(sets.into_iter().filter(out).map(|e| (e, false)))
                }
                Some(at) => returning.push((at, sets)),
                None if held && !unknown => {
                    released.extend(sets.into_iter().filter(|e| !out(e)).map(|e| (e, true)));
                }
                None => {}
            }
        }
        returning.sort_by(|a, b| a.0.total_cmp(&b.0));
        // A level that does not stream asks for all at once, as its sets come.
        let most = level.map_or(usize::MAX, |_| MESHES_A_FRAME);
        distance.stale = returning.len() > most;
        released.extend(
            returning
                .into_iter()
                .take(most)
                .flat_map(|(_, sets)| sets.into_iter().map(|e| (e, false))),
        );
        let flipped = !released.is_empty();
        for (entity, out) in released {
            let Some(set) = self.sets.get_mut(&entity) else {
                continue;
            };
            set.released = out;
            writes.push((
                entity,
                if out {
                    Write::Release
                } else {
                    // A new one: what an old one was told may be of a mesh that has gone.
                    set.want = want_of(&set.authored);
                    Write::Want(set.want.clone())
                },
            ));
        }
        self.distance = distance;
        flipped
    }
}

#[cfg(test)]
mod tests;
