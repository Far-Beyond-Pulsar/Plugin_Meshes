//! What a renderer's impostor passes share with whoever loads their atlases
//! (the meshes' impostor host): the atlases they draw, and the chunks of an
//! atlas bake they trace ([`crate::bake`]).

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use helio_impostor_format::ImpostorDesc;

use crate::bake::{BakeAnswer, BakeBatch};
use crate::{AtlasGpu, AtlasTexels, ImpostorSettings};

/// Atlas slots a renderer holds.
pub const MAX_SLOTS: u32 = helio_mesh_api::IMPOSTOR_MAX_SLOTS;

/// What a host gives a renderer to draw an atlas from: which load or bake it
/// is, its shape, and the texels until a renderer has them on its device.
#[derive(Clone)]
pub struct AtlasSource {
    /// Which load or bake of its content this is; the same mesh baked again
    /// (its materials changed) has another.
    pub version: u64,
    pub desc: ImpostorDesc,
    /// Texel bytes.
    pub bytes: u64,
    /// The texels, `None` once they are not held any more: the renderer
    /// then draws what is on its device already, or asks for a reload
    /// ([`ImpostorRuntime::take_starved`]).
    pub data: Option<Arc<AtlasTexels>>,
}

impl AtlasSource {
    pub fn new(version: u64, texels: Arc<AtlasTexels>) -> Self {
        Self {
            version,
            desc: texels.desc,
            bytes: texels.bytes(),
            data: Some(texels),
        }
    }
}

/// A slot as a pass sees it ([`ImpostorRuntime::slots`]).
#[derive(Clone)]
pub struct SlotView {
    pub content: u128,
    pub source: AtlasSource,
    /// This renderer's textures, once a pass has made or found them.
    pub gpu: Option<Arc<AtlasGpu>>,
    /// The [`AtlasSource::version`] `gpu` is of: behind `source`'s while a
    /// replacement comes up.
    pub gpu_version: u64,
}

struct Slot {
    content: u128,
    source: AtlasSource,
    gpu: Option<Arc<AtlasGpu>>,
    gpu_version: u64,
    /// Every texel is on the device: the atlas may be drawn.
    resident: bool,
}

#[derive(Default)]
struct State {
    /// By slot; a freed slot is `None` until reused.
    slots: Vec<Option<Slot>>,
    /// Contents whose texels were gone when a renderer needed them.
    starved: Vec<u128>,
    /// Texel bytes a frame may upload; 0: all at once.
    upload_budget: u64,
    by_content: HashMap<u128, u32>,
    /// What each content is called, for the memory tools.
    names: HashMap<u128, Arc<str>>,
    /// Moves on every change of the slots.
    revision: u64,
    drawn_leaf_normals: Option<bool>,
    cast_shadows: Option<bool>,
    count_pixels: bool,
    traced_shadows: bool,
    traced_in_captures: bool,
    /// The coarse sun map's side (texels) and reach (m); `None`: no map.
    fog_shadows: Option<(u32, f32)>,
    traced_rate: u32,
    /// The first sun cascade the traced casters leave.
    traced_first_cascade: u32,
    /// A traced grid cell's side (m); 0 until the settings apply.
    traced_cell_metres: f32,
    /// Whether the host asks what the views sample ([`crate::demand`]).
    demand_wanted: bool,
    /// The widest each content was drawn, in pixels, since the host last
    /// took it.
    demand: HashMap<u128, u32>,
    /// Bake batches in a submission; 0: [`crate::bake::BATCHES_PER_SUBMISSION`].
    bake_batches: u32,
    /// Batches to trace, oldest first.
    batches: VecDeque<Queued>,
    /// Bakes in progress ([`ImpostorRuntime::bake_session`]).
    sessions: u32,
    /// The host has atlases being read or prepared.
    host_pending: bool,
}

/// A batch's answer, or why it will never have one.
pub type BakeReply = Result<BakeAnswer, String>;

/// A batch waiting to be answered. Dropped unanswered, its receiver is told
/// by disconnecting.
pub(crate) struct Queued {
    pub(crate) batch: Arc<BakeBatch>,
    reply: mpsc::Sender<BakeReply>,
}

impl Queued {
    pub(crate) fn answer(self, reply: BakeReply) {
        // The bake may have been given up.
        let _ = self.reply.send(reply);
    }
}

/// A bake in progress: while one is held, the renderer keeps drawing frames
/// and the bake pass keeps its buffers.
pub struct BakeSession(ImpostorRuntime);

impl Drop for BakeSession {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.sessions = state.sessions.saturating_sub(1);
    }
}

/// A handle to a renderer's atlases; clones share them.
#[derive(Clone, Default)]
pub struct ImpostorRuntime(Arc<Mutex<State>>);

impl ImpostorRuntime {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Draw `source` for the mesh content `content`, replacing what that
    /// content had. `None` when every slot is taken.
    pub fn insert(&self, content: u128, source: AtlasSource) -> Option<u32> {
        let mut state = self.state();
        let slot = match state.by_content.get(&content) {
            Some(slot) => *slot,
            None => match state.slots.iter().position(Option::is_none) {
                Some(free) => free as u32,
                None if (state.slots.len() as u32) < MAX_SLOTS => {
                    state.slots.push(None);
                    state.slots.len() as u32 - 1
                }
                None => return None,
            },
        };
        // The same load again keeps what is on the device.
        let kept = state.slots[slot as usize]
            .take()
            .filter(|old| old.source.version == source.version);
        let (gpu, gpu_version, resident, data) = match kept {
            Some(old) => (
                old.gpu,
                old.gpu_version,
                old.resident,
                source.data.or(old.source.data),
            ),
            None => (None, 0, false, source.data),
        };
        state.slots[slot as usize] = Some(Slot {
            content,
            source: AtlasSource { data, ..source },
            gpu,
            gpu_version,
            resident,
        });
        state.by_content.insert(content, slot);
        state.revision += 1;
        Some(slot)
    }

    /// Draws `source` in place of what `content` has (the same atlas at
    /// another resolution) once it is on the device, keeping what is drawn
    /// until then: no frame goes without it. False when `content` has none.
    pub fn replace(&self, content: u128, source: AtlasSource) -> bool {
        let mut state = self.state();
        let State {
            slots,
            by_content,
            revision,
            ..
        } = &mut *state;
        let Some(slot) = by_content
            .get(&content)
            .and_then(|slot| slots[*slot as usize].as_mut())
        else {
            return false;
        };
        if slot.source.version != source.version {
            slot.source = source;
            *revision += 1;
        }
        true
    }

    pub fn remove(&self, content: u128) {
        let mut state = self.state();
        state.names.remove(&content);
        if let Some(slot) = state.by_content.remove(&content) {
            state.slots[slot as usize] = None;
            state.revision += 1;
        }
    }

    /// Whether the drawer counts its fragments, hits and march samples into
    /// the frame statistics (its debug program, which costs a little).
    pub fn count_pixels(&self) -> bool {
        self.state().count_pixels
    }

    pub fn set_count_pixels(&self, count: bool) {
        self.state().count_pixels = count;
    }

    /// Whether the sun's shadows of casters with atlases are traced
    /// ([`crate::traced`]).
    pub fn traced_shadows(&self) -> bool {
        self.state().traced_shadows
    }

    pub fn set_traced_shadows(&self, traced: bool) {
        self.state().traced_shadows = traced;
    }

    /// Whether captures (reflections) trace too.
    pub fn traced_in_captures(&self) -> bool {
        self.state().traced_in_captures
    }

    pub fn set_traced_in_captures(&self, traced: bool) {
        self.state().traced_in_captures = traced;
    }

    /// The coarse sun map fog reads the traced casters from
    /// (`impostors.fog_shadows`): its side in texels and its reach (m).
    pub fn fog_shadows(&self) -> Option<(u32, f32)> {
        self.state().fog_shadows
    }

    pub fn set_fog_shadows(&self, map: Option<(u32, f32)>) {
        self.state().fog_shadows = map;
    }

    /// Pixels of a 2x2 per traced ray: 1 or 4 (a side of 1 or 2).
    pub fn traced_rate(&self) -> u32 {
        self.state().traced_rate.max(1)
    }

    pub fn set_traced_rate(&self, rate: u32) {
        self.state().traced_rate = rate;
    }

    /// The first of the sun's cascades the traced casters leave
    /// (`impostors.traced_shadow_first_cascade`): nearer ones keep them.
    pub fn traced_first_cascade(&self) -> u32 {
        self.state().traced_first_cascade
    }

    pub fn set_traced_first_cascade(&self, cascade: u32) {
        self.state().traced_first_cascade = cascade;
    }

    /// A traced grid cell's side (m, `impostors.traced_cell_metres`); the built-in 8 m before the settings apply.
    pub fn traced_cell_metres(&self) -> f32 {
        let cell = self.state().traced_cell_metres;
        if cell > 0.0 {
            cell
        } else {
            crate::traced::GRID_CELL_DEFAULT
        }
    }

    pub fn set_traced_cell_metres(&self, metres: f32) {
        self.state().traced_cell_metres = metres;
    }

    /// Moves on every [`Self::insert`], [`Self::remove`] and atlas that
    /// comes up ([`Self::mark_resident`]).
    pub fn revision(&self) -> u64 {
        self.state().revision
    }

    /// Whether it draws any mesh content.
    pub fn any(&self) -> bool {
        self.state().slots.iter().any(Option::is_some)
    }

    /// The contents whose atlas is on the device, and their slots.
    pub fn ready(&self) -> Vec<(u128, u32)> {
        let state = self.state();
        state
            .by_content
            .iter()
            .filter(|(_, slot)| {
                state.slots[**slot as usize]
                    .as_ref()
                    .is_some_and(|slot| slot.resident)
            })
            .map(|(c, s)| (*c, *s))
            .collect()
    }

    /// Names `content`'s atlas (its mesh), which its textures are labelled
    /// with; give it before [`Self::insert`].
    pub fn set_name(&self, content: u128, name: &str) {
        self.state().names.insert(content, name.into());
    }

    /// Every slot's name.
    pub fn names(&self) -> Vec<Option<Arc<str>>> {
        let state = self.state();
        state
            .slots
            .iter()
            .map(|s| {
                s.as_ref()
                    .and_then(|s| state.names.get(&s.content).cloned())
            })
            .collect()
    }

    /// Every slot's atlas.
    pub fn slots(&self) -> Vec<Option<SlotView>> {
        let state = self.state();
        state
            .slots
            .iter()
            .map(|s| {
                s.as_ref().map(|s| SlotView {
                    content: s.content,
                    source: s.source.clone(),
                    gpu: s.gpu.clone(),
                    gpu_version: s.gpu_version,
                })
            })
            .collect()
    }

    /// How many slots there are, free ones included.
    pub fn slot_count(&self) -> usize {
        self.state().slots.len()
    }

    /// `gpu` holds the textures of `content`'s atlas of `version`: the
    /// runtime keeps them across graph rebuilds and lets go of the texels it
    /// held for them (the textures hold what is still to go up).
    pub fn attach(&self, content: u128, version: u64, gpu: Arc<AtlasGpu>) {
        let mut state = self.state();
        let State {
            slots, by_content, ..
        } = &mut *state;
        if let Some(slot) = by_content
            .get(&content)
            .and_then(|slot| slots[*slot as usize].as_mut())
            .filter(|slot| slot.source.version == version)
        {
            // A replacement coming up leaves what is drawn in place.
            if !slot.resident {
                slot.gpu = Some(gpu);
                slot.gpu_version = version;
            }
            slot.source.data = None;
        }
    }

    /// `gpu`, the replacement of `content`'s atlas of `version`, has every
    /// texel and is drawn now.
    pub(crate) fn swapped(&self, content: u128, version: u64, gpu: Arc<AtlasGpu>) {
        let mut state = self.state();
        let State {
            slots,
            by_content,
            revision,
            ..
        } = &mut *state;
        if let Some(slot) = by_content
            .get(&content)
            .and_then(|slot| slots[*slot as usize].as_mut())
            .filter(|slot| slot.source.version == version && slot.gpu_version != version)
        {
            slot.gpu = Some(gpu);
            slot.gpu_version = version;
            slot.source.data = None;
            slot.resident = true;
            *revision += 1;
        }
    }

    /// Whether the frames measure what they sample of each atlas.
    pub fn demand_wanted(&self) -> bool {
        self.state().demand_wanted
    }

    /// Set by the host: only while the atlases may not all fit their budget,
    /// so that a project without one pays nothing.
    pub fn set_demand_wanted(&self, wanted: bool) {
        let mut state = self.state();
        state.demand_wanted = wanted;
        if !wanted {
            state.demand.clear();
        }
    }

    /// A frame's readback: `widest[slot]` is one more than the widest the
    /// slot's atlas was drawn, in pixels; 0: not drawn.
    pub fn record_demand(&self, widest: &[u32]) {
        let mut state = self.state();
        let State { slots, demand, .. } = &mut *state;
        for (slot, &pixels) in slots.iter().zip(widest) {
            let Some(slot) = slot.as_ref().filter(|_| pixels > 0) else {
                continue;
            };
            let held = demand.entry(slot.content).or_default();
            *held = (*held).max(pixels);
        }
    }

    /// The widest each content was drawn, in pixels, since the last call.
    pub fn take_demand(&self) -> HashMap<u128, u32> {
        std::mem::take(&mut self.state().demand)
    }

    /// `content`'s atlas of `version` has every texel on the device: its
    /// meshes may switch to it ([`Self::ready`]).
    pub fn mark_resident(&self, content: u128, version: u64) {
        let mut state = self.state();
        let State {
            slots,
            by_content,
            revision,
            ..
        } = &mut *state;
        if let Some(slot) = by_content
            .get(&content)
            .and_then(|slot| slots[*slot as usize].as_mut())
            .filter(|slot| slot.source.version == version && !slot.resident)
        {
            slot.resident = true;
            *revision += 1;
        }
    }

    /// A renderer found neither textures nor texels for `content`'s atlas
    /// of `version`: the host loads it again.
    pub fn starve(&self, content: u128, version: u64) {
        let mut state = self.state();
        let current = state
            .by_content
            .get(&content)
            .and_then(|slot| state.slots[*slot as usize].as_ref())
            .is_some_and(|slot| slot.source.version == version);
        if current && !state.starved.contains(&content) {
            state.starved.push(content);
        }
    }

    /// The contents to load again ([`Self::starve`]).
    pub fn take_starved(&self) -> Vec<u128> {
        std::mem::take(&mut self.state().starved)
    }

    /// Texel bytes a frame uploads of the atlases coming up; 0: all at once.
    pub fn upload_budget(&self) -> u64 {
        self.state().upload_budget
    }

    pub fn set_upload_budget(&self, bytes: u64) {
        self.state().upload_budget = bytes;
    }

    /// The batches a [`crate::Baker`] puts in a submission
    /// (`impostors.bake_batches_per_submission`), at least one.
    pub fn bake_batches(&self) -> usize {
        match self.state().bake_batches {
            0 => crate::bake::BATCHES_PER_SUBMISSION,
            n => (n as usize).min(crate::bake::MAX_BATCHES_PER_SUBMISSION),
        }
    }

    pub fn set_bake_batches(&self, batches: u32) {
        self.state().bake_batches = batches;
    }

    /// Starts a bake that this renderer traces.
    pub fn bake_session(&self) -> BakeSession {
        self.state().sessions += 1;
        BakeSession(self.clone())
    }

    /// Traces `batch` in a coming frame; the answer arrives on the receiver.
    /// Many may wait at once: they are traced a few a frame, in order.
    pub fn evaluate(&self, batch: BakeBatch) -> mpsc::Receiver<BakeReply> {
        let (reply, answer) = mpsc::channel();
        self.state().batches.push_back(Queued {
            batch: Arc::new(batch),
            reply,
        });
        answer
    }

    /// The host says whether atlases are being read or prepared: it takes
    /// them in only while frames are drawn.
    pub fn set_host_pending(&self, pending: bool) {
        self.state().host_pending = pending;
    }

    pub fn host_pending(&self) -> bool {
        self.state().host_pending
    }

    /// Whether a bake is in progress or a batch waits.
    pub fn baking(&self) -> bool {
        let state = self.state();
        state.sessions > 0 || !state.batches.is_empty()
    }

    /// The batch to trace next.
    pub(crate) fn front_batch(&self) -> Option<Arc<BakeBatch>> {
        self.state().batches.front().map(|q| q.batch.clone())
    }

    /// Takes the next batch if `fits` it.
    pub(crate) fn take_batch(&self, fits: impl FnOnce(&BakeBatch) -> bool) -> Option<Queued> {
        let mut state = self.state();
        if !fits(&state.batches.front()?.batch) {
            return None;
        }
        state.batches.pop_front()
    }

    /// Returns a taken batch to the front of the queue.
    pub(crate) fn put_back(&self, batch: Queued) {
        self.state().batches.push_front(batch);
    }

    /// The live setting (`ImpostorSettings::drawn_leaf_normals`).
    pub fn set_drawn_leaf_normals(&self, on: bool) {
        self.state().drawn_leaf_normals = Some(on);
    }

    pub fn drawn_leaf_normals(&self) -> bool {
        self.state()
            .drawn_leaf_normals
            .unwrap_or_else(|| ImpostorSettings::default().drawn_leaf_normals)
    }

    /// The live setting (`ImpostorSettings::cast_shadows`).
    pub fn set_cast_shadows(&self, on: bool) {
        self.state().cast_shadows = Some(on);
    }

    pub fn cast_shadows(&self) -> bool {
        self.state()
            .cast_shadows
            .unwrap_or_else(|| ImpostorSettings::default().cast_shadows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_impostor_format::{Impostor, ImpostorDesc, ViewMapping};

    fn impostor() -> Arc<AtlasTexels> {
        Arc::new(AtlasTexels::raw(&Impostor {
            desc: ImpostorDesc {
                mapping: ViewMapping::Sphere,
                grid: 1,
                frame: [4, 4],
                square: 4,
                mips: 0,
                center: glam::Vec3::ZERO,
                radius: 1.0,
                bounds_min: -glam::Vec3::ONE,
                bounds_max: glam::Vec3::ONE,
                emissive: 0.0,
                light_through: Default::default(),
            },
            levels: Vec::new(),
        }))
    }

    fn source(version: u64) -> AtlasSource {
        AtlasSource::new(version, impostor())
    }

    fn batch() -> BakeBatch {
        use crate::bake::{BakeJob, BakeSlot};
        use glam::{Vec2, Vec3, Vec4};
        let mesh = helio_impostor_bake::Mesh {
            positions: &[Vec3::ZERO, Vec3::X, Vec3::Y],
            normals: &[Vec3::Z; 3],
            uvs: &[Vec2::ZERO; 3],
            tangents: &[Vec4::ZERO; 3],
            indices: &[0, 1, 2],
            materials: &[0],
        };
        let job = Arc::new(BakeJob::new(&mesh, &Default::default()).unwrap());
        let slot = BakeSlot {
            row: 0,
            program: 0,
            two_sided: true,
            solid: true,
        };
        BakeBatch::new(job, Arc::from(vec![slot]), Default::default(), 0)
    }

    #[test]
    fn batches_are_taken_in_order_and_a_session_keeps_the_runtime_baking() {
        let runtime = ImpostorRuntime::default();
        assert!(!runtime.baking());
        let session = runtime.bake_session();
        assert!(runtime.baking());
        let (first, second) = (runtime.evaluate(batch()), runtime.evaluate(batch()));
        let taken = runtime.take_batch(|_| true).unwrap();
        runtime.put_back(taken);
        assert!(runtime.take_batch(|_| false).is_none());
        runtime
            .take_batch(|_| true)
            .unwrap()
            .answer(Err("one".into()));
        assert_eq!(first.recv().unwrap().err().as_deref(), Some("one"));
        assert!(second.try_recv().is_err());
        // Dropped unanswered: the asker is told.
        drop(runtime.take_batch(|_| true));
        assert_eq!(
            second.try_recv().err(),
            Some(mpsc::TryRecvError::Disconnected)
        );
        drop(session);
        assert!(!runtime.baking());
    }

    #[test]
    fn a_content_keeps_its_slot_and_freed_slots_are_reused() {
        let runtime = ImpostorRuntime::default();
        let first = runtime.insert(1, source(1)).unwrap();
        let second = runtime.insert(2, source(1)).unwrap();
        assert_eq!(runtime.insert(1, source(1)), Some(first));
        runtime.remove(1);
        assert_eq!(runtime.insert(3, source(1)), Some(first));
        assert_ne!(first, second);
        assert_eq!(runtime.revision(), 5);
        assert_eq!(runtime.slots().iter().flatten().count(), 2);
        assert_eq!(runtime.slot_count(), 2);
    }

    #[test]
    fn an_atlas_is_ready_only_once_it_is_on_the_device() {
        let runtime = ImpostorRuntime::default();
        runtime.insert(1, source(7)).unwrap();
        assert!(runtime.ready().is_empty());
        let before = runtime.revision();
        // Another version's answer is not this atlas.
        runtime.mark_resident(1, 6);
        assert!(runtime.ready().is_empty());
        runtime.mark_resident(1, 7);
        assert_eq!(runtime.ready().len(), 1);
        assert_eq!(runtime.revision(), before + 1);
        // Said twice, the revision moves once.
        runtime.mark_resident(1, 7);
        assert_eq!(runtime.revision(), before + 1);
        // The same load handed over again stays on the device; another
        // load of the content does not.
        runtime.insert(1, source(7)).unwrap();
        assert_eq!(runtime.ready().len(), 1);
        runtime.insert(1, source(8)).unwrap();
        assert!(runtime.ready().is_empty());
    }

    #[test]
    fn a_replacement_keeps_the_atlas_drawn_until_it_is_up() {
        let runtime = ImpostorRuntime::default();
        assert!(!runtime.replace(1, source(2)), "nothing to replace");
        runtime.insert(1, source(1)).unwrap();
        runtime.mark_resident(1, 1);
        let before = runtime.revision();
        assert!(runtime.replace(1, source(2)));
        assert_eq!(runtime.ready().len(), 1, "never missing");
        assert_eq!(runtime.revision(), before + 1);
        let slot = runtime.slots().into_iter().flatten().next().unwrap();
        assert_eq!(slot.source.version, 2);
    }

    #[test]
    fn demand_is_the_widest_of_the_frames_since_it_was_taken() {
        let runtime = ImpostorRuntime::default();
        runtime.insert(10, source(1)).unwrap();
        runtime.insert(11, source(1)).unwrap();
        runtime.record_demand(&[40, 0]);
        runtime.record_demand(&[20, 0, 99]);
        let demand = runtime.take_demand();
        assert_eq!(demand.len(), 1);
        assert_eq!(demand[&10], 40);
        assert!(runtime.take_demand().is_empty());
    }

    #[test]
    fn starving_names_the_current_load_once() {
        let runtime = ImpostorRuntime::default();
        runtime.insert(1, source(7)).unwrap();
        runtime.starve(1, 6);
        assert!(runtime.take_starved().is_empty());
        runtime.starve(1, 7);
        runtime.starve(1, 7);
        assert_eq!(runtime.take_starved(), [1]);
        assert!(runtime.take_starved().is_empty());
    }
}
