//! The plant's thumbnails ([`Pictures`]): which are asked for, drawn and kept.
//!
//! Two queues, each worked by its own editor tasks, which exist only while there is something to draw:
//!
//! - parts (pieces and blocks): about a millisecond each, [`PART_TASKS`] short tasks at a time;
//! - whole trees (the plant at a distance, the original, their difference): millions of triangles, one long task, so
//!   that they never hold up the parts.
//!
//! Within a queue, what the last draws asked for goes first, in the order they asked. In memory the images are
//! bounded by [`MEMORY`]: past it the ones not asked for longest go. Whole trees are also kept on disk, in the
//! thumbnails' own folder (`.pulsar/thumbnails`, whose limit `engine_fs::disk_budget` declares and enforces), under a
//! hash of everything they depend on; a part is drawn faster than its file would be read. The shared thumbnail
//! service (`ui_common::thumbnails`) cannot hold any of these: it keeps one 128-pixel picture a file, over black.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use editor_task_queue::{TaskContext, TaskDescription, TaskDuration};
use gpui::RenderImage;
use helio_clade_build::fidelity::{Material, Plant};
use helio_clade_build::raster::{self, Look, Still};

use crate::document::Document;
use crate::drawn::{self, Albedo, Drawn};
use crate::model::{DISTANCES, Picture, SIDES};
use crate::original::{self, Original};

/// The sizes pictures are drawn at (their longer side): the next one up from what is asked, at most half as large again.
const SIZES: [u32; 10] = [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536];
/// The images held in memory, at most, except that what is on screen is never put out.
const MEMORY: usize = 96 << 20;
/// Asked for within this of the newest request: on screen now.
const ON_SCREEN: Duration = Duration::from_millis(1500);
/// Short tasks drawing parts at a time.
const PART_TASKS: usize = 2;
/// Requests waiting in a queue, at most: past it the ones asked for longest ago are forgotten (asking again queues them).
const WAITING: usize = 2048;
/// How often `changed` runs while parts arrive.
const REDRAW: Duration = Duration::from_millis(30);
/// In the disk key: raise it when a still of the same plant looks different.
const REVISION: u32 = 3;

/// The plant's thumbnails: drawn in editor tasks, kept in memory (bounded) while the editor is open; the slow ones
/// also on disk by the plant's content. Straight alpha over nothing: the UI's own background shows through. A piece
/// and a block are square; [`Picture::Plant`], [`Picture::Original`] and [`Picture::Difference`] share one frame (one
/// aspect, one scale, the plant at the same place), so they line up when drawn over each other.
#[derive(Clone)]
pub struct Pictures(Arc<Handle>);

/// Stops the drawing when the last clone goes.
struct Handle(Arc<Inner>);

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.closed.store(true, Ordering::Release);
    }
}

struct Inner {
    doc: Arc<Document>,
    changed: Box<dyn Fn() + Send + Sync>,
    closed: AtomicBool,
    state: Mutex<State>,
    /// What the tasks draw from: made by the first that needs it, dropped with the editor.
    drawn: Mutex<Option<Arc<Source>>>,
}

struct Source {
    drawn: Drawn,
    materials: Vec<Material>,
}

#[derive(Default)]
struct State {
    pictures: HashMap<Picture, [Slot; SIZES.len()]>,
    /// Bytes of the ready images.
    bytes: usize,
    lanes: [Lane; 2],
    /// When anything was last asked for, and how many requests there have been.
    newest: Option<Instant>,
    requests: u64,
    retired: Vec<Arc<RenderImage>>,
}

/// One size of one picture.
#[derive(Clone, Default)]
enum Slot {
    #[default]
    Empty,
    Waiting,
    /// The image, its bytes and when it was last asked for.
    Ready(Arc<RenderImage>, usize, Instant),
    /// There is no such picture.
    Missing,
}

#[derive(Default)]
struct Lane {
    waiting: Vec<Request>,
    tasks: usize,
}

#[derive(Clone, Copy)]
struct Request {
    picture: Picture,
    size: usize,
    asked: Instant,
    order: u64,
}

/// Parts, then whole trees.
fn lane_of(picture: Picture) -> usize {
    usize::from(!matches!(
        picture,
        Picture::Piece { .. } | Picture::Block { .. }
    ))
}

fn size_for(pixels: u32) -> usize {
    SIZES
        .iter()
        .position(|&s| s >= pixels)
        .unwrap_or(SIZES.len() - 1)
}

impl State {
    /// The request to draw next: of those asked for lately, the first asked.
    fn next(&mut self, lane: usize) -> Option<Request> {
        let waiting = &mut self.lanes[lane].waiting;
        let newest = waiting.iter().map(|r| r.asked).max()?;
        let on_screen = |r: &Request| newest.duration_since(r.asked) < ON_SCREEN;
        let at = (0..waiting.len()).min_by_key(|&i| (!on_screen(&waiting[i]), waiting[i].order))?;
        Some(waiting.swap_remove(at))
    }

    fn keep(&mut self, request: Request, image: Option<Arc<RenderImage>>, bytes: usize) {
        let now = Instant::now();
        let slot = &mut self.pictures.entry(request.picture).or_default()[request.size];
        *slot = match image {
            Some(image) => Slot::Ready(image, bytes, now),
            None => Slot::Missing,
        };
        self.bytes += bytes;
        self.shed(now);
    }

    /// Puts out the images not asked for longest, down to nine tenths of [`MEMORY`], never one on screen: one a view
    /// holds (a view that is replayed asks for nothing), or one asked for just now.
    fn shed(&mut self, now: Instant) {
        if self.bytes <= MEMORY {
            return;
        }
        let newest = self.newest.unwrap_or(now);
        let mut old: Vec<(Instant, Picture, usize)> = self
            .pictures
            .iter()
            .flat_map(|(&p, slots)| {
                slots
                    .iter()
                    .enumerate()
                    .filter_map(move |(size, s)| match s {
                        Slot::Ready(image, _, asked) if Arc::strong_count(image) == 1 => {
                            Some((*asked, p, size))
                        }
                        _ => None,
                    })
            })
            .filter(|(asked, ..)| newest.saturating_duration_since(*asked) >= ON_SCREEN)
            .collect();
        old.sort_by_key(|(asked, ..)| *asked);
        for (_, picture, size) in old {
            if self.bytes <= MEMORY / 10 * 9 {
                break;
            }
            if let Some(slots) = self.pictures.get_mut(&picture)
                && let Slot::Ready(image, bytes, _) = std::mem::take(&mut slots[size])
            {
                self.bytes -= bytes;
                self.retired.push(image);
            }
        }
    }
}

impl Pictures {
    /// `changed` runs (from a task) whenever a picture asked for has arrived; the editor redraws on it.
    pub fn new(doc: Arc<Document>, changed: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(Handle(Arc::new(Inner {
            doc,
            changed: Box::new(changed),
            closed: AtomicBool::new(false),
            state: Mutex::default(),
            drawn: Mutex::default(),
        }))))
    }

    /// The picture, at least `pixels` on its longer side (1536 at most); `None` while it is being drawn (asking queues
    /// it once). While the right size is on its way, another one already there stands in. Cheap: called for every
    /// visible thumbnail in every draw; what was asked for last is drawn first. `None` for ever for a picture that
    /// does not exist (a level or a block the plant has not, the original of a plant without one).
    pub fn get(&self, picture: Picture, pixels: u32) -> Option<Arc<RenderImage>> {
        let inner = &self.0.0;
        let (now, size, lane) = (Instant::now(), size_for(pixels), lane_of(picture));
        let mut guard = inner.lock();
        let state = &mut *guard;
        state.newest = Some(now);
        let slots = state.pictures.entry(picture).or_default();
        match &mut slots[size] {
            Slot::Ready(image, _, asked) => {
                *asked = now;
                return Some(image.clone());
            }
            Slot::Missing => return None,
            Slot::Waiting => {
                if let Some(r) = state.lanes[lane]
                    .waiting
                    .iter_mut()
                    .find(|r| r.picture == picture && r.size == size)
                {
                    r.asked = now;
                }
            }
            slot @ Slot::Empty => {
                *slot = Slot::Waiting;
                state.requests += 1;
                let request = Request {
                    picture,
                    size,
                    asked: now,
                    order: state.requests,
                };
                let waiting = &mut state.lanes[lane].waiting;
                if waiting.len() >= WAITING
                    && let Some(oldest) = (0..waiting.len()).min_by_key(|&i| waiting[i].asked)
                {
                    let r = waiting.swap_remove(oldest);
                    if let Some(slots) = state.pictures.get_mut(&r.picture) {
                        slots[r.size] = Slot::Empty;
                    }
                }
                state.lanes[lane].waiting.push(request);
            }
        }
        // The nearest larger size, else the nearest smaller one.
        let slots = state.pictures.get_mut(&picture)?;
        let stand_in = (size + 1..SIZES.len())
            .chain((0..size).rev())
            .find(|&i| matches!(slots[i], Slot::Ready(..)))
            .and_then(|i| {
                let Slot::Ready(image, _, asked) = &mut slots[i] else {
                    return None;
                };
                *asked = now;
                Some(image.clone())
            });
        let start = !state.lanes[lane].waiting.is_empty()
            && state.lanes[lane].tasks < if lane == 0 { PART_TASKS } else { 1 };
        if start {
            state.lanes[lane].tasks += 1;
        }
        drop(guard);
        if start {
            Inner::start(inner, lane);
        }
        stand_in
    }

    /// The images the memory limit put out since the last call, for the window to free:
    /// `for image in pictures.retired() { cx.drop_image(image, Some(window)) }` once a draw. Empty (and free) almost
    /// always. When the editor closes, [`Self::close`] gives the rest.
    pub fn retired(&self) -> Vec<Arc<RenderImage>> {
        std::mem::take(&mut self.0.0.lock().retired)
    }

    /// Stops drawing (queued pictures are dropped, running tasks end at the next picture) and gives every image back
    /// for the window to free. Dropping the last clone stops the drawing too.
    pub fn close(&self) -> Vec<Arc<RenderImage>> {
        let inner = &self.0.0;
        inner.closed.store(true, Ordering::Release);
        let mut state = inner.lock();
        let mut out = std::mem::take(&mut state.retired);
        for slots in std::mem::take(&mut state.pictures).into_values() {
            out.extend(slots.into_iter().filter_map(|s| {
                if let Slot::Ready(image, ..) = s {
                    Some(image)
                } else {
                    None
                }
            }));
        }
        state.bytes = 0;
        for lane in &mut state.lanes {
            lane.waiting.clear();
        }
        out
    }
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn start(this: &Arc<Self>, lane: usize) {
        if this.closed.load(Ordering::Acquire) {
            this.lock().lanes[lane].tasks -= 1;
            return;
        }
        let name = this
            .doc
            .path
            .file_stem()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (title, duration) = if lane == 0 {
            (
                rust_i18n::t!("Clade.Task.DrawParts", name = name).to_string(),
                TaskDuration::Short,
            )
        } else {
            (
                rust_i18n::t!("Clade.Task.DrawPictures", name = name).to_string(),
                TaskDuration::Long,
            )
        };
        let inner = this.clone();
        editor_task_queue::global().submit(
            TaskDescription::new(title, "Thumbnails", duration),
            move |ctx| {
                inner.work(lane, &ctx);
                Ok(())
            },
        );
    }

    /// Draws until the queue is empty.
    fn work(&self, lane: usize, ctx: &TaskContext) {
        /// Leaves the lane however the task ends, so that the next request starts another.
        struct Leave<'a>(&'a Inner, usize, bool);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                if !self.2 {
                    self.0.lock().lanes[self.1].tasks -= 1;
                }
            }
        }
        let mut leave = Leave(self, lane, false);
        // The original is held only while whole trees are drawn: it is the largest thing here.
        let mut original: Option<Option<Arc<Original>>> = None;
        let mut told = Instant::now();
        loop {
            if self.closed.load(Ordering::Acquire) || ctx.is_cancelled() {
                return;
            }
            let request = {
                let mut state = self.lock();
                let next = state.next(lane);
                if next.is_none() {
                    // Under the same lock that saw the queue empty: a request after this starts a task.
                    state.lanes[lane].tasks -= 1;
                    leave.2 = true;
                }
                next
            };
            let Some(request) = request else { break };
            let still = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.draw(request, ctx, &mut original)
            }))
            .unwrap_or_else(|_| {
                tracing::error!("drawing {:?} panicked", request.picture);
                None
            });
            let bytes = still.as_ref().map_or(0, |s| s.rgba.len());
            let image = still.and_then(render_image);
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            self.lock().keep(request, image, bytes);
            if lane == 1 || told.elapsed() >= REDRAW {
                told = Instant::now();
                (self.changed)();
            }
        }
        if !self.closed.load(Ordering::Acquire) {
            (self.changed)();
        }
    }

    fn source(&self) -> Option<Arc<Source>> {
        let mut held = self.drawn.lock().unwrap_or_else(PoisonError::into_inner);
        if held.is_none() {
            *held = Some(Arc::new(Source {
                drawn: Drawn::of(&self.doc)?,
                materials: drawn::materials(&self.doc),
            }));
        }
        held.clone()
    }

    fn draw(
        &self,
        request: Request,
        ctx: &TaskContext,
        original: &mut Option<Option<Arc<Original>>>,
    ) -> Option<Still> {
        let source = self.source()?;
        let (drawn, pixels) = (&source.drawn, SIZES[request.size]);
        let materials: Vec<&Material> = source.materials.iter().collect();
        match request.picture {
            Picture::Piece { mesh, level } => {
                return drawn::part_still(&drawn.piece(mesh, level)?, &materials, pixels);
            }
            Picture::Block { prototype, level } => {
                return drawn::part_still(&drawn.block(prototype, level)?, &materials, pixels);
            }
            _ => {}
        }
        let file = self.file(request.picture, pixels, drawn);
        if let Some(still) = file.as_deref().and_then(read) {
            return Some(still);
        }
        let tree = |plant: &Plant, materials: &[&Material], side: u32| {
            let (view, w, h) = drawn.frame(side, pixels);
            raster::draw(plant, materials, &view, w, h, 2, &Look::default())
        };
        let mut from_original = |side: u32| {
            let held = original.get_or_insert_with(|| {
                ctx.set_phase(rust_i18n::t!("Clade.Phase.ReadOriginal").to_string());
                original::load(&self.doc)
            });
            ctx.set_phase(rust_i18n::t!("Clade.Phase.Draw").to_string());
            let held = held.as_ref()?;
            Some(tree(
                &held.plant,
                &held.materials(&self.doc, &source.materials),
                side,
            ))
        };
        let still = match request.picture {
            Picture::Plant { distance } => {
                tree(&drawn.plant(drawn::distance(distance)?), &materials, 0)
            }
            Picture::Original => from_original(0)?,
            Picture::Difference { distance, side }
                if side < SIDES && (distance as usize) < DISTANCES.len() =>
            {
                let original = from_original(side)?;
                drawn::difference(
                    &tree(&drawn.plant(drawn::distance(distance)?), &materials, side),
                    &original,
                )
            }
            _ => return None,
        };
        if let Some(file) = file {
            write(&file, &still);
        }
        Some(still)
    }

    /// Where a whole tree's picture is kept, named by all it depends on. `None` outside a project.
    fn file(&self, picture: Picture, pixels: u32, drawn: &Drawn) -> Option<PathBuf> {
        use std::fmt::Write;
        let folder = self.doc.root.as_ref()?.join(".pulsar").join("thumbnails");
        let mut key = format!("{REVISION} {:016x} {picture:?} {pixels}", drawn.content?);
        for albedo in drawn::albedos(&self.doc) {
            let _ = match albedo {
                Some(Albedo::File(p)) => write!(key, " {} {:?}", p.display(), original::stamp(&p)),
                // Part of the source model, below.
                Some(Albedo::Held(_)) | None => write!(key, " -"),
            };
        }
        let _ = original::candidates(&self.doc)
            .try_for_each(|p| write!(key, " {} {:?}", p.display(), original::stamp(&p)));
        Some(folder.join(format!(
            "clade-{:016x}.png",
            helio_clade_format::fnv1a64(key.as_bytes())
        )))
    }
}

fn render_image(still: Still) -> Option<Arc<RenderImage>> {
    // The UI uploads the bytes as they are, red first.
    let frame = image::Frame::new(image::RgbaImage::from_raw(
        still.width,
        still.height,
        still.rgba,
    )?);
    Some(Arc::new(RenderImage::new([frame])))
}

fn read(path: &std::path::Path) -> Option<Still> {
    if !engine_fs::virtual_fs::exists(path).unwrap_or(false) {
        return None;
    }
    let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
    // A damaged file is drawn again and overwritten.
    let image = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
        .ok()?
        .into_rgba8();
    Some(Still {
        width: image.width(),
        height: image.height(),
        rgba: image.into_raw(),
    })
}

pub(crate) fn png(still: &Still) -> Option<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::write_buffer_with_format(
        &mut out,
        &still.rgba,
        still.width,
        still.height,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .ok()?;
    Some(out.into_inner())
}

fn write(path: &std::path::Path, still: &Still) {
    let Some(png) = png(still) else { return };
    // Beside it first, so that another editor never reads half a file.
    let partial = path.with_extension(format!("{}.tmp", std::process::id()));
    if let Err(error) = engine_fs::virtual_fs::write_file(&partial, &png)
        .and_then(|()| engine_fs::virtual_fs::rename(&partial, path))
    {
        tracing::warn!("{}: {error}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(mesh: u32) -> Picture {
        Picture::Piece { mesh, level: 0 }
    }

    fn request(mesh: u32, asked: Instant, order: u64) -> Request {
        Request {
            picture: piece(mesh),
            size: 0,
            asked,
            order,
        }
    }

    /// Ready images of `each` bytes (as counted), asked for `ages` ago.
    fn filled(now: Instant, each: usize, ages: &[Duration]) -> State {
        let mut state = State {
            newest: Some(now),
            ..State::default()
        };
        for (i, age) in ages.iter().enumerate() {
            let image = Arc::new(RenderImage::new([image::Frame::new(
                image::RgbaImage::new(1, 1),
            )]));
            state.pictures.entry(piece(i as u32)).or_default()[0] =
                Slot::Ready(image, each, now.checked_sub(*age).unwrap());
            state.bytes += each;
        }
        state
    }

    #[test]
    fn memory_keeps_to_its_bound_and_puts_out_the_oldest_first() {
        let now = Instant::now();
        let each = MEMORY / 8;
        let seconds = |n: u64| Duration::from_secs(n);
        let mut state = filled(
            now,
            each,
            &[
                seconds(9),
                seconds(3),
                seconds(8),
                seconds(0),
                seconds(7),
                seconds(6),
                seconds(5),
                seconds(4),
                seconds(10),
            ],
        );
        state.shed(now);
        assert!(state.bytes <= MEMORY / 10 * 9, "{}", state.bytes);
        assert_eq!(state.retired.len(), 2);
        let gone = |mesh: u32| matches!(state.pictures[&piece(mesh)][0], Slot::Empty);
        assert_eq!((0..9).filter(|&m| gone(m)).collect::<Vec<_>>(), [0, 8]);
        // Under the bound nothing goes.
        state.shed(now);
        assert_eq!(state.retired.len(), 2);
    }

    #[test]
    fn what_is_on_screen_is_never_put_out() {
        let now = Instant::now();
        let mut state = filled(
            now,
            MEMORY / 2,
            &[
                Duration::from_millis(1),
                Duration::from_millis(5),
                Duration::from_millis(9),
                Duration::from_secs(5),
            ],
        );
        state.shed(now);
        assert_eq!(state.retired.len(), 1);
        assert!(matches!(state.pictures[&piece(3)][0], Slot::Empty));
    }

    #[test]
    fn the_visible_pictures_come_first_in_the_order_they_were_asked_for() {
        let now = Instant::now();
        let before = now.checked_sub(Duration::from_secs(4)).unwrap();
        let mut state = State::default();
        state.lanes[0].waiting = vec![
            request(0, before, 1),
            request(1, before, 2),
            request(3, now, 4),
            request(2, now, 3),
        ];
        let order: Vec<Picture> = std::iter::from_fn(|| state.next(0))
            .map(|r| r.picture)
            .collect();
        assert_eq!(order, [2, 3, 0, 1].map(piece));
    }

    #[test]
    fn a_size_is_the_next_one_up_and_at_most_half_as_large_again() {
        assert_eq!(
            [1, 64, 65, 200, 1536, 9000].map(|p| SIZES[size_for(p)]),
            [64, 64, 96, 256, 1536, 1536]
        );
        assert!(SIZES.windows(2).all(|w| w[1] * 2 <= w[0] * 3));
    }
}
