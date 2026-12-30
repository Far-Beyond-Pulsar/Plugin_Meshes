//! How large a skinned mesh is on the screen, as its renderers last had it.
//!
//! The renderer knows, and the animation and the choice of a level of detail
//! want to: written with the scene only read, so it is no change to the mesh
//! and nothing that follows the mesh hears of it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Milliseconds the largest of several renderers' answers holds.
const HOLDS: u32 = 100;
/// What a mesh out of view counts for: its shadow and its light may still be
/// in it.
const OUT_OF_VIEW: f32 = 0.25;

/// When (milliseconds, never 0) and how large (an `f32`, negative for out of
/// view), in one word. 0 for one that was never drawn.
#[derive(Debug, Default)]
pub(crate) struct Seen(AtomicU64);

impl Clone for Seen {
    /// A copy has not been drawn yet.
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl Seen {
    /// A renderer has the mesh `span` of its view's height large, or would
    /// were it `in_view`.
    pub(crate) fn note(&self, span: f32, in_view: bool) {
        let now = now();
        let before = self.0.load(Ordering::Relaxed);
        let (when, held) = unpack(before);
        let span = if in_view { span } else { -span };
        if before != 0 && now.wrapping_sub(when) < HOLDS && counts(held) > counts(span) {
            return;
        }
        let word = u64::from(now) << 32 | u64::from(span.to_bits());
        self.0.store(word, Ordering::Relaxed);
    }

    /// How much of the view's height it spans, or would if it were in view.
    pub(crate) fn size(&self) -> Option<f32> {
        self.read().map(f32::abs)
    }

    /// [`Self::size`], less for one out of view: how much its pose shows.
    pub(crate) fn attention(&self) -> Option<f32> {
        self.read().map(counts)
    }

    fn read(&self) -> Option<f32> {
        let word = self.0.load(Ordering::Relaxed);
        (word != 0).then(|| unpack(word).1)
    }

    #[cfg(test)]
    pub(crate) fn forget(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

fn unpack(word: u64) -> (u32, f32) {
    ((word >> 32) as u32, f32::from_bits(word as u32))
}

fn counts(span: f32) -> f32 {
    if span.is_sign_negative() {
        -span * OUT_OF_VIEW
    } else {
        span
    }
}

/// The time as [`Seen`] tells it: milliseconds, never 0.
pub(crate) fn now() -> u32 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    (START.get_or_init(Instant::now).elapsed().as_millis() as u32).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_view_counts_and_out_of_view_counts_less() {
        let seen = Seen::default();
        assert_eq!(seen.attention(), None, "never drawn");
        seen.note(0.4, false);
        assert_eq!((seen.size(), seen.attention()), (Some(0.4), Some(0.1)));
        seen.note(0.2, true);
        assert_eq!(seen.attention(), Some(0.2), "another view shows it larger");
        seen.note(0.01, true);
        assert_eq!(seen.attention(), Some(0.2), "a smaller one changes nothing");
    }
}
