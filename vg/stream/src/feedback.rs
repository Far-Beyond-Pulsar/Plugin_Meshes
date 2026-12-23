//! GPU -> CPU page feedback: for every page the traversal wanted, in the pool
//! or not, how large an error shows on screen without it.
//!
//! The buffer holds [`CLASSES`] bits per global page, two pages to a word: bit
//! `k` is set when something wanted the page at error class `k`, and the
//! highest set bit is the page's demand. Every page has its place, so no
//! request is ever lost to a full list. The host clears the buffer whenever it
//! has copied it. Mirrored by `shaders/vg_stream_feedback.wgsl`.

/// Error classes, half an octave apart (`vg_error_class` in the shader).
pub const CLASSES: u32 = 16;

/// The smallest class the cut acts on. Class 0 is a prefetch: the error is
/// still below the threshold.
pub const CLASS_NEEDED: u8 = 1;

/// The class of an error that is `ratio` times the threshold it may reach.
pub fn error_class(ratio: f32) -> u8 {
    if ratio > 1.0 {
        ((2.0 * ratio.min(1.0e6).log2()) as u32 + 1).min(CLASSES - 1) as u8
    } else {
        0
    }
}

/// The smallest error of `class`, as a multiple of the threshold (class 0: 0).
/// The last class holds everything above it.
pub fn class_error(class: u8) -> f32 {
    if class == 0 {
        0.0
    } else {
        2f32.powf(f32::from(class - 1) * 0.5)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedbackLayout {
    pub words: u32,
}

impl FeedbackLayout {
    pub fn new(page_capacity: u32) -> Self {
        Self {
            words: page_capacity.div_ceil(2).max(1),
        }
    }
    pub fn total_bytes(&self) -> u64 {
        u64::from(self.words) * 4
    }
}

/// Decoded feedback of one readback.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Feedback {
    /// Every page wanted, with its error class (ascending page id).
    pub wanted: Vec<(u32, u8)>,
}

/// Decode a readback of the whole feedback buffer. Ids at or past `page_count`
/// are dropped.
pub fn decode(words: &[u32], page_count: u32) -> Feedback {
    let mut wanted = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        if word == 0 {
            continue;
        }
        for half in 0..2 {
            let bits = (word >> (half * CLASSES)) & 0xffff;
            let page = i as u32 * 2 + half;
            if bits != 0 && page < page_count {
                wanted.push((page, bits.ilog2() as u8));
            }
        }
    }
    Feedback { wanted }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_takes_the_largest_error_of_each_page() {
        let layout = FeedbackLayout::new(7);
        assert_eq!(layout.words, 4);
        let mut words = vec![0u32; layout.words as usize];
        words[0] = 0b1; // page 0: a prefetch
        words[1] = (1 << 3 | 1 << 1) << 16; // page 3: classes 1 and 3
        words[3] = 1 << 15 | 1 << 16; // page 6, and page 7 past the count
        assert_eq!(decode(&words, 7).wanted, vec![(0, 0), (3, 3), (6, 15)]);
        assert_eq!(decode(&[], 7), Feedback::default());
    }

    #[test]
    fn classes_are_half_octaves_of_the_threshold() {
        for (ratio, class) in [(0.0, 0), (1.0, 0), (1.01, 1), (1.42, 2), (2.01, 3), (1e30, 15)] {
            assert_eq!(error_class(ratio), class, "{ratio}");
        }
        for class in 1..CLASSES as u8 {
            assert_eq!(error_class(class_error(class) * 1.01), class);
        }
        assert_eq!(error_class(f32::NAN), 0);
        assert_eq!(error_class(f32::INFINITY), 15);
    }
}
