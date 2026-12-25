//! GPU -> CPU page feedback: for every page the traversal wanted, in the pool
//! or not, how large an error shows on screen without it.
//!
//! The buffer holds, for every [`BLOCK_PAGES`] global pages, [`BLOCK_WORDS`] words. The first 16
//! have [`CLASSES`] bits a page, two pages to a word: bit `k` is set when something wanted the page
//! at error class `k`, and the highest set bit is the page's demand. The last has a bit a page:
//! something outside the view would have wanted it (`VgCullConfig::ask_in_view`). Every page has its place, so no
//! request is ever lost to a full list. The host clears the buffer whenever it
//! has copied it. Mirrored by `shaders/vg_stream_feedback.wgsl`.

/// Error classes, half an octave apart (`vg_error_class` in the shader).
pub const CLASSES: u32 = 16;

/// Pages that share a block of the buffer, and its words.
pub const BLOCK_PAGES: u32 = 32;
pub const BLOCK_WORDS: u32 = 17;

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
            words: page_capacity.div_ceil(BLOCK_PAGES).max(1) * BLOCK_WORDS,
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
    /// Pages nothing wanted that something outside the view would have.
    pub left_out: u32,
}

/// Decode a readback of the whole feedback buffer. Ids at or past `page_count`
/// are dropped.
pub fn decode(words: &[u32], page_count: u32) -> Feedback {
    let mut out = Feedback::default();
    for (block, words) in words.chunks_exact(BLOCK_WORDS as usize).enumerate() {
        let (classes, outside) = words.split_at(BLOCK_WORDS as usize - 1);
        let first = block as u32 * BLOCK_PAGES;
        let mut left_out = outside[0];
        for (i, &word) in classes.iter().enumerate() {
            if word == 0 {
                continue;
            }
            for half in 0..2 {
                let bits = (word >> (half * CLASSES)) & 0xffff;
                let place = i as u32 * 2 + half;
                if bits != 0 && first + place < page_count {
                    out.wanted.push((first + place, bits.ilog2() as u8));
                    left_out &= !(1 << place);
                }
            }
        }
        let held = page_count.saturating_sub(first);
        if held < BLOCK_PAGES {
            left_out &= (1 << held) - 1;
        }
        out.left_out += left_out.count_ones();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_takes_the_largest_error_of_each_page() {
        let layout = FeedbackLayout::new(7);
        assert_eq!((layout.words, FeedbackLayout::new(33).words), (17, 34));
        let mut words = vec![0u32; layout.words as usize];
        words[0] = 0b1; // page 0: a prefetch
        words[1] = (1 << 3 | 1 << 1) << 16; // page 3: classes 1 and 3
        words[3] = 1 << 15 | 1 << 16; // page 6, and page 7 past the count
        assert_eq!(decode(&words, 7).wanted, vec![(0, 0), (3, 3), (6, 15)]);
        assert_eq!(decode(&[], 7), Feedback::default());
        // Asked for from outside the view: page 3 is wanted all the same, 7 is past the count.
        words[16] = 1 << 2 | 1 << 3 | 1 << 7;
        assert_eq!(decode(&words, 7).left_out, 1);
        // The second block starts at page 32.
        let mut words = vec![0u32; 34];
        (words[17], words[33]) = (1 << 18, 0b10 | 1 << 31);
        assert_eq!(
            decode(&words, 64),
            Feedback {
                wanted: vec![(33, 2)],
                left_out: 1
            }
        );
    }

    #[test]
    fn classes_are_half_octaves_of_the_threshold() {
        for (ratio, class) in [
            (0.0, 0),
            (1.0, 0),
            (1.01, 1),
            (1.42, 2),
            (2.01, 3),
            (1e30, 15),
        ] {
            assert_eq!(error_class(ratio), class, "{ratio}");
        }
        for class in 1..CLASSES as u8 {
            assert_eq!(error_class(class_error(class) * 1.01), class);
        }
        assert_eq!(error_class(f32::NAN), 0);
        assert_eq!(error_class(f32::INFINITY), 15);
    }
}
