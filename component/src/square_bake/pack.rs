//! Where the baked charts go in the atlas, and its images.

use std::sync::Arc;

use super::atlas::{Chart, Charts, GUTTER, Place, Uses, Want};
use super::{Atlas, Image};

pub(super) struct Packed {
    pub width: u32,
    pub height: u32,
    pub at: Vec<[u32; 2]>,
}

/// Charts of `sizes` in rows, tallest first, in the smallest powers of two up
/// to `max`.
pub(super) fn pack(sizes: &[[u32; 2]], max: u32) -> Option<Packed> {
    let max = if max.is_power_of_two() {
        max
    } else {
        max.next_power_of_two() / 2
    };
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| {
        let [width, height] = sizes[i];
        (std::cmp::Reverse((height, width)), i)
    });
    let area: u64 = sizes
        .iter()
        .map(|&[width, height]| u64::from(width) * u64::from(height))
        .sum();
    let widest = sizes.iter().map(|s| s[0]).max().unwrap_or(1);
    let side = (area as f64).sqrt().ceil().min(f64::from(u32::MAX / 2)) as u32;
    let mut width = side.max(widest).max(4).next_power_of_two();
    while width <= max {
        let mut at = vec![[0; 2]; sizes.len()];
        let (mut x, mut y, mut row) = (0u32, 0u32, 0u32);
        for &i in &order {
            let [wide, high] = sizes[i];
            if x + wide > width {
                (x, y, row) = (0, y + row, 0);
            }
            at[i] = [x, y];
            x += wide;
            row = row.max(high);
        }
        let height = (y + row).max(4).next_power_of_two();
        if height <= max {
            return Some(Packed { width, height, at });
        }
        width *= 2;
    }
    None
}

pub(super) fn place(
    wants: &[Want],
    uses: &Uses,
    charts: &[Chart],
    of_want: &[usize],
    packed: &Packed,
    normal: bool,
    glows: bool,
) -> Charts {
    let size = [packed.width as f32, packed.height as f32];
    let place = |want: usize| {
        let chart = of_want[want];
        let [x, y] = packed.at[chart];
        let corner = [x + GUTTER, y + GUTTER];
        let inner = [charts[chart].width, charts[chart].height].map(|s| s - 2 * GUTTER);
        Place {
            low: wants[want].low,
            size: wants[want].size,
            at: std::array::from_fn(|a| corner[a] as f32 / size[a]),
            span: std::array::from_fn(|a| inner[a] as f32 / size[a]),
        }
    };
    let places = uses
        .iter()
        .map(|(&look, sections)| {
            let sections = sections.iter();
            let sections = sections.map(|s| s.iter().map(|&w| place(w)).collect());
            (look, sections.collect())
        })
        .collect();
    Charts {
        textures: Some(images(charts, packed, normal, glows)),
        places,
        side: packed.width.max(packed.height),
    }
}

/// The textures of the charts where they were put.
pub(super) fn images(charts: &[Chart], packed: &Packed, normal: bool, glows: bool) -> Atlas {
    let image = |layer: usize| Arc::new(compose(charts, packed, layer));
    Atlas {
        base_color: image(0),
        normal: normal.then(|| image(1)),
        orm: image(2),
        emissive: glows.then(|| image(3)),
    }
}

/// One layer of the charts where they were put. What no chart covers has
/// their mean, so that small mips are not darkened by it.
fn compose(charts: &[Chart], packed: &Packed, layer: usize) -> Image {
    let mut sum = [0u64; 4];
    let mut count = 0u64;
    for texel in charts.iter().flat_map(|c| &c.texels) {
        for (sum, &value) in sum.iter_mut().zip(&texel[layer]) {
            *sum += u64::from(value);
        }
        count += 1;
    }
    let mean = sum.map(|s| (s / count.max(1)) as u8);
    let mut rgba = mean.repeat(packed.width as usize * packed.height as usize);
    for (chart, &[x, y]) in charts.iter().zip(&packed.at) {
        for (row, texels) in chart.texels.chunks(chart.width as usize).enumerate() {
            let start = ((y as usize + row) * packed.width as usize + x as usize) * 4;
            for (column, texel) in texels.iter().enumerate() {
                rgba[start + column * 4..][..4].copy_from_slice(&texel[layer]);
            }
        }
    }
    Image {
        width: packed.width,
        height: packed.height,
        rgba,
    }
}
