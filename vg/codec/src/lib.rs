//! How a page of a `.vgeo` is stored: the page the GPU reads
//! (`helio_vg_format`, 128 KiB with its unused tail), coded without loss.
//!
//! The GPU layout is made for random access from a shader: fixed 16-byte
//! attribute records, one byte an index, positions in a bit width a cluster.
//! On disk a page is read whole, so what its neighbours already say is taken
//! out first and an entropy coder (zstd) packs what is left:
//!
//! - **Offsets** and everything else the page's layout decides (the header,
//!   a cluster's stream offsets, its lattice anchor and bit widths, padding)
//!   are not stored: [`decode_page`] lays the page out again.
//! - **Triangles** name the edge they share with a recent triangle of their
//!   cluster (a short queue) and their third vertex, usually the next new one.
//! - **Vertices** another cluster of the page already holds (a cluster border,
//!   or a coarser level that kept the vertex) are a reference to it.
//! - **Positions** and UVs are what is left of a parallelogram prediction
//!   across that shared edge; normals, of the edge's; a normal's z of its x
//!   and y; a tangent is its turn from a neighbour's in the plane of the
//!   normal, one number.
//! - The **joints** that move a skinned vertex are those that move the vertex
//!   it is predicted from, its weights the change from that one's.
//! - The rest goes in **byte planes**, one stream a byte of a field, so the
//!   entropy coder sees like values together.
//!
//! Every prediction is made in integers, or in f32 with the operations IEEE
//! 754 rounds exactly (no trigonometry), so a page decodes to the same bytes
//! on every platform. [`encode_page`] decodes what it wrote and stores a page
//! it cannot reproduce (another attribute stride, vertices out of order)
//! as its plain bytes under the same entropy coder.
//!
//! How others do it: another engine's virtual meshes store triangle strips with
//! referenced vertices from parent pages, predicted positions and attributes
//! in byte planes, then its package compressor (Oodle), and transcode on the
//! GPU; meshoptimizer's `clusterlod` demos quantize and use its vertex and
//! index codecs, then zstd or LZ4. This is the same decomposition decoded on
//! the loading threads, exact rather than re-quantized.

mod page;

use page::Extra;

/// A stored page: the coding, then the coded bytes.
const PLAIN: u8 = 0;
const STREAMS: u8 = 1;
/// The streams of a skinned page, which has a few more.
const SKINNED_STREAMS: u8 = 2;
/// The streams of a painted page, which has the colours' too.
const COLORED_STREAMS: u8 = 3;

/// zstd's level for a stored page. The planes are nearly free of repeats, so
/// levels above it find nothing more and cost a cook's time.
const LEVEL: i32 = 9;

/// The triangles of a cluster in the order, and each turned the way, that a
/// page stores in the fewest bytes: every one shares the youngest edge it can
/// with those before it, its new corner first. The builder writes clusters in
/// this order; the winding stays.
pub fn walk(tris: &[[u32; 3]]) -> Vec<[u32; 3]> {
    page::walk(tris)
}

/// Codes `page` (at most `PAGE_BYTES`, starting with a `PageHeader`) for a
/// file. Any bytes are accepted; a page of the builder's layout is what it is
/// good at.
pub fn encode_page(page: &[u8]) -> Vec<u8> {
    let coded = |kind: u8, bytes: &[u8]| {
        let mut out = vec![kind];
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend(zstd::bulk::compress(bytes, LEVEL).expect("compressing a page in memory"));
        out
    };
    if let Some((streams, extra)) = page::split(page) {
        if page::join(&streams, extra, page.len()).as_deref() == Ok(page) {
            let kind = match extra {
                Extra::None => STREAMS,
                Extra::Skin => SKINNED_STREAMS,
                Extra::Color => COLORED_STREAMS,
            };
            return coded(kind, &streams);
        }
    }
    let used = page.len() - page.iter().rev().take_while(|b| **b == 0).count();
    coded(PLAIN, &page[..used])
}

/// The page [`encode_page`] coded, `page_bytes` long.
pub fn decode_page(stored: &[u8], page_bytes: usize) -> Result<Vec<u8>, String> {
    let (kind, len, coded) = match stored {
        [kind, a, b, c, d, coded @ ..] => {
            (*kind, u32::from_le_bytes([*a, *b, *c, *d]) as usize, coded)
        }
        _ => return Err("vgeo: stored page truncated".into()),
    };
    // No stream is longer than what it says; a page's streams never are.
    if len > page_bytes * 2 {
        return Err("vgeo: stored page too long".into());
    }
    let bytes =
        zstd::bulk::decompress(coded, len).map_err(|e| format!("vgeo: stored page: {e}"))?;
    if bytes.len() != len {
        return Err("vgeo: stored page truncated".into());
    }
    match kind {
        PLAIN if len <= page_bytes => {
            let mut page = bytes;
            page.resize(page_bytes, 0);
            Ok(page)
        }
        STREAMS => page::join(&bytes, Extra::None, page_bytes),
        SKINNED_STREAMS => page::join(&bytes, Extra::Skin, page_bytes),
        COLORED_STREAMS => page::join(&bytes, Extra::Color, page_bytes),
        _ => Err("vgeo: stored page of an unknown coding".into()),
    }
}
