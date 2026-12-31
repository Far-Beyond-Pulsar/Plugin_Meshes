//! A stored page is the page: every page, whatever its bytes, comes back
//! exactly, and bytes that are no stored page are refused without a panic.

use helio_vg_codec::{decode_page, encode_page};
use helio_vg_format::testing::{TestCluster, TestPage};
use helio_vg_format::{VertexAttr, PAGE_BYTES};

const SIZE: usize = PAGE_BYTES as usize;
/// A stored page's first byte when it is coded as streams.
const STREAMS: u8 = 1;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

type Patch = (Vec<[f32; 3]>, Vec<[u8; 16]>, Vec<[u8; 3]>);

/// A bumpy 9x9 patch of a surface at `x`, its vertices in the order its
/// triangles first name them, as the builder writes a cluster.
fn patch(x: f32) -> Patch {
    let surface = |i: usize, j: usize| {
        let p = [x + i as f32 / 8.0, j as f32 / 8.0];
        let height = (p[0] * 3.0).sin() * (p[1] * 2.0).cos() * 0.2;
        let slope = [
            (p[0] * 3.0).cos() * (p[1] * 2.0).cos() * 0.6,
            -(p[0] * 3.0).sin() * (p[1] * 2.0).sin() * 0.4,
        ];
        let attributes = VertexAttr {
            normal: [-slope[0], -slope[1], 1.0],
            tangent: [1.0, 0.0, slope[0]],
            bitangent_sign: 1.0,
            uv0: p,
            uv1: [p[1], p[0]],
            color: helio_vg_format::VertexAttr::WHITE,
            facet: 0,
        };
        ([p[0], p[1], height], attributes.encode())
    };
    let (mut positions, mut attributes, mut tris) = (Vec::new(), Vec::new(), Vec::new());
    let mut local = [[None; 9]; 9];
    for j in 0..8 {
        for i in 0..8 {
            for t in [
                [(i, j), (i + 1, j), (i + 1, j + 1)],
                [(i, j), (i + 1, j + 1), (i, j + 1)],
            ] {
                tris.push(t.map(|(i, j)| {
                    *local[j][i].get_or_insert_with(|| {
                        let (p, a) = surface(i, j);
                        positions.push(p);
                        attributes.push(a);
                        positions.len() as u8 - 1
                    })
                }));
            }
        }
    }
    (positions, attributes, tris)
}

/// A page of neighbouring patches, which share their border vertices.
fn page(patches: &[Patch], with_attributes: bool) -> Vec<u8> {
    let clusters: Vec<TestCluster> = patches
        .iter()
        .enumerate()
        .map(|(k, (positions, attributes, tris))| TestCluster {
            positions,
            tris,
            material: k as u32 % 3,
            attrs: with_attributes.then_some(attributes),
        })
        .collect();
    // The first cluster holds several parts, as a composed plant's does.
    let parts = patches
        .first()
        .map(|(p, ..)| (5, (0..p.len()).map(|v| v as u8 / 7).collect()));
    TestPage::build_with_parts(0, &clusters, &[parts]).bytes
}

fn round_trip(page: &[u8]) -> Vec<u8> {
    let stored = encode_page(page);
    assert!(
        decode_page(&stored, SIZE).unwrap() == page,
        "the page comes back exactly"
    );
    stored
}

#[test]
fn a_surface_s_page_is_stored_in_a_third_of_what_it_uses() {
    let patches: Vec<Patch> = (0..12).map(|k| patch(k as f32)).collect();
    let page = page(&patches, true);
    let stored = round_trip(&page);
    let used = SIZE - page.iter().rev().take_while(|b| **b == 0).count();
    assert_eq!(stored[0], STREAMS);
    assert!(stored.len() * 3 < used, "{} of {used} bytes", stored.len());
}

/// What the streams cannot describe is stored as it is.
#[test]
fn any_page_comes_back() {
    let mut rng = Rng(7);
    round_trip(&vec![0; SIZE]);
    round_trip(&page(&[patch(0.0)], true));
    // No attributes: not the stride the streams read.
    round_trip(&page(&[patch(0.0)], false));
    round_trip(&(0..SIZE).map(|_| rng.next() as u8).collect::<Vec<_>>());
    // Vertices no triangle names in order.
    let (positions, attributes, tris) = patch(0.0);
    round_trip(&page(
        &[(positions, attributes, tris.into_iter().rev().collect())],
        true,
    ));
    // Attributes that are no tangent frame.
    let (positions, mut attributes, tris) = patch(0.0);
    attributes
        .iter_mut()
        .flatten()
        .for_each(|b| *b = rng.next() as u8);
    round_trip(&page(&[(positions, attributes, tris)], true));
    // One wrong byte anywhere the layout decides.
    let patches: Vec<Patch> = (0..3).map(|k| patch(k as f32)).collect();
    let good = page(&patches, true);
    for _ in 0..200 {
        let mut bad = good.clone();
        let at = rng.next() as usize % (SIZE / 8);
        bad[at] ^= 1 << (rng.next() % 8);
        round_trip(&bad);
    }
}

#[test]
fn a_damaged_file_is_refused_or_read_but_never_panics() {
    let patches: Vec<Patch> = (0..4).map(|k| patch(k as f32)).collect();
    let stored = encode_page(&page(&patches, true));
    for len in [0, 1, 4, 5, 6, stored.len() / 2, stored.len() - 1] {
        assert!(decode_page(&stored[..len], SIZE).is_err(), "{len} bytes");
    }
    let mut rng = Rng(11);
    // Damage under the entropy coder, so that the streams themselves lie.
    let len = u32::from_le_bytes(stored[1..5].try_into().unwrap()) as usize;
    let streams = zstd::bulk::decompress(&stored[5..], len).unwrap();
    for _ in 0..3000 {
        let mut bad = streams.clone();
        for _ in 0..1 + rng.next() % 4 {
            let at = rng.next() as usize % bad.len();
            bad[at] = rng.next() as u8;
        }
        let mut file = stored[..5].to_vec();
        file.extend(zstd::bulk::compress(&bad, 1).unwrap());
        if let Ok(page) = decode_page(&file, SIZE) {
            assert_eq!(page.len(), SIZE);
        }
    }
}
