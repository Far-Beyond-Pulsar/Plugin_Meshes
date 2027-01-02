//! A page as streams of like bytes ([`split`]) and back ([`join`]).

use std::collections::HashMap;

use helio_vg_format::skin::{self, Influences, INFLUENCES, WEIGHT_ONE};
use helio_vg_format::{
    GpuCluster, GpuClusterBounds, PageHeader, ATTR_STRIDE, CLUSTER_MAX_VERTS,
    POS_BLOCK_HEADER_WORDS,
};

const RECORD: usize = std::mem::size_of::<GpuCluster>();
const RECORD_WORDS: usize = RECORD / 4;
const BOUNDS: usize = std::mem::size_of::<GpuClusterBounds>();
const HEADER: usize = std::mem::size_of::<PageHeader>();
const STRIDE: usize = ATTR_STRIDE as usize;
/// Words of a cluster record the layout decides: its stream offsets.
const OFFSET_WORDS: [usize; 2] = [12, 13];

/// Edges a triangle may share with the ones before it, by age.
const EDGES: usize = 64;
/// A triangle that shares none of them.
const NO_EDGE: u8 = 255;

/// A turn of a tangent in the plane of its normal, in this many steps.
const TURN_STEPS: f32 = 1024.0;

/// The streams, in the order they are stored: each a run of like bytes.
/// `Pairs` hold a 16-bit value's low bytes, then its high ones.
#[derive(Clone, Copy)]
#[repr(usize)]
enum Stream {
    /// Cluster records without their offsets, bounds: planes.
    Records,
    Bounds,
    /// A triangle's shared edge, then the vertices it names.
    Edge,
    Corner,
    /// A vertex: whether the page holds it already, which one.
    Known,
    ReferenceLow,
    ReferenceHigh,
    /// Three bytes an axis.
    Position,
    Normal = Stream::Position as usize + 9,
    /// The rest of the normal's word, the tangent's sign byte.
    Spare = Stream::Normal as usize + 3,
    Turn = Stream::Spare as usize + 2,
    Tangent = Stream::Turn as usize + 2,
    Uv = Stream::Tangent as usize + 3,
    /// The parts of a composed plant's vertices.
    Part = Stream::Uv as usize + 8,
    /// Of a skinned page, stored only for one: what names each joint of a vertex
    /// ([`split_moved`]), the joints named outright, the weights after the first.
    Joint,
    JointLow,
    JointHigh,
    Weight,
    /// Of a painted page, stored only for one: the colours' bytes.
    Color = Stream::Weight as usize + INFLUENCES - 1,
    Count = Stream::Color as usize + 4,
}

const STREAMS: usize = Stream::Count as usize;

/// The streams that hold a byte of every vertex the page has not met before:
/// they are read together, a row a vertex.
const FRESH: std::ops::Range<usize> = Stream::Position as usize..Stream::Part as usize;
/// Where `stream` is in such a row.
const fn column(stream: Stream) -> usize {
    stream as usize - FRESH.start
}
const POSITION: usize = column(Stream::Position);
const NORMAL: usize = column(Stream::Normal);
const SPARE: usize = column(Stream::Spare);
const TURN: usize = column(Stream::Turn);
const TANGENT: usize = column(Stream::Tangent);
const UV: usize = column(Stream::Uv);

/// The vertices a page holds, each as its bytes in the [`FRESH`] streams.
fn rows(streams: &[&[u8]; STREAMS]) -> Result<Vec<[u8; FRESH.end - FRESH.start]>, String> {
    let count = streams[FRESH.start].len();
    let mut rows = vec![[0; FRESH.end - FRESH.start]; count];
    for (k, stream) in streams[FRESH].iter().enumerate() {
        if stream.len() != count {
            return Err(ended());
        }
        for (row, byte) in rows.iter_mut().zip(*stream) {
            row[k] = *byte;
        }
    }
    Ok(rows)
}

/// A joint its predictor does not have.
const OTHER_JOINT: u8 = INFLUENCES as u8;
/// No further joint.
const NO_JOINT: u8 = OTHER_JOINT + 1;

/// What a page's vertices have besides their records, which decides its streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extra {
    None,
    /// Joints ([`GpuCluster::FLAG_SKINNED`]).
    Skin,
    /// Colours ([`GpuCluster::FLAG_COLORED`]).
    Color,
}

/// The streams a page has.
fn streams(extra: Extra) -> impl Iterator<Item = usize> + Clone {
    let own = match extra {
        Extra::None => 0..0,
        Extra::Skin => Stream::Joint as usize..Stream::Color as usize,
        Extra::Color => Stream::Color as usize..STREAMS,
    };
    (0..Stream::Joint as usize).chain(own)
}

/// A vertex as the predictions read it.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct Vertex {
    lattice: [i32; 3],
    attributes: [u8; STRIDE],
    moved: Influences,
    /// The bytes of its colour; zero in a page without.
    color: [u8; 4],
}

/// What the first vertex of a cluster is predicted from.
const NO_VERTEX: Vertex = Vertex {
    lattice: [0; 3],
    attributes: [0; STRIDE],
    moved: Influences {
        joints: [0; INFLUENCES],
        weights: [0; INFLUENCES],
    },
    color: [0; 4],
};

impl Vertex {
    fn uv(&self, k: usize) -> u16 {
        u16::from_le_bytes([self.attributes[8 + 2 * k], self.attributes[9 + 2 * k]])
    }
}

/// What a new vertex is predicted from.
#[derive(Clone, Copy)]
enum From<'a> {
    /// The ends of the edge its triangle shares, and the vertex across it.
    Edge([&'a Vertex; 3]),
    /// A vertex near it.
    Near(&'a Vertex),
}

impl From<'_> {
    fn position(&self, axis: usize) -> i32 {
        match self {
            Self::Edge([a, b, c]) => a.lattice[axis]
                .wrapping_add(b.lattice[axis])
                .wrapping_sub(c.lattice[axis]),
            Self::Near(v) => v.lattice[axis],
        }
    }

    fn normal(&self, k: usize) -> i32 {
        let byte = |v: &Vertex| i32::from(v.attributes[k] as i8);
        match self {
            Self::Edge([a, b, _]) => (byte(a) + byte(b)) >> 1,
            Self::Near(v) => byte(v),
        }
    }

    fn uv(&self, k: usize) -> u16 {
        match self {
            Self::Edge([a, b, c]) => a.uv(k).wrapping_add(b.uv(k)).wrapping_sub(c.uv(k)),
            Self::Near(v) => v.uv(k),
        }
    }

    fn near(&self) -> &Vertex {
        match self {
            Self::Edge([a, ..]) | Self::Near(a) => a,
        }
    }
}

/// `v` to the nearest whole number, halves away from zero: `f32::round` for the small
/// numbers of this file, without the library call it is where the target has no
/// instruction for it.
#[inline]
fn nearest(v: f32) -> i32 {
    let whole = v as i32;
    let rest = v - whole as f32;
    whole + i32::from(rest >= 0.5) - i32::from(rest <= -0.5)
}

/// The magnitude a unit normal's z has beside `x` and `y` (snorm8).
fn normal_z(x: i32, y: i32) -> i32 {
    nearest(((127 * 127 - x * x - y * y).max(0) as f32).sqrt())
}

/// A tangent frame around `normal`, its first axis `near`'s tangent turned
/// into the plane: what a tangent's turn is measured in. Only operations IEEE
/// 754 rounds exactly.
fn turn_frame(normal: [i32; 3], near: &Vertex) -> [[f32; 3]; 2] {
    let unit = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        (l > 1e-3).then(|| v.map(|c| c / l))
    };
    let n = unit(normal.map(|c| c as f32)).unwrap_or([0.0, 0.0, 1.0]);
    let flat = |t: [f32; 3]| {
        let d = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
        unit([t[0] - n[0] * d, t[1] - n[1] * d, t[2] - n[2] * d])
    };
    let t = [4, 5, 6].map(|k| f32::from(near.attributes[k] as i8) / 127.0);
    let axis = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = flat(t).or_else(|| flat(axis)).unwrap_or([1.0, 0.0, 0.0]);
    let w = [
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    ];
    [u, w]
}

/// The tangent `turn` steps round `frame` (snorm8), its direction walked
/// along a square rather than a circle, which needs no trigonometry.
fn turned(frame: &[[f32; 3]; 2], turn: i32) -> [i32; 3] {
    let d = turn as f32 * (4.0 / TURN_STEPS);
    let (x, y) = if d > 1.0 {
        (1.0 - d, 2.0 - d)
    } else if d < -1.0 {
        (1.0 + d, -2.0 - d)
    } else {
        (1.0 - d.abs(), d)
    };
    let l = (x * x + y * y).sqrt();
    let (x, y) = (x / l * 127.0, y / l * 127.0);
    [0, 1, 2].map(|k| nearest(frame[0][k] * x + frame[1][k] * y))
}

/// The turn nearest to `tangent` (snorm8).
fn turn_of(frame: &[[f32; 3]; 2], tangent: [i32; 3]) -> i32 {
    let along = |a: &[f32; 3]| {
        tangent[0] as f32 * a[0] + tangent[1] as f32 * a[1] + tangent[2] as f32 * a[2]
    };
    let (x, y) = (along(&frame[0]), along(&frame[1]));
    let s = x.abs() + y.abs();
    if s < 1.0 {
        return 0;
    }
    let (x, y) = (x / s, y / s);
    let d = if x >= 0.0 {
        y
    } else if y >= 0.0 {
        2.0 - y
    } else {
        -2.0 - y
    };
    nearest(d * (TURN_STEPS / 4.0))
}

fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn unzigzag(v: u32) -> i32 {
    (v >> 1) as i32 ^ -((v & 1) as i32)
}

/// The recent edges of a cluster's triangles, each with the vertex its
/// triangle has across it.
struct Edges<V> {
    /// Directed as the triangle that brought it winds, so a neighbour names it
    /// the other way round.
    ring: [[V; 3]; EDGES],
    next: usize,
}

impl<V: Copy + Default + PartialEq> Edges<V> {
    fn new() -> Self {
        Self {
            ring: [[V::default(); 3]; EDGES],
            next: 0,
        }
    }

    fn push(&mut self, edge: [V; 3]) {
        self.ring[self.next % EDGES] = edge;
        self.next += 1;
    }

    /// The edge pushed `age` pushes ago.
    fn at(&self, age: usize) -> [V; 3] {
        self.ring[(self.next + EDGES - 1 - age) % EDGES]
    }

    /// The youngest edge `triangle` shares, and which of its corners is across
    /// it.
    fn shared(&self, t: [V; 3]) -> Option<(usize, usize)> {
        (0..self.next.min(EDGES)).find_map(|age| {
            let [a, b, _] = self.at(age);
            (0..3)
                .find(|&k| t[(k + 1) % 3] == b && t[(k + 2) % 3] == a)
                .map(|k| (age, k))
        })
    }

    /// Adds a triangle's edges, all but the one across `corner`.
    fn add(&mut self, t: [V; 3], shared: Option<usize>) {
        for k in 0..3 {
            if shared != Some(k) {
                self.push([t[(k + 1) % 3], t[(k + 2) % 3], t[k]]);
            }
        }
    }
}

/// See [`crate::walk`].
pub fn walk(tris: &[[u32; 3]]) -> Vec<[u32; 3]> {
    // Each triangle under each of its edges, as a neighbour across it asks.
    let mut across: Vec<([u32; 2], u32, u32)> = (0u32..)
        .zip(tris)
        .flat_map(|(i, t)| (0..3).map(move |k| ([t[(k + 2) % 3], t[(k + 1) % 3]], i, k as u32)))
        .collect();
    across.sort_unstable();
    let mut taken = vec![false; tris.len()];
    let mut edges = Edges::new();
    let mut out = Vec::with_capacity(tris.len());
    let mut first = 0;
    while out.len() < tris.len() {
        let next = (0..edges.next.min(EDGES)).find_map(|age| {
            let [a, b, _] = edges.at(age);
            let from = across.partition_point(|(edge, ..)| *edge < [a, b]);
            across[from..]
                .iter()
                .take_while(|(edge, ..)| *edge == [a, b])
                .find(|(_, i, _)| !taken[*i as usize])
                .map(|&(_, i, k)| (i as usize, k as usize))
        });
        let (i, k) = next.unwrap_or_else(|| {
            while taken[first] {
                first += 1;
            }
            (first, 0)
        });
        taken[i] = true;
        let t = [0, 1, 2].map(|corner| tris[i][(k + corner) % 3]);
        edges.add(t, next.map(|_| 0));
        out.push(t);
    }
    out
}

/// A page's vertices so far, for the references of the ones it repeats.
#[derive(Default)]
struct Seen {
    index: HashMap<Vertex, u32>,
    all: Vec<Vertex>,
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn pad4(n: usize) -> usize {
    n.next_multiple_of(4)
}

/// The streams of `page` and what else its vertices have, or `None` when it does not have the
/// layout they describe (the caller checks the rest by joining them again).
pub fn split(page: &[u8]) -> Option<(Vec<u8>, Extra)> {
    let header: PageHeader = bytemuck::pod_read_unaligned(page.get(..HEADER)?);
    let clusters = header.cluster_count as usize;
    let mut out: [Vec<u8>; STREAMS] = std::array::from_fn(|_| Vec::new());
    let records = page.get(HEADER..HEADER + clusters * RECORD)?;
    let bounds = page.get(HEADER + clusters * RECORD..HEADER + clusters * (RECORD + BOUNDS))?;

    // Each word of a record as its change from the cluster before.
    let mut deltas = Vec::with_capacity(records.len());
    let mut before = [0u32; RECORD_WORDS];
    for record in records.chunks_exact(RECORD) {
        for (k, last) in before.iter_mut().enumerate() {
            let value = if OFFSET_WORDS.contains(&k) {
                0
            } else {
                word(record, k * 4)?
            };
            deltas.extend_from_slice(&value.wrapping_sub(*last).to_le_bytes());
            *last = value;
        }
    }
    out[Stream::Records as usize] = planes(&deltas, RECORD);
    out[Stream::Bounds as usize] = planes(bounds, BOUNDS);

    let mut seen = Seen::default();
    let mut extra = Extra::None;
    for record in records.chunks_exact(RECORD) {
        let cluster: GpuCluster = bytemuck::pod_read_unaligned(record);
        if cluster.flags & GpuCluster::FLAG_SKINNED != 0 {
            extra = Extra::Skin;
        } else if cluster.flags & GpuCluster::FLAG_COLORED != 0 {
            extra = Extra::Color;
        }
        split_cluster(page, &cluster, &mut seen, &mut out)?;
    }

    let mut all = Vec::with_capacity(page.len());
    for v in [header.version, header.page_id, header.cluster_count] {
        all.extend_from_slice(&v.to_le_bytes());
    }
    for stream in streams(extra) {
        all.extend_from_slice(&(out[stream].len() as u32).to_le_bytes());
    }
    for stream in streams(extra) {
        all.extend_from_slice(&out[stream]);
    }
    Some((all, extra))
}

fn split_cluster(
    page: &[u8],
    c: &GpuCluster,
    seen: &mut Seen,
    out: &mut [Vec<u8>; STREAMS],
) -> Option<()> {
    let (nv, nt) = (c.vert_count() as usize, c.tri_count() as usize);
    let vertices = read_vertices(page, c, nv)?;
    let index = c.index_offset as usize;
    let mut edges = Edges::new();
    let mut made = 0usize;
    for t in page.get(index..index + nt * 3)?.chunks_exact(3) {
        let t = [t[0], t[1], t[2]];
        let shared = edges.shared(t);
        out[Stream::Edge as usize].push(shared.map_or(NO_EDGE, |(age, k)| (age * 3 + k) as u8));
        for k in 0..3 {
            if shared.is_some_and(|(_, across)| across != k) {
                continue;
            }
            let v = t[k] as usize;
            // A new vertex is the next one; an older one, how far back.
            out[Stream::Corner as usize].push(made.checked_sub(v)? as u8);
            if v == made {
                let from = predictor(&vertices, made, shared.map(|(age, _)| edges.at(age)), t, k);
                split_vertex(vertices.get(v)?, from, seen, out);
                made += 1;
            }
        }
        edges.add(t, shared.map(|(_, k)| k));
    }
    if made != nv {
        return None;
    }
    if c.flags & GpuCluster::FLAG_PARTS != 0 {
        let at = index + pad4(nt * 3);
        out[Stream::Part as usize].extend_from_slice(page.get(at..at + nv)?);
    }
    Some(())
}

/// What the vertex at corner `k` of `t` is predicted from, `made` of the
/// cluster's `vertices` known.
fn predictor<'a>(
    vertices: &'a [Vertex],
    made: usize,
    shared: Option<[u8; 3]>,
    t: [u8; 3],
    k: usize,
) -> From<'a> {
    if let Some(edge) = shared {
        return From::Edge(edge.map(|v| &vertices[v as usize]));
    }
    // Its own triangle's earlier corners, else the last vertex made.
    let near = (0..k)
        .map(|j| t[j] as usize)
        .find(|&v| v < made)
        .or(made.checked_sub(1));
    From::Near(near.map_or(&NO_VERTEX, |v| &vertices[v]))
}

fn split_vertex(v: &Vertex, from: From<'_>, seen: &mut Seen, out: &mut [Vec<u8>; STREAMS]) {
    let mut push = |stream: usize, byte: u8| out[stream].push(byte);
    if let Some(&at) = seen.index.get(v) {
        push(Stream::Known as usize, 1);
        let back = seen.all.len() as u32 - at;
        push(Stream::ReferenceLow as usize, back as u8);
        push(Stream::ReferenceHigh as usize, (back >> 8) as u8);
        return;
    }
    push(Stream::Known as usize, 0);
    seen.index.insert(*v, seen.all.len() as u32);
    seen.all.push(*v);
    for axis in 0..3 {
        let left = zigzag(v.lattice[axis].wrapping_sub(from.position(axis)));
        for byte in 0..3 {
            push(
                Stream::Position as usize + axis * 3 + byte,
                (left >> (8 * byte)) as u8,
            );
        }
    }
    let snorm = |k: usize| i32::from(v.attributes[k] as i8);
    let normal = [snorm(0), snorm(1), snorm(2)];
    for k in 0..2 {
        push(
            Stream::Normal as usize + k,
            (normal[k] - from.normal(k)) as u8,
        );
    }
    let z = normal[2].abs() - normal_z(normal[0], normal[1]);
    push(
        Stream::Normal as usize + 2,
        ((z << 1) | i32::from(normal[2] < 0)) as u8,
    );
    let near = from.near();
    push(
        Stream::Spare as usize,
        v.attributes[3].wrapping_sub(near.attributes[3]),
    );
    push(
        Stream::Spare as usize + 1,
        v.attributes[7].wrapping_sub(near.attributes[7]),
    );
    let frame = turn_frame(normal, near);
    let tangent = [snorm(4), snorm(5), snorm(6)];
    let turn = turn_of(&frame, tangent);
    let left = zigzag(turn);
    push(Stream::Turn as usize, left as u8);
    push(Stream::Turn as usize + 1, (left >> 8) as u8);
    let guess = turned(&frame, turn);
    for k in 0..3 {
        push(Stream::Tangent as usize + k, (tangent[k] - guess[k]) as u8);
    }
    for k in 0..4 {
        let left = zigzag(i32::from(v.uv(k).wrapping_sub(from.uv(k)) as i16));
        push(Stream::Uv as usize + k * 2, left as u8);
        push(Stream::Uv as usize + k * 2 + 1, (left >> 8) as u8);
    }
    for k in 0..4 {
        push(
            Stream::Color as usize + k,
            v.color[k].wrapping_sub(near.color[k]),
        );
    }
    if v.moved != Influences::default() {
        split_moved(&v.moved, &near.moved, out);
    }
}

/// What moves a vertex, beside what moves the one `near` it: each joint as its place among
/// those of `near`, a weight as its change from that joint's there. The first weight is what
/// the others leave of one.
fn split_moved(moved: &Influences, near: &Influences, out: &mut [Vec<u8>; STREAMS]) {
    for k in 0..INFLUENCES {
        let (joint, weight) = (moved.joints[k], moved.weights[k]);
        if weight == 0 {
            out[Stream::Joint as usize].push(NO_JOINT);
            return;
        }
        let place = (0..INFLUENCES).find(|&n| near.weights[n] > 0 && near.joints[n] == joint);
        out[Stream::Joint as usize].push(place.map_or(OTHER_JOINT, |n| n as u8));
        if place.is_none() {
            out[Stream::JointLow as usize].push(joint as u8);
            out[Stream::JointHigh as usize].push((joint >> 8) as u8);
        }
        if k > 0 {
            let guess = place.map_or(0, |n| near.weights[n]);
            out[Stream::Weight as usize + k - 1].push(weight.wrapping_sub(guess));
        }
    }
}

fn read_vertices(page: &[u8], c: &GpuCluster, count: usize) -> Option<Vec<Vertex>> {
    let at = c.vertex_offset as usize;
    let anchor = [word(page, at)?, word(page, at + 4)?, word(page, at + 8)?];
    let packed = word(page, at + 12)?;
    let attributes = word(page, at + 16)? as usize;
    let bits = [packed & 255, (packed >> 8) & 255, (packed >> 16) & 255];
    if bits.iter().any(|b| *b > 24) {
        return None;
    }
    let stream = page.get(at + POS_BLOCK_HEADER_WORDS * 4..)?;
    let mut from = 0usize;
    let mut take = |n: u32| -> Option<u32> {
        let byte = from / 8;
        let mut window = [0u8; 8];
        let have = stream.get(byte..)?;
        let n8 = have.len().min(8);
        window[..n8].copy_from_slice(&have[..n8]);
        let v = (u64::from_le_bytes(window) >> (from % 8)) as u32 & ((1u32 << n) - 1);
        from += n as usize;
        Some(v)
    };
    let moved = if c.flags & GpuCluster::FLAG_SKINNED != 0 {
        skin::decode(page.get(attributes + count * STRIDE..)?, count)?.1
    } else {
        vec![Influences::default(); count]
    };
    let colors = if c.flags & GpuCluster::FLAG_COLORED != 0 {
        page.get(c.color_block(attributes as u32) as usize..)?
            .as_chunks::<4>()
            .0
            .get(..count)?
            .to_vec()
    } else {
        vec![[0; 4]; count]
    };
    moved
        .into_iter()
        .zip(colors)
        .enumerate()
        .map(|(v, (moved, color))| {
            let mut lattice = [0i32; 3];
            for axis in 0..3 {
                lattice[axis] = anchor[axis].wrapping_add(take(bits[axis])?) as i32;
            }
            let record = attributes + v * STRIDE;
            Some(Vertex {
                lattice,
                attributes: page.get(record..record + STRIDE)?.try_into().ok()?,
                moved,
                color,
            })
        })
        .collect()
}

/// `rows` (of `width` bytes) by column.
fn planes(rows: &[u8], width: usize) -> Vec<u8> {
    (0..width)
        .flat_map(|k| rows.iter().skip(k).step_by(width))
        .copied()
        .collect()
}

/// The streams of a page, read from their starts.
struct Reader<'a> {
    streams: [&'a [u8]; STREAMS],
    /// The [`FRESH`] ones, by vertex.
    fresh: std::slice::Iter<'a, [u8; FRESH.end - FRESH.start]>,
}

impl Reader<'_> {
    #[inline]
    fn next(&mut self, stream: usize) -> Result<u8, String> {
        let (first, rest) = self.streams[stream].split_first().ok_or_else(ended)?;
        self.streams[stream] = rest;
        Ok(*first)
    }

    #[inline]
    fn next2(&mut self, stream: usize) -> Result<u32, String> {
        Ok(u32::from(self.next(stream)?) | u32::from(self.next(stream + 1)?) << 8)
    }
}

fn ended() -> String {
    "vgeo: stored page ends early".into()
}

/// The page, `page_bytes` long, whose [`split`] is `stored`, with what else its
/// vertices have.
pub fn join(stored: &[u8], extra: Extra, page_bytes: usize) -> Result<Vec<u8>, String> {
    let head = |k: usize| word(stored, k * 4).ok_or_else(ended);
    let (version, page_id, cluster_count) = (head(0)?, head(1)?, head(2)?);
    let clusters = cluster_count as usize;
    let mut at = (3 + streams(extra).count()) * 4;
    let mut read: [&[u8]; STREAMS] = [&[]; STREAMS];
    for (k, stream) in streams(extra).enumerate() {
        let len = head(3 + k)? as usize;
        read[stream] = at
            .checked_add(len)
            .and_then(|end| stored.get(at..end))
            .ok_or_else(ended)?;
        at += len;
    }
    let tables = clusters
        .checked_mul(RECORD + BOUNDS)
        .and_then(|n| n.checked_add(HEADER))
        .filter(|n| *n <= page_bytes)
        .ok_or_else(ended)?;
    let (records, bounds) = (
        read[Stream::Records as usize],
        read[Stream::Bounds as usize],
    );
    if records.len() != clusters * RECORD || bounds.len() != clusters * BOUNDS {
        return Err(ended());
    }

    let fresh = rows(&read)?;
    let mut reader = Reader {
        streams: read,
        fresh: fresh.iter(),
    };

    let mut page = vec![0u8; page_bytes];
    for row in 0..clusters {
        for k in 0..BOUNDS {
            page[HEADER + clusters * RECORD + row * BOUNDS + k] = bounds[k * clusters + row];
        }
    }
    let mut cluster_records = vec![GpuCluster::default(); clusters];
    let mut before = [0u32; RECORD_WORDS];
    for (row, record) in cluster_records.iter_mut().enumerate() {
        for (k, last) in before.iter_mut().enumerate() {
            let left =
                u32::from_le_bytes([0, 1, 2, 3].map(|b| records[(k * 4 + b) * clusters + row]));
            *last = last.wrapping_add(left);
        }
        *record = bytemuck::cast(before);
    }

    // Where the streams lie: positions take what their values need, so they
    // are laid out as the clusters are read; attributes and indices follow.
    let mut positions: Vec<u8> = Vec::with_capacity(page_bytes / 4);
    let mut attributes: Vec<u8> = Vec::with_capacity(page_bytes / 2);
    let mut indices: Vec<u8> = Vec::with_capacity(page_bytes / 4);
    let mut attribute_words = Vec::with_capacity(clusters);
    let mut all: Vec<Vertex> = Vec::new();
    let mut moved: Vec<Influences> = Vec::new();
    let mut vertices: Vec<Vertex> = Vec::with_capacity(CLUSTER_MAX_VERTS as usize);
    for record in &mut cluster_records {
        record.vertex_offset = positions.len() as u32;
        record.index_offset = indices.len() as u32;
        attribute_words.push(attributes.len());
        vertices.clear();
        join_triangles(&mut reader, record, &mut all, &mut vertices, &mut indices)?;
        write_positions(&vertices, &mut positions);
        for v in &vertices {
            attributes.extend_from_slice(&v.attributes);
        }
        if record.flags & GpuCluster::FLAG_COLORED != 0 {
            for v in &vertices {
                attributes.extend_from_slice(&v.color);
            }
        }
        if record.flags & GpuCluster::FLAG_SKINNED != 0 {
            moved.clear();
            moved.extend(vertices.iter().map(|v| v.moved));
            let block =
                skin::encode(&moved).ok_or("vgeo: stored page has a cluster of too many joints")?;
            attributes.extend_from_slice(&block);
        }
    }
    let position_offset = tables;
    let attribute_offset = position_offset + positions.len();
    let index_offset = attribute_offset + attributes.len();
    if index_offset + indices.len() > page_bytes {
        return Err("vgeo: stored page overflows a page".into());
    }
    for (record, attribute) in cluster_records.iter_mut().zip(&attribute_words) {
        let block = record.vertex_offset as usize;
        positions[block + 16..block + 20]
            .copy_from_slice(&((attribute_offset + attribute) as u32).to_le_bytes());
        record.vertex_offset += position_offset as u32;
        record.index_offset += index_offset as u32;
    }
    let header = PageHeader {
        magic: helio_vg_format::PAGE_MAGIC,
        version,
        page_id,
        cluster_count,
        clusters_offset: HEADER as u32,
        position_stream_offset: position_offset as u32,
        attribute_stream_offset: attribute_offset as u32,
        index_stream_offset: index_offset as u32,
    };
    page[..HEADER].copy_from_slice(bytemuck::bytes_of(&header));
    page[HEADER..HEADER + clusters * RECORD]
        .copy_from_slice(bytemuck::cast_slice(&cluster_records));
    page[position_offset..attribute_offset].copy_from_slice(&positions);
    page[attribute_offset..index_offset].copy_from_slice(&attributes);
    page[index_offset..index_offset + indices.len()].copy_from_slice(&indices);
    Ok(page)
}

fn join_triangles(
    reader: &mut Reader<'_>,
    c: &GpuCluster,
    all: &mut Vec<Vertex>,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u8>,
) -> Result<(), String> {
    let bad = || "vgeo: stored page names a vertex it does not hold".to_string();
    let extra = if c.flags & GpuCluster::FLAG_SKINNED != 0 {
        Extra::Skin
    } else if c.flags & GpuCluster::FLAG_COLORED != 0 {
        Extra::Color
    } else {
        Extra::None
    };
    let mut edges = Edges::new();
    for _ in 0..c.tri_count() {
        let code = reader.next(Stream::Edge as usize)?;
        let mut t = [0u8; 3];
        let shared = (code != NO_EDGE).then_some((code as usize / 3, code as usize % 3));
        let edge = match shared {
            Some((age, k)) if age < EDGES.min(edges.next) => {
                let edge = edges.at(age);
                t[(k + 1) % 3] = edge[1];
                t[(k + 2) % 3] = edge[0];
                Some(edge)
            }
            Some(_) => return Err(bad()),
            None => None,
        };
        for k in 0..3 {
            if shared.is_some_and(|(_, across)| across != k) {
                continue;
            }
            let back = reader.next(Stream::Corner as usize)? as usize;
            let made = vertices.len();
            let v = made.checked_sub(back).ok_or_else(bad)?;
            t[k] = v as u8;
            if v == made {
                if made >= CLUSTER_MAX_VERTS as usize {
                    return Err(bad());
                }
                let from = predictor(vertices, made, edge, t, k);
                let vertex = join_vertex(reader, from, extra, all)?;
                vertices.push(vertex);
            }
        }
        edges.add(t, shared.map(|(_, k)| k));
        indices.extend_from_slice(&t);
    }
    if vertices.len() != c.vert_count() as usize {
        return Err(bad());
    }
    indices.resize(pad4(indices.len()), 0);
    if c.flags & GpuCluster::FLAG_PARTS != 0 {
        for _ in 0..vertices.len() {
            indices.push(reader.next(Stream::Part as usize)?);
        }
        indices.resize(pad4(indices.len()), 0);
    }
    Ok(())
}

fn join_vertex(
    reader: &mut Reader<'_>,
    from: From<'_>,
    extra: Extra,
    all: &mut Vec<Vertex>,
) -> Result<Vertex, String> {
    if reader.next(Stream::Known as usize)? != 0 {
        let back = reader.next2(Stream::ReferenceLow as usize)? as usize;
        return all
            .len()
            .checked_sub(back)
            .and_then(|at| all.get(at))
            .copied()
            .ok_or_else(|| "vgeo: stored page refers to a vertex it does not hold".to_string());
    }
    let row = reader.fresh.next().ok_or_else(ended)?;
    let two = |at: usize| u32::from(row[at]) | u32::from(row[at + 1]) << 8;
    let mut v = Vertex::default();
    for axis in 0..3 {
        let at = POSITION + axis * 3;
        let left = two(at) | u32::from(row[at + 2]) << 16;
        v.lattice[axis] = from.position(axis).wrapping_add(unzigzag(left));
    }
    let mut normal = [0i32; 3];
    for (k, n) in normal.iter_mut().enumerate().take(2) {
        let byte = (from.normal(k) as u8).wrapping_add(row[NORMAL + k]);
        v.attributes[k] = byte;
        *n = i32::from(byte as i8);
    }
    let z = i32::from(row[NORMAL + 2] as i8);
    let size = normal_z(normal[0], normal[1]) + (z >> 1);
    normal[2] = if z & 1 != 0 { -size } else { size };
    v.attributes[2] = normal[2] as u8;
    let near = from.near();
    v.attributes[3] = near.attributes[3].wrapping_add(row[SPARE]);
    v.attributes[7] = near.attributes[7].wrapping_add(row[SPARE + 1]);
    let guess = turned(&turn_frame(normal, near), unzigzag(two(TURN)));
    for (k, g) in guess.iter().enumerate() {
        v.attributes[4 + k] = (*g as u8).wrapping_add(row[TANGENT + k]);
    }
    for k in 0..4 {
        let uv = from.uv(k).wrapping_add(unzigzag(two(UV + k * 2)) as u16);
        v.attributes[8 + 2 * k..10 + 2 * k].copy_from_slice(&uv.to_le_bytes());
    }
    match extra {
        Extra::None => {}
        Extra::Skin => v.moved = join_moved(reader, &near.moved)?,
        Extra::Color => {
            for (k, byte) in v.color.iter_mut().enumerate() {
                *byte = near.color[k].wrapping_add(reader.next(Stream::Color as usize + k)?);
            }
        }
    }
    all.push(v);
    Ok(v)
}

fn join_moved(reader: &mut Reader<'_>, near: &Influences) -> Result<Influences, String> {
    let mut moved = Influences::default();
    let mut rest = WEIGHT_ONE as u8;
    for k in 0..INFLUENCES {
        let place = reader.next(Stream::Joint as usize)?;
        if place >= NO_JOINT {
            break;
        }
        let known = usize::from(place) < INFLUENCES;
        moved.joints[k] = if known {
            near.joints[usize::from(place)]
        } else {
            reader.next2(Stream::JointLow as usize)? as u16
        };
        if k > 0 {
            let guess = if known {
                near.weights[usize::from(place)]
            } else {
                0
            };
            moved.weights[k] = guess.wrapping_add(reader.next(Stream::Weight as usize + k - 1)?);
            rest = rest.wrapping_sub(moved.weights[k]);
        }
    }
    moved.weights[0] = rest;
    Ok(moved)
}

/// A cluster's position block (`helio_vg_build::file`): the lattice's corner,
/// the bits an axis needs, the attributes' offset (written once it is known)
/// and the packed coordinates.
fn write_positions(vertices: &[Vertex], out: &mut Vec<u8>) {
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for v in vertices {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(v.lattice[axis]);
            hi[axis] = hi[axis].max(v.lattice[axis]);
        }
    }
    if vertices.is_empty() {
        (lo, hi) = ([-1; 3], [-1; 3]);
    }
    let bits = [0, 1, 2].map(|k| 32 - (hi[k].wrapping_sub(lo[k]) as u32).leading_zeros());
    for v in lo {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(bits[0] | bits[1] << 8 | bits[2] << 16).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    let (mut held, mut count) = (0u64, 0u32);
    for v in vertices {
        for axis in 0..3 {
            held |= u64::from(v.lattice[axis].wrapping_sub(lo[axis]) as u32) << count;
            count += bits[axis];
            while count >= 32 {
                out.extend_from_slice(&(held as u32).to_le_bytes());
                held >>= 32;
                count -= 32;
            }
        }
    }
    if count > 0 {
        out.extend_from_slice(&(held as u32).to_le_bytes());
    }
}
