//! Keeps triangles on one uv chart.
//!
//! Where vertices are free to move over the seams of a mesh with many charts
//! (`simplify_group`'s `free`), a triangle can end up with corners on several and
//! would show everything the texture holds between them. Such a triangle gets
//! corners of its own, with the coordinates the original surface has there on
//! the one chart its middle lies on. No position changes.

use crate::deviation::{centroid, closest_on_tri};
use crate::mesh::VertexStore;
use crate::nearest::{Stack, TriSet};
use helio_vg_format::{VertexAttr, COLORED_STRIDE};
use std::collections::HashMap;

/// Steps of a stored coordinate between 0.5 and 1.
const UV_STEP: f32 = 1.0 / 2048.0;

/// The chart of each original triangle: those connected by corners at one
/// position with one uv. `None` without attributes.
pub(crate) fn charts(
    vs: &VertexStore,
    original: &[[u32; 3]],
    attr: &dyn Fn(u32) -> Option<VertexAttr>,
) -> Option<Vec<u32>> {
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..original.len() as u32).collect();
    let mut first: HashMap<(u32, [u32; 2]), u32> = HashMap::new();
    for (i, t) in original.iter().enumerate() {
        for &v in t {
            let uv = attr(v)?.uv0.map(f32::to_bits);
            let other = *first.entry((vs.pid[v as usize], uv)).or_insert(i as u32);
            let (a, b) = (root(&mut parent, i as u32), root(&mut parent, other));
            parent[a.max(b) as usize] = a.min(b);
        }
    }
    Some(
        (0..original.len() as u32)
            .map(|i| root(&mut parent, i))
            .collect(),
    )
}

/// The triangles of `tris` that reach across charts, with the records their
/// corners get. `region` are the original triangles near them.
pub(crate) fn torn(
    vs: &VertexStore,
    original: &[[u32; 3]],
    chart: &[u32],
    region: &[u32],
    tris: &[([u32; 3], u32)],
    attr: &dyn Fn(u32) -> Option<VertexAttr>,
) -> Vec<(u32, [[u8; COLORED_STRIDE as usize]; 3])> {
    let mut out = Vec::new();
    if region.is_empty() {
        return out;
    }
    let place = |i: u32| original[i as usize].map(|v| vs.pos[v as usize]);
    let mut stack = Stack::default();
    let all = TriSet::new(region.iter().map(|&i| place(i)).collect());
    let mut members: HashMap<u32, Vec<u32>> = HashMap::new();
    for &i in region {
        members.entry(chart[i as usize]).or_default().push(i);
    }
    let mut sets: HashMap<u32, TriSet> = HashMap::new();
    let apart = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    for (at, (t, _)) in tris.iter().enumerate() {
        let p = t.map(|v| vs.pos[v as usize]);
        let middle = region[all.nearest(centroid(&p), u32::MAX, &mut stack).tri as usize];
        let ids = &members[&chart[middle as usize]];
        let set = sets
            .entry(chart[middle as usize])
            .or_insert_with(|| TriSet::new(ids.iter().map(|&i| place(i)).collect()));
        // A corner's record as it is and as it would be on the chart.
        let mut corner = |k: usize| {
            let i = ids[set.nearest(p[k], u32::MAX, &mut stack).tri as usize];
            let [a, b, c] = place(i);
            let w = closest_on_tri(p[k], a, b, c).1;
            let [a, b, c] = original[i as usize].map(attr);
            let (own, a, b, c) = (attr(t[k])?, a?, b?, c?);
            let mix = |f: &dyn Fn(&VertexAttr) -> f32| f(&a) * w[0] + f(&b) * w[1] + f(&c) * w[2];
            // The tangent belongs to the chart, the normal and colour to the surface.
            let on = VertexAttr {
                normal: own.normal,
                tangent: std::array::from_fn(|x| mix(&|a| a.tangent[x])),
                bitangent_sign: a.bitangent_sign,
                uv0: std::array::from_fn(|x| mix(&|a| a.uv0[x])),
                uv1: std::array::from_fn(|x| mix(&|a| a.uv1[x])),
                color: own.color,
                facet: own.facet,
            };
            Some((own, on))
        };
        let (Some(a), Some(b), Some(c)) = (corner(0), corner(1), corner(2)) else {
            continue;
        };
        let (has, on) = ([a.0, b.0, c.0], [a.1, b.1, c.1]);
        // Off by more than half its own size on the chart, beyond rounding.
        let size = (0..3)
            .map(|k| apart(on[k].uv0, on[(k + 1) % 3].uv0))
            .fold(0.0, f32::max);
        let off = (0..3)
            .map(|k| apart(on[k].uv0, has[k].uv0))
            .fold(0.0, f32::max);
        if off > 0.5 * size + 2.0 * UV_STEP {
            out.push((at as u32, on.map(|a| a.encode_colored())));
        }
    }
    out
}
