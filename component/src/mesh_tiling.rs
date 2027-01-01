//! Spatial tiles of large static meshes (the `mesh_tiles` settings group).
//!
//! Every cull stage (frustum, Hi-Z, PVS, the shadow casters') works on object rows, one a
//! section, each with the instance's one bounding sphere: a mesh that spans the world (a
//! terrain) is drawn whole every frame. A large mesh is therefore split as it is loaded, on
//! the asset worker: each section's triangles are divided by a k-d split on their centroids,
//! every tile becomes a section of the same material slot, and each tile keeps its own bounding
//! sphere, which the scene join puts on the tile's object row.
//!
//! Triangles and vertex data are only reordered (indices by tile, vertices by first use), so
//! the mesh draws the same surface from the same memory. The file is not touched.
//!
//! A tiled mesh is another geometry to the pools and everything keyed by them, so it has a key
//! of its own ([`tiled_key`]), under which its spheres are found ([`bounds`]).

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use helio_mesh_api::PackedVertex;
use helio_settings::{Group, Resolved, integer, live, number, toggle};

use crate::mesh_cache::MeshSection;

const PAGE: &str = "Tiling";

/// A host lists this with its other settings groups. Read as a mesh loads.
pub static MESH_TILES: Group = Group {
    key: "mesh_tiles",
    title: "Large Mesh Tiles",
    description: "Splits large static meshes (terrain) into spatial tiles as they load, so what cannot be \
                  seen is not drawn. The picture does not change. Takes effect when a mesh is loaded again",
    settings: &[
        live(toggle(
            "enabled",
            "Tile Large Meshes",
            PAGE,
            true,
            "Cull large static meshes tile by tile. Impostor and virtual-geometry meshes are left alone. \
             A tiled mesh cannot use an LOD component's authored levels (it keeps its own geometry)",
        )),
        live(integer(
            "min_triangles",
            "Smallest Mesh Tiled (triangles)",
            PAGE,
            (10_000, 100_000_000),
            500_000,
            "Meshes with fewer triangles are not tiled",
        )),
        live(number(
            "min_extent",
            "Smallest Mesh Tiled (metres)",
            PAGE,
            (0.0, 100_000.0, 10.0),
            500.0,
            "Meshes whose longest side is shorter than this are not tiled",
        )),
        live(integer(
            "tile_triangles",
            "Triangles per Tile",
            PAGE,
            (1_024, 1_000_000),
            32_768,
            "The most triangles a tile holds. Smaller tiles cull more closely and make more draws",
        )),
        live(toggle(
            "occlusion_test",
            "Occlusion Test Tiles",
            PAGE,
            false,
            "Also test tiles against the previous frame's depth. Draws less behind ridges, but a tile \
             can appear a frame late after a fast turn",
        )),
    ],
};

/// The `mesh_tiles` settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileSettings {
    pub enabled: bool,
    pub min_triangles: u64,
    pub min_extent: f32,
    pub tile_triangles: usize,
    pub occlusion_test: bool,
}

impl TileSettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &MESH_TILES));
        Self {
            enabled: settings.bool("enabled"),
            min_triangles: settings.number("min_triangles") as u64,
            min_extent: settings.number("min_extent") as f32,
            tile_triangles: (settings.number("tile_triangles") as usize).max(1),
            occlusion_test: settings.bool("occlusion_test"),
        }
    }

    /// The project's.
    pub fn project() -> Self {
        use engine_backend::subsystems::render::helio_renderer::project_settings;
        Self::from_settings(&project_settings::resolved(&MESH_TILES))
    }
}

/// What a tiled geometry's object rows take from its tiles.
#[derive(Debug)]
pub struct TileBounds {
    /// One local bounding sphere a section, `[center.xyz, radius]`.
    pub spheres: Vec<[f32; 4]>,
    /// The tiles are tested against the previous frame's depth.
    pub occlusion_test: bool,
}

/// The tiled geometries loaded, by key.
static TILES: LazyLock<RwLock<HashMap<u128, Arc<TileBounds>>>> = LazyLock::new(Default::default);

/// The tiles of the geometry `key`, `None` for geometry that is not tiled.
pub fn bounds(key: u128) -> Option<Arc<TileBounds>> {
    TILES
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key)
        .cloned()
}

pub(crate) fn register(key: u128, tiles: TileBounds) {
    TILES
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, Arc::new(tiles));
}

/// The geometry `to` is `from`'s with other vertices: it has the same tiles.
pub(crate) fn share(from: u128, to: u128) {
    if let Some(tiles) = bounds(from) {
        TILES
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(to, tiles);
    }
}

/// The geometry key of the content `content_id` tiled with `settings`: what the tiles' order
/// and flags follow from, so the pools never mix it with the content as the file has it.
pub fn tiled_key(content_id: u128, settings: &TileSettings) -> u128 {
    let mut bytes = [0u8; 16 + 8 + 2];
    bytes[..16].copy_from_slice(&content_id.to_le_bytes());
    bytes[16..24].copy_from_slice(&(settings.tile_triangles as u64).to_le_bytes());
    bytes[24] = u8::from(settings.occlusion_test);
    // The layout of the split: change it with the split.
    bytes[25] = 1;
    twox_hash::XxHash3_128::oneshot(&bytes).max(1)
}

/// The bounding sphere of the vertices the index range `first..first + count` names: the middle
/// of their box and its half diagonal. `None` for an empty or out-of-range range.
pub fn section_sphere(
    vertices: &[PackedVertex],
    indices: &[u32],
    first: u32,
    count: u32,
) -> Option<[f32; 4]> {
    let first = first as usize;
    let indices = indices.get(first..first.checked_add(count as usize)?)?;
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &index in indices {
        let vertex = vertices.get(index as usize)?;
        for axis in 0..3 {
            low[axis] = low[axis].min(vertex.position[axis]);
            high[axis] = high[axis].max(vertex.position[axis]);
        }
    }
    if indices.is_empty() {
        return None;
    }
    let center = [0, 1, 2].map(|a| (low[a] + high[a]) * 0.5);
    let half = [0, 1, 2].map(|a| (high[a] - low[a]) * 0.5);
    Some([
        center[0],
        center[1],
        center[2],
        (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt(),
    ])
}

/// A mesh split into tiles.
pub struct Tiled {
    pub vertices: Vec<PackedVertex>,
    pub indices: Vec<u32>,
    pub sections: Vec<MeshSection>,
    pub spheres: Vec<[f32; 4]>,
}

/// The mesh split into tiles, or `None` when it is not one to tile: below the thresholds, with
/// sections that do not cover its indices exactly and in order, or too small to make two tiles.
pub fn tile(
    vertices: &[PackedVertex],
    indices: &[u32],
    sections: &[MeshSection],
    settings: &TileSettings,
) -> Option<Tiled> {
    let triangles = indices.len() / 3;
    if !settings.enabled
        || !indices.len().is_multiple_of(3)
        || (triangles as u64) < settings.min_triangles
    {
        return None;
    }
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for vertex in vertices {
        for axis in 0..3 {
            low[axis] = low[axis].min(vertex.position[axis]);
            high[axis] = high[axis].max(vertex.position[axis]);
        }
    }
    if (0..3).map(|a| high[a] - low[a]).fold(0.0f32, f32::max) < settings.min_extent {
        return None;
    }
    if indices
        .iter()
        .any(|&index| index as usize >= vertices.len())
    {
        return None;
    }
    let whole = [MeshSection {
        first_index: 0,
        index_count: indices.len() as u32,
        material_slot: 0,
    }];
    let sections = if sections.is_empty() {
        &whole[..]
    } else {
        sections
    };
    let mut next = 0u64;
    for section in sections {
        if u64::from(section.first_index) != next || section.index_count % 3 != 0 {
            return None;
        }
        next += u64::from(section.index_count);
    }
    if next != indices.len() as u64 {
        return None;
    }

    let centroids: Vec<[f32; 3]> = indices
        .chunks_exact(3)
        .map(|corner| {
            let [a, b, c] = [0, 1, 2].map(|i| vertices[corner[i] as usize].position);
            [0, 1, 2].map(|axis| (a[axis] + b[axis] + c[axis]) / 3.0)
        })
        .collect();

    let mut new_indices = Vec::with_capacity(indices.len());
    let mut new_sections = Vec::new();
    for section in sections {
        let first = section.first_index / 3;
        let mut order: Vec<u32> = (first..first + section.index_count / 3).collect();
        let mut leaves = Vec::new();
        split(
            &mut order,
            0,
            &centroids,
            settings.tile_triangles,
            &mut leaves,
        );
        for (start, len) in leaves {
            let tile = &mut order[start..start + len];
            // The source's order within a tile: its vertex-cache locality.
            tile.sort_unstable();
            let first_index = new_indices.len() as u32;
            for &triangle in tile.iter() {
                let at = triangle as usize * 3;
                new_indices.extend_from_slice(&indices[at..at + 3]);
            }
            new_sections.push(MeshSection {
                first_index,
                index_count: len as u32 * 3,
                material_slot: section.material_slot,
            });
        }
    }
    if new_sections.len() <= sections.len() {
        return None;
    }

    // Vertices in the order the tiles first use them, so a tile reads a contiguous run.
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut new_vertices = Vec::with_capacity(vertices.len());
    for index in &mut new_indices {
        let old = *index as usize;
        if remap[old] == u32::MAX {
            remap[old] = new_vertices.len() as u32;
            new_vertices.push(vertices[old]);
        }
        *index = remap[old];
    }
    for (old, vertex) in vertices.iter().enumerate() {
        if remap[old] == u32::MAX {
            new_vertices.push(*vertex);
        }
    }

    let spheres = new_sections
        .iter()
        .map(|s| {
            section_sphere(&new_vertices, &new_indices, s.first_index, s.index_count)
                .unwrap_or_default()
        })
        .collect();
    Some(Tiled {
        vertices: new_vertices,
        indices: new_indices,
        sections: new_sections,
        spheres,
    })
}

/// Splits the triangles `order` (at `start` of their section) at the median of the longest axis
/// of their centroids until a part holds at most `most`; the parts as `(start, len)`, in order.
fn split(
    order: &mut [u32],
    start: usize,
    centroids: &[[f32; 3]],
    most: usize,
    out: &mut Vec<(usize, usize)>,
) {
    if order.len() <= most {
        if !order.is_empty() {
            out.push((start, order.len()));
        }
        return;
    }
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &triangle in order.iter() {
        let c = centroids[triangle as usize];
        for axis in 0..3 {
            low[axis] = low[axis].min(c[axis]);
            high[axis] = high[axis].max(c[axis]);
        }
    }
    let extent = [0, 1, 2].map(|a| high[a] - low[a]);
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[2] >= extent[1] {
        2
    } else {
        1
    };
    let middle = order.len() / 2;
    order.select_nth_unstable_by(middle, |&a, &b| {
        centroids[a as usize][axis]
            .total_cmp(&centroids[b as usize][axis])
            .then(a.cmp(&b))
    });
    let (left, right) = order.split_at_mut(middle);
    split(left, start, centroids, most, out);
    split(right, start + middle, centroids, most, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat grid of `n` x `n` quads, `size` metres a side.
    fn grid(n: u32, size: f32) -> (Vec<PackedVertex>, Vec<u32>) {
        let mut vertices = Vec::new();
        for z in 0..=n {
            for x in 0..=n {
                let mut vertex = PackedVertex::default();
                vertex.position = [x as f32 * size / n as f32, 0.0, z as f32 * size / n as f32];
                vertices.push(vertex);
            }
        }
        let mut indices = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let a = z * (n + 1) + x;
                let b = a + n + 1;
                indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        (vertices, indices)
    }

    fn settings() -> TileSettings {
        TileSettings {
            enabled: true,
            min_triangles: 100,
            min_extent: 100.0,
            tile_triangles: 256,
            occlusion_test: false,
        }
    }

    fn triangles(vertices: &[PackedVertex], indices: &[u32]) -> Vec<[[u32; 3]; 3]> {
        let mut out: Vec<_> = indices
            .chunks_exact(3)
            .map(|c| [0, 1, 2].map(|i| vertices[c[i] as usize].position.map(f32::to_bits)))
            .collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn tiles_are_the_same_triangles_each_inside_its_sphere() {
        let (vertices, indices) = grid(32, 1000.0);
        let tiled = tile(&vertices, &indices, &[], &settings()).expect("tiled");
        assert_eq!(tiled.vertices.len(), vertices.len());
        assert_eq!(
            triangles(&tiled.vertices, &tiled.indices),
            triangles(&vertices, &indices)
        );
        let mut next = 0;
        for (section, sphere) in tiled.sections.iter().zip(&tiled.spheres) {
            assert_eq!(section.first_index, next, "contiguous");
            next += section.index_count;
            assert!(section.index_count <= 256 * 3);
            let range = section.first_index as usize..next as usize;
            for &index in &tiled.indices[range] {
                let p = tiled.vertices[index as usize].position;
                let d: f32 = (0..3)
                    .map(|a| (p[a] - sphere[a]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                assert!(d <= sphere[3] * 1.000_01);
            }
            assert!(
                sphere[3] < 500.0,
                "a tile's sphere is smaller than the mesh's"
            );
        }
        assert_eq!(next as usize, tiled.indices.len());
        let again = tile(&vertices, &indices, &[], &settings()).expect("tiled");
        assert_eq!(again.indices, tiled.indices, "deterministic");
    }

    #[test]
    fn sections_keep_their_material_slots() {
        let (vertices, indices) = grid(32, 1000.0);
        let half = indices.len() as u32 / 2;
        let sections = [
            MeshSection {
                first_index: 0,
                index_count: half,
                material_slot: 3,
            },
            MeshSection {
                first_index: half,
                index_count: half,
                material_slot: 5,
            },
        ];
        let tiled = tile(&vertices, &indices, &sections, &settings()).expect("tiled");
        for section in &tiled.sections {
            let expected = if section.first_index < half { 3 } else { 5 };
            assert_eq!(section.material_slot, expected);
        }
    }

    #[test]
    fn small_meshes_and_disabled_settings_are_left_alone() {
        let (vertices, indices) = grid(32, 1000.0);
        let off = TileSettings {
            enabled: false,
            ..settings()
        };
        assert!(tile(&vertices, &indices, &[], &off).is_none());
        let many = TileSettings {
            min_triangles: 1_000_000,
            ..settings()
        };
        assert!(tile(&vertices, &indices, &[], &many).is_none());
        let wide = TileSettings {
            min_extent: 2000.0,
            ..settings()
        };
        assert!(tile(&vertices, &indices, &[], &wide).is_none());
        let partial = [MeshSection {
            first_index: 0,
            index_count: 3,
            material_slot: 0,
        }];
        assert!(tile(&vertices, &indices, &partial, &settings()).is_none());
    }
}
