//! Stand-ins for the mesh instances the rays do not trace
//! ([`crate::instanced_mesh_rays`] traces the nearest few thousand of them).
//!
//! What is not traced lets the sun, the sky and bounce light through. Here it is
//! kept as aggregate geometry: a grid of cells about the eye, each occupied cell
//! one more instance in the TLAS of a brick of small random triangles, as dense
//! as the cell's untraced instances are. A ray through the brick keeps
//! `exp(-depth)` of its light, `depth` the instances' projected area over the
//! cell's ground area, so a canopy lets through what its leaves would and a gap
//! stays a gap. The triangles are opaque: every ray of every consumer meets them
//! on the hardware's opaque path, with no shader of its own.
//!
//! ```text
//! reader of the records   clumps: per file cell, where its instances are and how much they cover
//! ray scene               each set mesh's covering area (MeshShade), once
//! gathering worker        cells of clumps, minus what is traced, one Standin each
//! WorldRayScene           one TLAS instance a Standin, of its level's brick
//! ```
//!
//! Cells grow with distance (each ring doubles them), so their number grows with
//! the occupied ground near the eye, not with the instances. No frame walks
//! the instances: clumps are made as records are read, cells when the eye has
//! moved or a set changed.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{DMat4, DVec3, Vec3};
use helio_mesh_api::{MeshInstanceRecord, RAY_INSTANCE_PROXY, RAY_INSTANCE_TWO_SIDED, RayInstance};
use pulsar_scenedb::Entity;

/// Optical depth of each brick, along any axis of its cell.
pub(crate) const DEPTHS: [f32; 8] = [0.1, 0.2, 0.35, 0.6, 1.0, 1.6, 2.5, 4.0];
/// A cell thinner than this is left out: it would stop less than 5 % of a ray.
const THINNEST: f32 = 0.05;
/// A triangle's side, in the brick's unit cube.
const SIDE: f32 = 0.04;
/// Cells of one size reach this many of their sides from the eye, then they double.
const RING: f64 = 16.0;
/// Most doublings.
const MOST_DOUBLINGS: u32 = 4;
/// The clumps' voxel, metres in the set's space.
const VOXEL: f32 = 2.0;
/// A file cell keeps at most one clump for this many records, or [`FEWEST`].
const RECORDS_A_CLUMP: usize = 8;
const FEWEST: usize = 64;

/// The project's settings of the stand-ins (`mesh_instances`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct StandinSettings {
    pub(crate) on: bool,
    /// A cell's side at the eye, metres.
    pub(crate) cell: f32,
    /// Most cells held.
    pub(crate) most: usize,
    /// The share of a cut-out card that is there.
    pub(crate) coverage: f32,
}

/// Instances near each other: where they are and how much they cover, in their set's space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Clump {
    /// Their positions' mean, weighted by size.
    pub(crate) center: [f32; 3],
    /// Half the box of their positions.
    pub(crate) half: [f32; 3],
    /// The mean of their matrices' second columns, what carries a mesh's middle above its foot.
    pub(crate) up: [f32; 3],
    /// The sum of their squared scales: times the mesh's area, theirs.
    pub(crate) area: f32,
}

/// The mean squared length of a matrix's columns: how much it grows a surface's area.
fn area_scale(columns: [[f32; 3]; 3]) -> f32 {
    columns
        .iter()
        .map(|c| Vec3::from_array(*c).length_squared())
        .sum::<f32>()
        / 3.0
}

/// The clumps of one file cell's records.
pub(crate) fn clumps_of(records: &[MeshInstanceRecord]) -> Vec<Clump> {
    let most = (records.len() / RECORDS_A_CLUMP).max(FEWEST);
    let mut voxel = VOXEL;
    loop {
        let mut held: HashMap<[i32; 3], (Vec3, Vec3, Vec3, Vec3, f32, f32)> = HashMap::new();
        for record in records {
            let at = Vec3::from_array(record.position);
            let columns = record.columns();
            let area = area_scale(columns);
            let key = (at / voxel).floor().as_ivec3().to_array();
            let (min, max, sum, up, total, count) =
                held.entry(key)
                    .or_insert((at, at, Vec3::ZERO, Vec3::ZERO, 0.0, 0.0));
            *min = min.min(at);
            *max = max.max(at);
            *sum += at * area;
            *up += Vec3::from_array(columns[1]);
            *total += area;
            *count += 1.0;
        }
        if held.len() > most {
            voxel *= 2.0;
            continue;
        }
        let mut keys: Vec<_> = held.keys().copied().collect();
        keys.sort_unstable();
        return keys
            .iter()
            .filter_map(|key| {
                let (min, max, sum, up, total, count) = held[key];
                (total > 0.0).then(|| Clump {
                    center: (sum / total).to_array(),
                    half: ((max - min) * 0.5).to_array(),
                    up: (up / count).to_array(),
                    area: total,
                })
            })
            .collect();
    }
}

/// A set mesh as it covers: its projected area from any side on average, and the
/// surface a ray that meets its stand-in is shaded by (its largest section's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MeshShade {
    pub(crate) area: f32,
    pub(crate) material: u32,
}

/// The mean projected area of a surface of `surface` square units: a thin sheet
/// seen from any side shows half of it on average, a closed solid a quarter.
pub(crate) fn projected_area(surface: f32, sheet: bool, cut_out: bool, coverage: f32) -> f32 {
    surface * if sheet || cut_out { 0.5 } else { 0.25 } * if cut_out { coverage } else { 1.0 }
}

/// One cell's stand-in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Standin {
    /// World.
    pub(crate) center: DVec3,
    pub(crate) size: Vec3,
    /// Its brick, [`DEPTHS`]'.
    pub(crate) level: u8,
    pub(crate) material: u32,
    /// Which axes its brick is mirrored on, so neighbours do not repeat it.
    pub(crate) mirror: u8,
}

impl Standin {
    /// The row a ray's hit reads: the brick's triangles in the proxy pool.
    pub(crate) fn row(&self, brick: &Brick) -> RayInstance {
        RayInstance {
            first_index: brick.first_index,
            base_vertex: brick.base_vertex,
            flags: RAY_INSTANCE_PROXY | RAY_INSTANCE_TWO_SIDED,
            material: self.material,
            transmission: [0.0; 3],
            instance: 0,
            skinned_vertex: 0,
            program: 0,
            emitter: 0,
            copy_error: 0.0,
        }
    }

    /// The brick's unit cube onto the cell, relative to the frame's `origin`.
    pub(crate) fn transform(&self, origin: DVec3) -> [f32; 12] {
        let sign = |axis: u8| {
            if self.mirror & (1 << axis) != 0 {
                -1.0
            } else {
                1.0
            }
        };
        let size = self.size * Vec3::new(sign(0), sign(1), sign(2));
        let at = (self.center - origin).as_vec3();
        [
            size.x, 0.0, 0.0, at.x, 0.0, size.y, 0.0, at.y, 0.0, 0.0, size.z, at.z,
        ]
    }
}

/// A brick's triangles in the proxy pool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Brick {
    pub(crate) first_index: u32,
    pub(crate) index_count: u32,
    pub(crate) base_vertex: u32,
    pub(crate) vertex_count: u32,
}

/// The bricks of every depth, appended to the proxy pool's `vertices` (a position
/// and a UV each) and `indices` (from 0 in each brick). Always the same.
pub(crate) fn bricks(
    vertices: &mut Vec<[f32; 5]>,
    indices: &mut Vec<u32>,
) -> [Brick; DEPTHS.len()] {
    let mut state = 0x9e37_79b9u32;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / 16_777_216.0
    };
    // Equilateral, of side `SIDE`.
    let area = SIDE * SIDE * 3f32.sqrt() / 4.0;
    let around = SIDE / 3f32.sqrt();
    DEPTHS.map(|depth| {
        let (first_index, base_vertex) = (indices.len() as u32, vertices.len() as u32);
        // Turned every way, a triangle shows half its area: depth = count * area / 2.
        let count = (2.0 * depth / area).round() as u32;
        for triangle in 0..count {
            let z = random() * 2.0 - 1.0;
            let turn = random() * std::f32::consts::TAU;
            let normal = Vec3::new(
                (1.0 - z * z).sqrt() * turn.cos(),
                (1.0 - z * z).sqrt() * turn.sin(),
                z,
            );
            let (u, v) = normal.any_orthonormal_pair();
            let roll = random() * std::f32::consts::TAU;
            let center = Vec3::new(random(), random(), random()) * (1.0 - 2.0 * around)
                - Vec3::splat(0.5 - around);
            let uv = [random(), random()];
            for corner in 0..3 {
                let angle = roll + corner as f32 * std::f32::consts::TAU / 3.0;
                let at = center + (u * angle.cos() + v * angle.sin()) * around;
                let uv = [uv[0] + 0.05 * angle.cos(), uv[1] + 0.05 * angle.sin()];
                vertices.push([at.x, at.y, at.z, uv[0], uv[1]]);
                indices.push(triangle * 3 + corner);
            }
        }
        Brick {
            first_index,
            index_count: indices.len() as u32 - first_index,
            base_vertex,
            vertex_count: vertices.len() as u32 - base_vertex,
        }
    })
}

/// The brick nearest `depth`, or none where it would stop next to nothing.
pub(crate) fn level_of(depth: f32) -> Option<u8> {
    if depth.is_nan() || depth < THINNEST {
        return None;
    }
    // Nearest in the share of light let through.
    let through = (-depth).exp();
    (0..DEPTHS.len() as u8).min_by(|&a, &b| {
        ((-DEPTHS[a as usize]).exp() - through)
            .abs()
            .total_cmp(&((-DEPTHS[b as usize]).exp() - through).abs())
    })
}

/// A set as the cells are made from it.
pub(crate) struct StandinSet<'a> {
    pub(crate) clumps: &'a [Clump],
    pub(crate) mesh: Entity,
    pub(crate) object: DMat4,
    /// The mesh's bounding sphere, in its own space.
    pub(crate) bounds: [f32; 4],
    pub(crate) draw_distance: f32,
}

#[derive(Clone, Copy)]
struct Cell {
    area: f64,
    min: DVec3,
    max: DVec3,
    most: (f64, u32),
}

/// What the cells are and how many were left out for [`StandinSettings::most`].
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Standins {
    pub(crate) cells: Vec<Standin>,
    pub(crate) left_out: usize,
}

/// The cell side and grid key of a point `distance` from the eye.
fn cell_of(at: DVec3, distance: f64, cell: f64) -> (u8, [i64; 3]) {
    let mut level = 0;
    while level < MOST_DOUBLINGS && distance >= cell * f64::from(1u32 << level) * RING {
        level += 1;
    }
    let side = cell * f64::from(1u32 << level);
    (level as u8, (at / side).floor().as_i64vec3().to_array())
}

/// The stand-ins of `sets` within `radius` of `eye`, less the instances that are
/// traced (`traced`: their mesh and world matrix).
pub(crate) fn gather<'a>(
    sets: impl Iterator<Item = StandinSet<'a>>,
    shades: &HashMap<Entity, MeshShade>,
    traced: impl Iterator<Item = (Entity, DMat4)>,
    eye: DVec3,
    radius: f64,
    settings: StandinSettings,
) -> Standins {
    if !settings.on || settings.most == 0 {
        return Standins::default();
    }
    let side = f64::from(settings.cell.max(1.0));
    let stretch = |m: DMat4| {
        (m.x_axis.truncate().length_squared()
            + m.y_axis.truncate().length_squared()
            + m.z_axis.truncate().length_squared())
            / 3.0
    };
    let mut cells: HashMap<(u8, [i64; 3]), Cell> = HashMap::new();
    let mut meshes: HashMap<Entity, Vec3> = HashMap::new();
    for set in sets {
        let Some(shade) = shades.get(&set.mesh) else {
            continue;
        };
        let [x, y, z, mesh_radius] = set.bounds;
        meshes.insert(set.mesh, Vec3::new(x, y, z));
        let grown = stretch(set.object);
        let linear = glam::DMat3::from_mat4(set.object);
        let spread = glam::DMat3::from_cols(
            linear.x_axis.abs(),
            linear.y_axis.abs(),
            linear.z_axis.abs(),
        );
        for clump in set.clumps {
            let local = Vec3::from_array(clump.center) + Vec3::from_array(clump.up) * y;
            let at = set.object.transform_point3(local.as_dvec3());
            let distance = at.distance(eye);
            if distance > radius
                || (set.draw_distance > 0.0 && distance >= f64::from(set.draw_distance))
            {
                continue;
            }
            let area = f64::from(shade.area) * f64::from(clump.area) * grown;
            // Its box: the positions', out by a typical instance's radius.
            let own = f64::from(mesh_radius)
                * f64::from(Vec3::from_array(clump.up).length())
                * grown.sqrt();
            let half = spread * Vec3::from_array(clump.half).as_dvec3() + DVec3::splat(own);
            let (level, key) = cell_of(at, distance, side);
            let (low, high) = (at - half, at + half);
            let cell = cells.entry((level, key)).or_insert(Cell {
                area: 0.0,
                min: low,
                max: high,
                most: (0.0, 0),
            });
            cell.area += area;
            cell.min = cell.min.min(low);
            cell.max = cell.max.max(high);
            if area > cell.most.0 {
                cell.most = (area, shade.material);
            }
        }
    }
    // What is traced is there already.
    for (mesh, world) in traced {
        let (Some(shade), Some(&middle)) = (shades.get(&mesh), meshes.get(&mesh)) else {
            continue;
        };
        let at = world.transform_point3(middle.as_dvec3());
        if let Some(cell) = cells.get_mut(&cell_of(at, at.distance(eye), side)) {
            cell.area -= f64::from(shade.area) * stretch(world);
        }
    }
    let mut found: Vec<(f64, (u8, [i64; 3]), Standin)> = cells
        .into_iter()
        .filter_map(|(key @ (level, at), cell)| {
            let side = side * f64::from(1u32 << level);
            let corner = DVec3::new(at[0] as f64, at[1] as f64, at[2] as f64) * side;
            // What lies in the cell, no thinner than a quarter of it on any axis.
            let (mut low, mut high) = (cell.min.max(corner), cell.max.min(corner + side));
            for axis in 0..3 {
                if high[axis] - low[axis] < side / 4.0 {
                    let middle = ((low[axis] + high[axis]) * 0.5)
                        .clamp(corner[axis] + side / 8.0, corner[axis] + side * 0.875);
                    (low[axis], high[axis]) = (middle - side / 8.0, middle + side / 8.0);
                }
            }
            let size = high - low;
            let level = level_of((cell.area.max(0.0) / (size.x * size.z)) as f32)?;
            let center = (low + high) * 0.5;
            // How much of the view from the eye it takes away.
            let weight = f64::from(1.0 - (-DEPTHS[level as usize]).exp()) * size.x * size.z
                / center.distance_squared(eye).max(side * side);
            let mirror =
                ((at[0].wrapping_mul(73) ^ at[1].wrapping_mul(179) ^ at[2].wrapping_mul(283)) >> 2)
                    as u8
                    & 7;
            let standin = Standin {
                center,
                size: size.as_vec3(),
                level,
                material: cell.most.1,
                mirror,
            };
            Some((weight, key, standin))
        })
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let left_out = found.len().saturating_sub(settings.most);
    found.truncate(settings.most);
    Standins {
        cells: found.into_iter().map(|(_, _, standin)| standin).collect(),
        left_out,
    }
}

/// The meshes' covering areas, as the gathering's worker reads them.
pub(crate) type Shades = Arc<HashMap<Entity, MeshShade>>;

#[cfg(test)]
mod tests {
    use super::*;

    fn record(position: [f32; 3], size: f32) -> MeshInstanceRecord {
        MeshInstanceRecord::new(
            position,
            [[size, 0.0, 0.0], [0.0, size, 0.0], [0.0, 0.0, size]],
            0,
        )
        .unwrap()
    }

    fn settings(most: usize) -> StandinSettings {
        StandinSettings {
            on: true,
            cell: 4.0,
            most,
            coverage: 0.5,
        }
    }

    #[test]
    fn clumps_keep_the_area_and_stay_within_their_bound() {
        let records: Vec<_> = (0..1000)
            .map(|i| record([(i % 100) as f32 * 3.0, 0.0, (i / 100) as f32 * 3.0], 2.0))
            .collect();
        let clumps = clumps_of(&records);
        assert!(clumps.len() <= 1000 / RECORDS_A_CLUMP, "{}", clumps.len());
        let area: f32 = clumps.iter().map(|c| c.area).sum();
        assert!((area - 4000.0).abs() < 4.0, "{area}");
        assert_eq!(clumps, clumps_of(&records), "the same every time");
    }

    #[test]
    fn a_brick_stops_the_share_of_light_its_depth_says() {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        let bricks = bricks(&mut vertices, &mut indices);
        for (level, brick) in bricks.iter().enumerate().skip(2).step_by(2) {
            let of = |i: u32| {
                let v = vertices
                    [(brick.base_vertex + indices[(brick.first_index + i) as usize]) as usize];
                Vec3::new(v[0], v[1], v[2])
            };
            assert!(
                (0..brick.index_count).all(|i| of(i).abs().max_element() <= 0.5),
                "inside the cell"
            );
            // Rays straight along each axis, on a grid across the cell.
            for axis in 0..3 {
                let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
                const N: usize = 96;
                let mut hit = vec![false; N * N];
                for t in 0..brick.index_count / 3 {
                    let p = [0, 1, 2]
                        .map(|k| of(t * 3 + k))
                        .map(|p| [(p[a] + 0.5) * N as f32, (p[b] + 0.5) * N as f32]);
                    let side = |p: [f32; 2], q: [f32; 2], x: f32, y: f32| {
                        (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
                    };
                    let low = [0, 1]
                        .map(|k| p.iter().map(|p| p[k]).fold(f32::MAX, f32::min).max(0.0) as usize);
                    let high = [0, 1]
                        .map(|k| (p.iter().map(|p| p[k]).fold(0.0, f32::max) as usize).min(N - 1));
                    for y in low[1]..=high[1] {
                        for x in low[0]..=high[0] {
                            let (x_, y_) = (x as f32 + 0.5, y as f32 + 0.5);
                            let s = [
                                side(p[0], p[1], x_, y_),
                                side(p[1], p[2], x_, y_),
                                side(p[2], p[0], x_, y_),
                            ];
                            hit[y * N + x] |=
                                s.iter().all(|&s| s >= 0.0) || s.iter().all(|&s| s <= 0.0);
                        }
                    }
                }
                let through = hit.iter().filter(|&&h| !h).count() as f32 / (N * N) as f32;
                let expected = (-DEPTHS[level]).exp();
                assert!(
                    (through - expected).abs() < 0.07,
                    "level {level} axis {axis}: {through} against {expected}"
                );
            }
        }
    }

    #[test]
    fn depths_round_to_the_nearest_brick_and_thin_cells_go() {
        assert_eq!(level_of(0.0), None);
        assert_eq!(level_of(0.04), None);
        assert_eq!(level_of(f32::NAN), None);
        assert_eq!(level_of(0.1), Some(0));
        assert_eq!(level_of(1.0), Some(4));
        assert_eq!(level_of(100.0), Some(7));
    }

    fn mesh() -> Entity {
        pulsar_scenedb::World::new().spawn()
    }

    fn shades(mesh: Entity, area: f32) -> HashMap<Entity, MeshShade> {
        HashMap::from([(mesh, MeshShade { area, material: 3 })])
    }

    fn set<'a>(clumps: &'a [Clump], mesh: Entity) -> StandinSet<'a> {
        StandinSet {
            clumps,
            mesh,
            object: DMat4::IDENTITY,
            bounds: [0.0, 0.5, 0.0, 0.7],
            draw_distance: 0.0,
        }
    }

    #[test]
    fn a_cell_is_as_deep_as_what_it_holds_less_what_is_traced() {
        let mesh = mesh();
        // Sixteen instances of 1 m2 each over 4 m x 4 m: depth 1.
        let records: Vec<_> = (0..16)
            .map(|i| record([(i % 4) as f32 + 0.5, 0.0, (i / 4) as f32 + 0.5], 1.0))
            .collect();
        let clumps = clumps_of(&records);
        let eye = DVec3::new(2.0, 1.0, 2.0);
        let of = |traced: Vec<(Entity, DMat4)>| {
            gather(
                [set(&clumps, mesh)].into_iter(),
                &shades(mesh, 1.0),
                traced.into_iter(),
                eye,
                100.0,
                settings(100),
            )
        };
        let all = of(Vec::new());
        assert_eq!(all.cells.len(), 1, "{all:?}");
        assert_eq!((all.cells[0].level, all.cells[0].material), (4, 3));
        assert!(
            all.cells[0].size.y < 2.5,
            "flat where the plants are: {:?}",
            all.cells[0].size
        );
        let traced: Vec<_> = records
            .iter()
            .map(|r| {
                (
                    mesh,
                    DMat4::from_translation(Vec3::from(r.position).as_dvec3()),
                )
            })
            .collect();
        assert!(
            of(traced[..12].to_vec()).cells[0].level < 4,
            "a quarter left"
        );
        assert!(of(traced).cells.is_empty(), "all of them traced");
    }

    #[test]
    fn the_cells_grow_with_distance_and_are_bounded() {
        let mesh = mesh();
        let records: Vec<_> = (0..40_000)
            .map(|i| record([(i % 200) as f32 * 2.0, 0.0, (i / 200) as f32 * 2.0], 1.0))
            .collect();
        let clumps = clumps_of(&records);
        let shades = shades(mesh, 2.0);
        let eye = DVec3::new(200.0, 2.0, 200.0);
        let of = |settings| {
            gather(
                [set(&clumps, mesh)].into_iter(),
                &shades,
                std::iter::empty(),
                eye,
                300.0,
                settings,
            )
        };
        let all = of(settings(65_536));
        assert_eq!(all.left_out, 0);
        // 400 m by 400 m at 4 m is 10,000 cells; the rings make it far fewer.
        assert!(all.cells.len() < 4000, "{}", all.cells.len());
        let held = of(settings(100));
        assert_eq!(
            (held.cells.len(), held.left_out),
            (100, all.cells.len() - 100)
        );
        assert!(
            held.cells.iter().all(|c| c.center.distance(eye) < 80.0),
            "those that hide most from the eye"
        );
        assert!(
            of(StandinSettings {
                on: false,
                ..settings(100)
            })
            .cells
            .is_empty()
        );
    }
}
