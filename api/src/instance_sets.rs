//! Mesh instance sets: many placements of one mesh with no level object each.
//!
//! This half is the file (`.meshinstances`), which a build without a GPU reads
//! too; its record is in [`crate::instance_record`], the rows the passes read are in
//! [`crate::instance_set_rows`]. The format is described, with a writer for
//! scripts, in Pulsar-Native's `docs/public/docs/engine-dev/geometry/mesh-instance-sets.md`.

use std::io::{self, Read, Seek, SeekFrom, Write};

pub use crate::instance_record::{random_of, MeshInstanceRecord};

/// The extension of an instance file.
pub const MESH_INSTANCES_EXTENSION: &str = "meshinstances";
/// The first bytes of an instance file.
pub const MESH_INSTANCES_MAGIC: [u8; 8] = *b"PULMINS\0";
pub const MESH_INSTANCES_VERSION: u32 = 2;
/// The most records a cell holds: one compute workgroup's lanes.
pub const CELL_RECORDS: u32 = 64;

const HEADER_BYTES: u64 = 64;
const ROW_BYTES: u64 = 32;

/// A run of up to [`CELL_RECORDS`] neighbouring records of a set, and the box
/// of their positions. 32 bytes, as in the file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshInstanceCell {
    pub min: [f32; 3],
    /// Its first record, counted from the set's first.
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// A set's row in the file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SetRow {
    name_offset: u32,
    name_length: u32,
    first_cell: u32,
    cell_count: u32,
    first_record: u32,
    record_count: u32,
    /// An optional column of `custom_floats` f32 a record at `4 * custom_at`;
    /// read by nothing yet.
    custom_at: u32,
    custom_floats: u32,
}

/// One set of a file.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshInstanceSet {
    /// The mesh's file relative to the instance file's folder, or empty.
    pub name: String,
    pub first_record: u32,
    pub record_count: u32,
    pub cells: Vec<MeshInstanceCell>,
}

/// What a file holds, without its records.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshInstanceIndex {
    pub sets: Vec<MeshInstanceSet>,
    records_at: u64,
}

fn bad(text: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, text.into())
}

fn rows<T: bytemuck::Pod>(
    reader: &mut (impl Read + Seek),
    at: u64,
    count: u32,
) -> io::Result<Vec<T>> {
    let mut out = vec![T::zeroed(); count as usize];
    reader.seek(SeekFrom::Start(at))?;
    reader.read_exact(bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

impl MeshInstanceIndex {
    /// Reads the header, the sets and the cells, checking all of it: what it
    /// returns names only cells and records the file holds.
    pub fn read(reader: &mut (impl Read + Seek)) -> io::Result<Self> {
        let length = reader.seek(SeekFrom::End(0))?;
        if length < HEADER_BYTES {
            return Err(bad("the file is shorter than its header"));
        }
        let head: Vec<[u8; HEADER_BYTES as usize]> = rows(reader, 0, 1)?;
        let head = &head[0];
        if head[..8] != MESH_INSTANCES_MAGIC {
            return Err(bad(
                "not an instance file of this version: import its source again",
            ));
        }
        let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|i| head[at + i]));
        let long = |at: usize| u64::from_le_bytes(std::array::from_fn(|i| head[at + i]));
        if word(8) != MESH_INSTANCES_VERSION {
            return Err(bad(format!("unknown version {}", word(8))));
        }
        let (set_count, cell_count, record_count) = (word(12), word(16), word(20));
        let (sets_at, cells_at, records_at, names_at) = (long(24), long(32), long(40), long(48));
        let name_bytes = word(56);
        let fits = |at: u64, count: u32, bytes: u64| {
            u64::from(count)
                .checked_mul(bytes)
                .and_then(|size| at.checked_add(size))
                .is_some_and(|end| end <= length)
        };
        if !fits(sets_at, set_count, ROW_BYTES)
            || !fits(cells_at, cell_count, ROW_BYTES)
            || !fits(records_at, record_count, ROW_BYTES)
            || !fits(names_at, name_bytes, 1)
        {
            return Err(bad("the file is cut short"));
        }
        let table: Vec<SetRow> = rows(reader, sets_at, set_count)?;
        let cells: Vec<MeshInstanceCell> = rows(reader, cells_at, cell_count)?;
        let names: Vec<u8> = rows(reader, names_at, name_bytes)?;
        let (mut next_cell, mut next_record) = (0u32, 0u32);
        let mut sets = Vec::with_capacity(table.len());
        for (index, row) in table.iter().enumerate() {
            if row.first_cell != next_cell || row.first_record != next_record {
                return Err(bad(format!(
                    "set {index} does not follow the one before it"
                )));
            }
            let end = next_cell
                .checked_add(row.cell_count)
                .filter(|end| *end <= cell_count);
            let end = end.ok_or_else(|| bad(format!("set {index} has cells past the last")))?;
            let own = cells[next_cell as usize..end as usize].to_vec();
            let mut covered = 0u32;
            for cell in &own {
                let boxed = (0..3).all(|k| {
                    cell.min[k].is_finite() && cell.max[k].is_finite() && cell.min[k] <= cell.max[k]
                });
                if cell.first != covered || cell.count == 0 || cell.count > CELL_RECORDS || !boxed {
                    return Err(bad(format!("set {index} has a cell that is not valid")));
                }
                covered += cell.count;
            }
            if covered != row.record_count {
                return Err(bad(format!(
                    "set {index}: its cells do not cover its records"
                )));
            }
            next_cell = end;
            next_record = next_record
                .checked_add(covered)
                .filter(|end| *end <= record_count)
                .ok_or_else(|| bad(format!("set {index} has records past the last")))?;
            let from = row.name_offset as usize;
            let name = names
                .get(from..from.saturating_add(row.name_length as usize))
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .ok_or_else(|| bad(format!("set {index} has no valid name")))?;
            sets.push(MeshInstanceSet {
                name: name.to_owned(),
                first_record: row.first_record,
                record_count: covered,
                cells: own,
            });
        }
        if next_cell != cell_count || next_record != record_count {
            return Err(bad("the file has cells or records of no set"));
        }
        Ok(Self { sets, records_at })
    }

    /// Reads `count` records of set `set` from its record `first` on.
    pub fn records(
        &self,
        reader: &mut (impl Read + Seek),
        set: usize,
        first: u32,
        count: u32,
    ) -> io::Result<Vec<MeshInstanceRecord>> {
        let row = self
            .sets
            .get(set)
            .ok_or_else(|| bad(format!("the file has no set {set}")))?;
        if first
            .checked_add(count)
            .is_none_or(|end| end > row.record_count)
        {
            return Err(bad("records past the set's last"));
        }
        let at = self.records_at + (u64::from(row.first_record) + u64::from(first)) * ROW_BYTES;
        rows(reader, at, count)
    }
}

/// Interleaves the low 21 bits of three numbers.
fn morton(q: [u64; 3]) -> u64 {
    let spread = |mut v: u64| {
        for (shift, mask) in [
            (32, 0x1f_0000_0000_ffff),
            (16, 0x1f_0000_ff00_00ff),
            (8, 0x100f_00f0_0f00_f00f),
            (4, 0x10c3_0c30_c30c_30c3),
            (2, 0x1249_2492_4924_9249),
        ] {
            v = (v | (v << shift)) & mask;
        }
        v
    };
    spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2)
}

/// Sorts `records` so neighbours in the list are neighbours in space, and cuts
/// them into cells.
pub fn sort_into_cells(records: &mut [MeshInstanceRecord]) -> Vec<MeshInstanceCell> {
    let bounds = |records: &[MeshInstanceRecord]| {
        records.iter().fold(
            ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
            |(min, max), r| {
                (
                    std::array::from_fn(|k| min[k].min(r.position[k])),
                    std::array::from_fn(|k| max[k].max(r.position[k])),
                )
            },
        )
    };
    let (low, high) = bounds(records);
    let edge = (0..3).fold(1e-9f64, |e, k| {
        e.max(f64::from(high[k]) - f64::from(low[k]))
    });
    records.sort_by_cached_key(|r| {
        morton(std::array::from_fn(|k| {
            ((f64::from(r.position[k]) - f64::from(low[k])) / edge * f64::from(0x1f_ffffu32)) as u64
        }))
    });
    let mut first = 0;
    records
        .chunks(CELL_RECORDS as usize)
        .map(|chunk| {
            let (min, max) = bounds(chunk);
            let cell = MeshInstanceCell {
                min,
                first,
                max,
                count: chunk.len() as u32,
            };
            first += cell.count;
            cell
        })
        .collect()
}

/// Writes a file of `sets`, each a name and its records (which it sorts).
pub fn write_mesh_instances(
    out: &mut impl Write,
    sets: &mut [(String, Vec<MeshInstanceRecord>)],
) -> io::Result<()> {
    let count = |n: usize| u32::try_from(n).map_err(|_| bad("too many for one file"));
    let cells: Vec<Vec<MeshInstanceCell>> = sets
        .iter_mut()
        .map(|(_, records)| sort_into_cells(records))
        .collect();
    let mut table = Vec::with_capacity(sets.len());
    let mut names = Vec::new();
    let (mut first_cell, mut first_record) = (0usize, 0usize);
    for ((name, records), cells) in sets.iter().zip(&cells) {
        table.push(SetRow {
            name_offset: count(names.len())?,
            name_length: count(name.len())?,
            first_cell: count(first_cell)?,
            cell_count: count(cells.len())?,
            first_record: count(first_record)?,
            record_count: count(records.len())?,
            custom_at: 0,
            custom_floats: 0,
        });
        names.extend_from_slice(name.as_bytes());
        first_cell += cells.len();
        first_record += records.len();
    }
    let cells_at = HEADER_BYTES + ROW_BYTES * sets.len() as u64;
    let records_at = cells_at + ROW_BYTES * first_cell as u64;
    let names_at = records_at + ROW_BYTES * first_record as u64;
    out.write_all(&MESH_INSTANCES_MAGIC)?;
    for word in [
        MESH_INSTANCES_VERSION,
        count(sets.len())?,
        count(first_cell)?,
        count(first_record)?,
    ] {
        out.write_all(&word.to_le_bytes())?;
    }
    for at in [HEADER_BYTES, cells_at, records_at, names_at] {
        out.write_all(&at.to_le_bytes())?;
    }
    out.write_all(&count(names.len())?.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;
    out.write_all(bytemuck::cast_slice(&table))?;
    for cells in &cells {
        out.write_all(bytemuck::cast_slice(cells))?;
    }
    for (_, records) in sets.iter() {
        out.write_all(bytemuck::cast_slice(records))?;
    }
    out.write_all(&names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A few turns, stretches, a shear and a mirror, at sizes from a
    /// millimetre to a kilometre.
    fn matrices() -> Vec<[[f32; 3]; 3]> {
        let (s, c) = 0.7f32.sin_cos();
        let mut out = Vec::new();
        for size in [1e-3f32, 0.37, 1.0, 1.0001, 2.0, 25.0, 1000.0] {
            out.push([
                [c * size, s * size, 0.0],
                [-s * size, c * size, 0.0],
                [0.0, 0.0, size],
            ]);
            out.push([
                [-size, 0.0, 0.0],
                [0.0, c * size, s * size],
                [0.0, -s * size, c * size],
            ]);
            out.push([
                [size, 0.0, 0.0],
                [0.4 * size, size, 0.0],
                [0.0, 0.1 * size, 0.02 * size],
            ]);
        }
        out
    }

    fn det(m: [[f32; 3]; 3]) -> f32 {
        let [a, b, c] = m;
        a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1])
            + c[0] * (a[1] * b[2] - a[2] * b[1])
    }

    #[test]
    fn a_record_holds_any_affine_matrix_to_its_stated_error() {
        for m in matrices() {
            let record = MeshInstanceRecord::new([1.5, -2.0, 3e4], m, 9).unwrap();
            assert_eq!(record.position, [1.5, -2.0, 3e4], "positions are exact");
            let largest = m.iter().flatten().fold(0f32, |a, v| a.max(v.abs()));
            let held = record.columns();
            for (a, b) in m.iter().flatten().zip(held.iter().flatten()) {
                assert!((a - b).abs() <= largest * 2.0 * 1.6e-5, "{a} became {b}");
            }
            assert_eq!(det(m) < 0.0, det(held) < 0.0, "a mirror stays a mirror");
        }
    }

    #[test]
    fn the_exponent_is_the_smallest_that_holds_the_matrix() {
        let of = |v: f32| {
            MeshInstanceRecord::new([0.0; 3], [[v, 0.0, 0.0], [0.0; 3], [0.0; 3]], 0).unwrap()
        };
        assert_eq!((of(1.0).exponent, of(1.0).axes[0]), (0, 32767));
        assert_eq!(
            (of(0.5).exponent, of(2.0).exponent, of(2.1).exponent),
            (-1, 1, 2)
        );
        assert_eq!(of(0.0).axes, [0; 9]);
        assert!(MeshInstanceRecord::new([f32::NAN, 0.0, 0.0], [[0.0; 3]; 3], 0).is_none());
        assert!(MeshInstanceRecord::new([0.0; 3], [[f32::INFINITY; 3]; 3], 0).is_none());
    }

    fn scattered(count: usize) -> Vec<MeshInstanceRecord> {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        (0..count)
            .map(|_| {
                let p = [next() * 900.0, next() * 40.0, next() * 900.0];
                MeshInstanceRecord::new(
                    p,
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    random_of(p),
                )
                .unwrap()
            })
            .collect()
    }

    #[test]
    fn a_file_gives_back_its_sets() {
        let mut sets = vec![
            ("rocks/a.mesh".to_owned(), scattered(1000)),
            (String::new(), Vec::new()),
            ("b.mesh".to_owned(), scattered(65)),
        ];
        let mut file = Vec::new();
        write_mesh_instances(&mut file, &mut sets).unwrap();
        let mut reader = Cursor::new(&file);
        let index = MeshInstanceIndex::read(&mut reader).unwrap();
        assert_eq!(index.sets.len(), 3);
        for (at, (name, records)) in sets.iter().enumerate() {
            let set = &index.sets[at];
            assert_eq!(
                (&set.name, set.record_count as usize),
                (name, records.len())
            );
            assert_eq!(
                &index.records(&mut reader, at, 0, set.record_count).unwrap(),
                records
            );
            for cell in &set.cells {
                let own = &records[cell.first as usize..(cell.first + cell.count) as usize];
                assert!(own
                    .iter()
                    .all(|r| (0..3).all(|k| (cell.min[k]..=cell.max[k]).contains(&r.position[k]))));
            }
        }
        assert_eq!(index.sets[2].cells.len(), 2);
        assert!(
            index.records(&mut reader, 2, 60, 6).is_err(),
            "no record past the set's"
        );
    }

    /// Written by the script of `docs/public/docs/engine-dev/geometry/mesh-instance-sets.md`.
    #[test]
    fn a_file_a_script_wrote_is_read() {
        let mut reader = Cursor::new(include_bytes!("../tests/script.meshinstances"));
        let index = MeshInstanceIndex::read(&mut reader).unwrap();
        let read: Vec<_> = index
            .sets
            .iter()
            .map(|set| (set.name.as_str(), set.record_count, set.cells.len()))
            .collect();
        assert_eq!(read, [("a.mesh", 100, 2), ("b.mesh", 3, 1)]);
        let mut records = index.records(&mut reader, 0, 0, 100).unwrap();
        assert!(records.iter().all(|r| r.random == random_of(r.position)));
        assert_eq!(
            sort_into_cells(&mut records),
            index.sets[0].cells,
            "sorted and cut as here"
        );
        // Set b, by its own random values: turned about y, stretched, mirrored.
        let mut b = index.records(&mut reader, 1, 0, 3).unwrap();
        b.sort_by_key(|r| r.random);
        assert_eq!(b.iter().map(|r| r.random).collect::<Vec<_>>(), [7, 8, 9]);
        let expected = [
            [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            [[2.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 0.5]],
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ];
        for (record, axes) in b.iter().zip(expected) {
            for (a, b) in record.columns().iter().flatten().zip(axes.iter().flatten()) {
                assert!((a - b).abs() <= 16.0 * 2e-5, "{a} for {b}");
            }
        }
    }

    #[test]
    fn a_damaged_file_is_refused() {
        let mut file = Vec::new();
        write_mesh_instances(&mut file, &mut [("a".to_owned(), scattered(200))]).unwrap();
        let read = |bytes: &[u8]| MeshInstanceIndex::read(&mut Cursor::new(bytes));
        assert!(read(&file).is_ok());
        assert!(read(&file[..file.len() - 40]).is_err(), "cut short");
        assert!(
            read(b"{\"version\":1}").is_err(),
            "the format before this one"
        );
        for (at, value) in [
            (8usize, 3u32),
            (16, u32::MAX),
            (20, 199),
            (64 + 12, 99),
            (96 + 28, 65),
        ] {
            let mut broken = file.clone();
            broken[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(read(&broken).is_err(), "word at {at}");
        }
    }

    #[test]
    fn a_million_records_are_written_and_read() {
        let mut sets = [("a".to_owned(), scattered(1_000_000))];
        let mut file = Vec::new();
        write_mesh_instances(&mut file, &mut sets).unwrap();
        let mut reader = Cursor::new(&file);
        let index = MeshInstanceIndex::read(&mut reader).unwrap();
        assert_eq!(index.sets[0].cells.len(), 15_625);
        assert_eq!(
            index.records(&mut reader, 0, 999_990, 10).unwrap(),
            sets[0].1[999_990..]
        );
        // Neighbours: a cell is small beside the 900 m the records fill.
        let mean = index.sets[0]
            .cells
            .iter()
            .map(|c| c.max[0] - c.min[0])
            .sum::<f32>()
            / 15_625.0;
        assert!(mean < 45.0, "a cell is {mean} m wide on average");
    }
}
