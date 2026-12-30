//! Geometry a mesh file does not hold in the form it is used in, kept in the
//! project's derived-data cache and mapped from there: the converted geometry
//! of an older `.mesh` format, the fallback cut from virtual geometry. It is
//! made once, and takes no memory of the process beyond what is read of it.
//! Without a cache (a packaged game), or where files are not mapped, it is
//! made each time and held in memory.

use helio_mesh_api::PackedVertex;
use pulsar_scenedb::{DerivedRequest, SharedSlice};

/// The vertex, index and range counts, then padding that keeps the vertices
/// aligned.
const HEADER: usize = 32;

/// Geometry as its maker gives it.
pub(crate) struct Made {
    pub vertices: Vec<PackedVertex>,
    pub indices: Vec<u32>,
    /// The first index and the index count of each section, where the maker
    /// changes them.
    pub ranges: Vec<[u32; 2]>,
}

/// The same geometry, shared.
#[derive(Debug)]
pub(crate) struct Stored {
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
    #[cfg_attr(
        not(any(feature = "gpu", test)),
        expect(
            dead_code,
            reason = "only a mesh that is drawn has sections of its own"
        )
    )]
    pub ranges: Vec<[u32; 2]>,
}

/// The geometry `request` names: mapped from the cache, or made by `make` and
/// stored there. `None` when `make` gives nothing.
pub(crate) fn derive(request: &DerivedRequest, make: impl Fn() -> Option<Made>) -> Option<Stored> {
    let in_memory = || {
        let made = make()?;
        Some(Stored {
            vertices: made.vertices.into(),
            indices: made.indices.into(),
            ranges: made.ranges,
        })
    };
    if pulsar_scenedb::derived_cache_dir().is_none() {
        return in_memory();
    }
    let bytes = pulsar_scenedb::derive_mapped(request, || {
        make()
            .map(to_bytes)
            .ok_or_else(|| "there is no geometry to store".to_owned())
    })
    .ok()?;
    from_bytes(&bytes).or_else(|| {
        pulsar_scenedb::forget_derived(request);
        in_memory()
    })
}

/// The vertex and index counts of the geometry stored for `request`, read
/// without it; `None` when none is stored.
#[cfg(feature = "gpu")]
pub(crate) fn stored_counts(request: &DerivedRequest) -> Option<[u64; 2]> {
    let read = pulsar_scenedb::derived_ranges(request, &[(0, 16)])?;
    let word = |at: usize| {
        Some(u64::from_le_bytes(
            read.first()?.get(at..at + 8)?.try_into().ok()?,
        ))
    };
    Some([word(0)?, word(8)?])
}

fn to_bytes(made: Made) -> Vec<u8> {
    let vertices: &[u8] = bytemuck::cast_slice(&made.vertices);
    let indices: &[u8] = bytemuck::cast_slice(&made.indices);
    let ranges: &[u8] = bytemuck::cast_slice(&made.ranges);
    let mut out = Vec::with_capacity(HEADER + vertices.len() + indices.len() + ranges.len());
    for count in [made.vertices.len(), made.indices.len(), made.ranges.len()] {
        out.extend_from_slice(&(count as u64).to_le_bytes());
    }
    out.resize(HEADER, 0);
    out.extend_from_slice(vertices);
    out.extend_from_slice(indices);
    out.extend_from_slice(ranges);
    out
}

fn from_bytes(bytes: &SharedSlice<u8>) -> Option<Stored> {
    let count = |at: usize| -> Option<usize> {
        let word = bytes.get(at..at + 8)?.try_into().ok()?;
        usize::try_from(u64::from_le_bytes(word)).ok()
    };
    let after =
        |start: usize, count: usize, size: usize| count.checked_mul(size)?.checked_add(start);
    let vertices = after(HEADER, count(0)?, std::mem::size_of::<PackedVertex>())?;
    let indices = after(vertices, count(8)?, 4)?;
    let end = after(indices, count(16)?, 8)?;
    if end != bytes.len() {
        return None;
    }
    let ranges = bytes[indices..end]
        .chunks_exact(8)
        .map(bytemuck::pod_read_unaligned)
        .collect();
    // SAFETY: both are plain data, valid for any bytes.
    unsafe {
        Some(Stored {
            vertices: bytes.cast(HEADER..vertices)?,
            indices: bytes.cast(vertices..indices)?,
            ranges,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made() -> Made {
        let vertices = (0..5)
            .map(|at| PackedVertex {
                position: [at as f32, 0.5, -1.0],
                ..Default::default()
            })
            .collect();
        Made {
            vertices,
            indices: vec![0, 1, 2, 2, 3, 4],
            ranges: vec![[0, 3], [3, 3]],
        }
    }

    #[test]
    fn stored_geometry_reads_back_and_damage_is_refused() {
        let bytes = to_bytes(made());
        let stored = from_bytes(&bytes.clone().into()).unwrap();
        assert_eq!(&*stored.vertices, &made().vertices[..]);
        assert_eq!(&*stored.indices, &made().indices[..]);
        assert_eq!(stored.ranges, made().ranges);
        assert!(from_bytes(&bytes[..bytes.len() - 1].to_vec().into()).is_none());
        assert!(from_bytes(&bytes[..20].to_vec().into()).is_none());
        let mut huge = bytes;
        huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(from_bytes(&huge.into()).is_none());
    }
}
