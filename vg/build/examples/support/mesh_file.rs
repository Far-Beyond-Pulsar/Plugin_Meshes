//! What a cook reads and writes of a `.mesh` file (version 5; the layout is
//! `meshes_component::mesh_cache`'s): the header, vertices, indices, the
//! sections, and the cluster data at the end.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const HEADER: usize = 81;
const VERTEX: usize = 40;
/// Where the header holds the length of the cluster data.
const CLUSTERS_LEN: usize = 48;

pub struct Head {
    raw: [u8; HEADER],
    pub vertices: usize,
    pub indices: usize,
    meta: usize,
    /// Bytes of cluster data at the end.
    pub clusters: u64,
    pub content: [u64; 2],
    sections: Vec<(usize, usize)>,
    pub wants_virtual_geometry: bool,
    pub translucent: bool,
}

pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub attributes: Vec<u8>,
    pub indices: Vec<u32>,
    pub materials: Vec<u32>,
}

impl Head {
    /// The header and metadata of the file, and whether its cluster data is
    /// what this builder makes.
    pub fn read(path: &Path, keep_cover: bool) -> Result<(Self, bool), String> {
        let e = |e: std::io::Error| e.to_string();
        let mut file = File::open(path).map_err(e)?;
        let mut raw = [0u8; HEADER];
        file.read_exact(&mut raw).map_err(e)?;
        let u = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        if &raw[0..4] != b"PMSH" || raw[4..8] != 5u32.to_le_bytes() {
            return Err("not a version 5 .mesh".into());
        }
        let mut head = Self {
            raw,
            vertices: u(8) as usize,
            indices: u(16) as usize,
            meta: u(40) as usize,
            clusters: u(CLUSTERS_LEN),
            content: [u(24), u(32)],
            sections: Vec::new(),
            wants_virtual_geometry: false,
            translucent: false,
        };
        let size = file.metadata().map_err(e)?.len();
        if size != head.clusters_at() + head.clusters {
            return Err("its length does not match its header".into());
        }
        file.seek(SeekFrom::Start((head.meta_at()) as u64)).map_err(e)?;
        let mut meta = vec![0u8; head.meta];
        file.read_exact(&mut meta).map_err(e)?;
        let meta: serde_json::Value = serde_json::from_slice(&meta).map_err(|e| e.to_string())?;
        for s in meta[0].as_array().into_iter().flatten() {
            let n = |k: &str| s[k].as_u64().unwrap_or(0) as usize;
            head.sections.push((n("first_index"), n("index_count")));
        }
        head.translucent = meta[1]
            .as_array()
            .into_iter()
            .flatten()
            .any(|s| s["surface"]["alpha"].as_f64().is_some_and(|a| a < 0.999));
        head.wants_virtual_geometry = meta[2]["virtual_geometry"].as_bool().unwrap_or(false);
        let mut stored = [0u8; std::mem::size_of::<helio_vg_format::VgeoHeader>()];
        let current = head.clusters >= stored.len() as u64 && {
            file.read_exact(&mut stored).map_err(e)?;
            let h: helio_vg_format::VgeoHeader = bytemuck::pod_read_unaligned(&stored);
            h.magic == helio_vg_format::VGEO_MAGIC
                && h.version == helio_vg_format::FORMAT_VERSION
                && h.content_id == head.content
                && helio_vg_build::is_current_cook(&h)
                && helio_vg_build::keeps_cover(&h) == keep_cover
        };
        Ok((head, current))
    }

    fn meta_at(&self) -> usize {
        HEADER + self.vertices * VERTEX + self.indices * 4
    }

    fn clusters_at(&self) -> u64 {
        (self.meta_at() + self.meta) as u64
    }

    /// The geometry as the engine hands it to the builder.
    pub fn load(&self, path: &Path) -> Result<Mesh, String> {
        let e = |e: std::io::Error| e.to_string();
        let mut file = std::io::BufReader::with_capacity(1 << 20, File::open(path).map_err(e)?);
        let mut raw = [0u8; HEADER];
        file.read_exact(&mut raw).map_err(e)?;
        if raw != self.raw {
            return Err("it changed meanwhile".into());
        }
        let mut positions = Vec::with_capacity(self.vertices);
        let mut attributes =
            Vec::with_capacity(self.vertices * helio_vg_format::ATTR_STRIDE as usize);
        let mut mapped = self.vertices == 0;
        let mut v = [0u8; VERTEX];
        for _ in 0..self.vertices {
            file.read_exact(&mut v).map_err(e)?;
            let f = |o: usize| f32::from_le_bytes(v[o..o + 4].try_into().unwrap());
            let w = |o: usize| u32::from_le_bytes(v[o..o + 4].try_into().unwrap());
            // The vertex keeps its second uv as unorm16.
            let q = |x: f32| f32::from((x.clamp(0.0, 1.0) * 65535.0).round() as u16) / 65535.0;
            positions.push([f(0), f(4), f(8)]);
            let uv = [f(16), f(20)];
            mapped |= uv != [0.0; 2];
            attributes.extend_from_slice(&helio_vg_format::attr_record(
                w(32),
                w(36),
                f(12),
                uv,
                [q(f(24)), q(f(28))],
            ));
        }
        if !mapped {
            // The engine projects uvs on it when it loads it.
            return Err("it has no texture coordinates: the editor has to prepare it".into());
        }
        let mut indices = vec![0u32; self.indices / 3 * 3];
        file.read_exact(bytemuck::cast_slice_mut(&mut indices)).map_err(e)?;
        let mut materials = vec![0u32; self.indices / 3];
        for (section, &(first, count)) in self.sections.iter().enumerate() {
            let to = ((first / 3) + count / 3).min(materials.len());
            if let Some(tris) = materials.get_mut(first / 3..to) {
                tris.fill(section as u32);
            }
        }
        Ok(Mesh { positions, attributes, indices, materials })
    }

    /// Replaces the file by itself with `clusters` as its cluster data.
    pub fn store(&self, path: &Path, clusters: &[u8]) -> Result<(), String> {
        let temporary = path.with_extension("mesh.cook.tmp");
        let written = self.write(path, &temporary, clusters);
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        written
    }

    fn write(&self, path: &Path, temporary: &Path, clusters: &[u8]) -> Result<(), String> {
        let e = |e: std::io::Error| e.to_string();
        let mut source = File::open(path).map_err(e)?;
        let mut raw = [0u8; HEADER];
        source.read_exact(&mut raw).map_err(e)?;
        if raw != self.raw {
            return Err("it changed meanwhile".into());
        }
        raw[CLUSTERS_LEN..CLUSTERS_LEN + 8].copy_from_slice(&(clusters.len() as u64).to_le_bytes());
        let mut out = File::create(temporary).map_err(e)?;
        out.write_all(&raw).map_err(e)?;
        let rest = self.clusters_at() - HEADER as u64;
        if std::io::copy(&mut Read::by_ref(&mut source).take(rest), &mut out).map_err(e)? != rest {
            return Err("it changed meanwhile".into());
        }
        out.write_all(clusters).map_err(e)?;
        drop((source, out));
        std::fs::rename(temporary, path).map_err(e)
    }
}
