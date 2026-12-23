//! Cooks the virtual geometry of `.mesh` files from the command line: profiles the builder.
use helio_vg_build::*;
use std::collections::BTreeMap;
use std::time::Instant;

#[path = "support/process.rs"]
mod process;

fn main() {
    let mut threads = 0usize;
    let mut out: Option<std::path::PathBuf> = None;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--threads" => threads = args.next().unwrap().parse().unwrap(),
            "--out" => out = Some(args.next().unwrap().into()),
            _ => files.push(std::path::PathBuf::from(a)),
        }
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    for path in files {
        let t0 = Instant::now();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..4], b"PMSH");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 5);
        let u = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()) as usize;
        let (nv, ni, meta) = (u(8), u(16), u(40));
        let content = [u(24) as u64, u(32) as u64];
        let v0 = 56 + 25;
        let i0 = v0 + nv * 40;
        let m0 = i0 + ni * 4;
        let f = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let w = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let mut positions = Vec::with_capacity(nv);
        let mut attributes = Vec::with_capacity(nv * 16);
        for i in 0..nv {
            let o = v0 + i * 40;
            positions.push([f(o), f(o + 4), f(o + 8)]);
            let q = |x: f32| f32::from((x.clamp(0.0, 1.0) * 65535.0).round() as u16) / 65535.0;
            attributes.extend_from_slice(&helio_vg_format::attr_record(
                w(o + 32), w(o + 36), f(o + 12), [f(o + 16), f(o + 20)], [q(f(o + 24)), q(f(o + 28))],
            ));
        }
        let indices: Vec<u32> = (0..ni).map(|i| w(i0 + i * 4)).collect();
        let json: serde_json::Value = serde_json::from_slice(&bytes[m0..m0 + meta]).unwrap();
        let mut mat = vec![0u32; ni / 3];
        for (k, s) in json[0].as_array().unwrap().iter().enumerate() {
            let a = s["first_index"].as_u64().unwrap() as usize / 3;
            let n = s["index_count"].as_u64().unwrap() as usize / 3;
            mat[a..a + n].fill(k as u32);
        }
        drop(bytes);
        let input = MeshInput { positions: &positions, attributes: &attributes, attribute_stride: 16, indices: &indices, tri_material: &mat };
        let load = t0.elapsed().as_secs_f64();
        let mut stages: BTreeMap<Stage, (f64, f64)> = BTreeMap::new();
        let start = (Instant::now(), process::cpu_seconds());
        let mut last = start;
        let r = build_vgeo_observed(&input, &BuildOptions { content_id: content, resident_levels: 2 }, &mut |s| {
            let now = (Instant::now(), process::cpu_seconds());
            let e = stages.entry(s).or_default();
            e.0 += (now.0 - last.0).as_secs_f64();
            e.1 += now.1 - last.1;
            last = now;
        });
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let wall = start.0.elapsed().as_secs_f64();
        let cpu = process::cpu_seconds() - start.1;
        println!("{name}: {} tris, load {load:.2} s, build {wall:.2} s, cpu {cpu:.1} s ({:.1} cores), {:.0} tris/s, peak {} MiB, {}",
            ni / 3, cpu / wall, ni as f64 / 3.0 / wall, process::peak_bytes() >> 20,
            match &r { Ok(b) => format!("{} KiB", b.len() >> 10), Err(e) => format!("{e}") });
        for (s, (w, c)) in &stages {
            println!("    {:10} {w:8.2} s wall {c:8.1} s cpu {:5.1} cores", format!("{s:?}"), c / w.max(1e-9));
        }
        if let (Ok(b), Some(d)) = (&r, &out) {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join(format!("{name}.vgeo")), b).unwrap();
        }
    }
}
