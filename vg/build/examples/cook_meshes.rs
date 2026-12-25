//! Prepares the virtual geometry of `.mesh` files from the command line, as
//! the editor does when it opens them: the cluster data goes into the file,
//! which the editor then reads as is.
//!
//! ```text
//! cook_meshes [options] <file or folder>...
//!   --list         only say what each file needs
//!   --force        also files whose cluster data is current
//!   --every        also meshes whose settings do not ask for virtual geometry
//!   --keep-cover   as the project setting Keep Thin Shapes: thin things do not fade with distance
//!   --threads N    worker threads (default: all but two)
//!   --memory-gib G most memory the builds may take together (default: half of what is free)
//!   --profile      one at a time, with the time, processor time and memory of each stage
//!   --out DIR      write `.vgeo` files there and leave the meshes alone
//! ```
//!
//! Files are done largest first, as many at once as the memory allows. A file is
//! replaced only when its cluster data is complete, so stopping loses nothing
//! but the builds under way; run it again to go on.

// A command-line tool outside the engine: it has no virtual file system.
#![allow(clippy::disallowed_methods)]

use helio_vg_build::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[path = "support/mesh_file.rs"]
mod mesh_file;
#[path = "support/process.rs"]
mod process;

use mesh_file::Head;

#[derive(Default)]
struct Options {
    list: bool,
    force: bool,
    every: bool,
    keep_cover: bool,
    profile: bool,
    threads: Option<usize>,
    memory: Option<f64>,
    out: Option<PathBuf>,
    paths: Vec<PathBuf>,
}

fn options() -> Result<Options, String> {
    let mut o = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--list" => o.list = true,
            "--force" => o.force = true,
            "--every" => o.every = true,
            "--keep-cover" => o.keep_cover = true,
            "--profile" => o.profile = true,
            "--threads" => o.threads = Some(value()?.parse().map_err(|_| "--threads: a number")?),
            "--memory-gib" => {
                o.memory = Some(value()?.parse().map_err(|_| "--memory-gib: a number")?)
            }
            "--out" => o.out = Some(value()?.into()),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => o.paths.push(a.into()),
        }
    }
    if o.paths.is_empty() {
        return Err("no file or folder given".into());
    }
    Ok(o)
}

fn find(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .collect();
        entries.sort();
        for e in entries {
            if e.is_dir() || e.extension().is_some_and(|x| x == "mesh") {
                find(&e, out);
            }
        }
    } else {
        out.push(path.into());
    }
}

fn name(path: &Path) -> String {
    path.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Builds one file; what to say about it.
fn cook(path: &Path, head: &Head, o: &Options) -> Result<String, String> {
    let started = Instant::now();
    let mesh = head.load(path)?;
    let input = MeshInput {
        positions: &mesh.positions,
        attributes: &mesh.attributes,
        attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
        indices: &mesh.indices,
        tri_material: &mesh.materials,
    };
    let loaded = started.elapsed().as_secs_f64();
    let options = BuildOptions {
        content_id: head.content,
        resident_levels: 2,
    };
    let mut stages: BTreeMap<Stage, (f64, f64)> = BTreeMap::new();
    let begin = (Instant::now(), process::cpu_seconds());
    let mut last = begin;
    let built = build_vgeo_observed(&input, None, &options, o.keep_cover, &mut |stage| {
        let now = (Instant::now(), process::cpu_seconds());
        let sum = stages.entry(stage).or_default();
        sum.0 += (now.0 - last.0).as_secs_f64();
        sum.1 += now.1 - last.1;
        last = now;
    });
    let wall = begin.0.elapsed().as_secs_f64();
    let triangles = head.indices / 3;
    let mut said = format!(
        "{triangles} triangles, {wall:.2} s, {:.0} a second",
        triangles as f64 / wall
    );
    if o.profile {
        let cpu = last.1 - begin.1;
        said += &format!(
            "; loaded in {loaded:.2} s; {cpu:.1} s of processor time, {:.1} cores; peak {} MiB so far, {} MiB expected",
            cpu / wall,
            process::peak_bytes() >> 20,
            batch::build_memory(triangles, head.vertices) >> 20,
        );
        for (stage, (w, c)) in &stages {
            said += &format!(
                "\n    {:9}{w:8.2} s {:5.1} cores",
                format!("{stage:?}"),
                c / w.max(1e-9)
            );
        }
    }
    let bytes = built.map_err(|e| format!("{} ({said})", explain(&e, &input)))?;
    drop(mesh);
    match &o.out {
        Some(folder) => {
            let to = folder.join(name(path)).with_extension("vgeo");
            std::fs::write(&to, &bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        None => head.store(path, &bytes)?,
    }
    Ok(format!("{} KiB; {said}", bytes.len() >> 10))
}

fn main() -> std::process::ExitCode {
    let o = match options() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("cook_meshes: {e}; the options are at the top of examples/cook_meshes.rs");
            return 2.into();
        }
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = o.threads.unwrap_or(cores.saturating_sub(2)).max(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("the only pool");
    if let Some(out) = &o.out {
        if let Err(e) = std::fs::create_dir_all(out) {
            eprintln!("cook_meshes: {}: {e}", out.display());
            return 2.into();
        }
    }
    let mut files = Vec::new();
    for p in &o.paths {
        find(p, &mut files);
    }
    let failed = AtomicUsize::new(0);
    let fail = |path: &Path, why: &str| {
        failed.fetch_add(1, Ordering::Relaxed);
        println!("FAILED {}: {why}", name(path));
    };
    let mut work: Vec<(PathBuf, Head)> = Vec::new();
    let (mut current, mut unasked) = (0, 0);
    for path in files {
        match Head::read(&path, o.keep_cover) {
            Err(e) => fail(&path, &e),
            Ok((_, true)) if !o.force => current += 1,
            Ok((head, _)) if head.translucent => {
                println!("left {}: translucent surfaces stay classic", name(&path))
            }
            Ok((head, _)) if !head.wants_virtual_geometry && !o.every => unasked += 1,
            Ok((head, _)) if head.indices < 3 => println!("left {}: no triangles", name(&path)),
            Ok((head, _)) => work.push((path, head)),
        }
    }
    let costs: Vec<u64> = work
        .iter()
        .map(|(_, h)| batch::build_memory(h.indices / 3, h.vertices))
        .collect();
    let budget = match o.memory {
        Some(g) => (g * (1u64 << 30) as f64) as u64,
        None => process::free_bytes().map_or(8 << 30, |b| b / 2),
    };
    let triangles: usize = work.iter().map(|w| w.1.indices / 3).sum();
    println!(
        "{} meshes to do ({triangles} triangles), {current} are current, {unasked} do not ask for virtual geometry; {threads} threads, {:.1} GiB",
        work.len(),
        budget as f64 / (1u64 << 30) as f64
    );
    if o.list {
        for ((path, head), cost) in work.iter().zip(&costs) {
            println!(
                "{}: {} triangles, about {} MiB",
                name(path),
                head.indices / 3,
                cost >> 20
            );
        }
        return 0.into();
    }
    let started = Instant::now();
    let done = AtomicUsize::new(0);
    let at_once = if o.profile { 1 } else { threads.div_ceil(2) };
    let too_large = batch::run_within(&costs, budget, at_once, |i| {
        let (path, head) = &work[i];
        let result = cook(path, head, &o);
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        match result {
            Ok(said) => println!("{n}/{} {}: {said}", work.len(), name(path)),
            Err(e) => fail(path, &e),
        }
    });
    for i in too_large {
        fail(
            &work[i].0,
            &format!("needs about {} MiB, more than the budget", costs[i] >> 20),
        );
    }
    let seconds = started.elapsed().as_secs_f64();
    let failed = failed.into_inner();
    println!(
        "{triangles} triangles in {seconds:.1} s ({:.0} a second), {failed} failed, peak {} MiB",
        triangles as f64 / seconds.max(1e-9),
        process::peak_bytes() >> 20
    );
    u8::from(failed > 0).into()
}
