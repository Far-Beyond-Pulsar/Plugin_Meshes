//! A damaged `.vgeo` file is refused by the reader, never a panic.

mod common;

use helio_vg_build::*;

fn read(bytes: &[u8]) {
    let Ok(reader) = VgeoReader::parse(bytes) else {
        return;
    };
    for id in 0..reader.page_dir.len() as u32 {
        let Ok(page) = reader.page(id) else {
            continue;
        };
        // A damaged page may claim any number of clusters; the first that is
        // not there ends it.
        for i in 0..page.header.cluster_count {
            if page.cluster(i).is_err() {
                break;
            }
            let _ = page.cluster_bounds(i);
            let _ = page.decode_cluster(i);
            let _ = page.skin(i);
            let _ = page.vertex_parts(i);
        }
    }
    for group in 0..reader.group_refs.len() as u32 {
        let _ = reader.group_clusters(group);
    }
}

#[test]
fn a_damaged_file_is_refused() {
    let mesh = common::icosphere(2);
    let valid = build_vgeo(&mesh.input(), &BuildOptions::default()).expect("builds");
    pulsar_fuzz::survives(&pulsar_fuzz::bytes(&valid, 300), read);
}
