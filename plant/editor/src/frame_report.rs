//! The renderer's Clade frame report (`helio_vg_format::report::CladeFrameReport`, read with
//! `VgRuntime::clade_report()` after `set_report_requested(true)`), and how the report panel shows it. The
//! counts are clusters (a part is judged by its lead part), not whole placements: a placement's frustum and
//! occlusion rejections are in `VgCullStats`, not here. The preview binds it: `PlantPreview::clade_report` reaches the
//! renderer's `VgRuntime` through `GpuRenderer::with_host_part` and leases the counting for two seconds at a time;
//! with no live sample `CladeEditor::frame_report` is None and the panel shows the CPU estimate, labelled.

pub use helio_vg_format::report::CladeFrameReport;

/// Levels in the report.
pub const LEVELS: usize = helio_vg_format::report::LEVELS;

/// The panel's lines, in funnel order.
pub fn lines(r: &CladeFrameReport) -> Vec<(String, String)> {
    let (clusters, triangles) = r.totals();
    vec![
        ("Instances".into(), format!("{} walked, {} not resident, {} as impostor", r.instances_walked, r.instances_not_ready, r.instances_impostor)),
        ("Clusters".into(), format!("{} drawn: {} kept, {} thinned out, {} enlarged under 2x, {} over 2x", clusters, r.clusters_kept, r.clusters_thinned, r.clusters_enlarged, r.clusters_enlarged_more)),
        ("Triangles".into(), triangles.to_string()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_and_lines_follow_the_counters() {
        let mut r = CladeFrameReport::default();
        r.level_triangles[0] = 10;
        r.level_triangles[3] = 5;
        r.level_clusters[0] = 2;
        assert_eq!(r.totals(), (2, 15));
        assert_eq!(lines(&r).len(), 3);
    }
}
