//! The CPU reference of the orthographic shadow-face cut (`reference::face_cut`) on the
//! synthetic DAG: clusters along +X, unit-radius leaves at `x = 2 i`.

mod common;

use common::{bounds_of, build, check_paths, SynthDag};
use helio_pass_vg_cull::reference::{
    face_cut, project_error_ortho, OrthoFace, RefBox, RefInstance,
};
use helio_pass_vg_cull::INF_ERROR;
use helio_vg_format::{GpuVgInstance, INST_ENABLED};

/// A face looking down -Z.
fn face(centre_x: f32, half_extent: f32, texels: u32) -> OrthoFace {
    OrthoFace {
        right: [1.0, 0.0, 0.0],
        down: [0.0, -1.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        centre: [centre_x, 0.0, 0.0],
        half_extent,
        texels,
    }
}

/// A face that holds the whole DAG of 64 leaves, one texel per world unit.
fn wide() -> OrthoFace {
    face(63.0, 200.0, 400)
}

fn instance_at(t: [f32; 3]) -> RefInstance {
    RefInstance::translated_scaled(
        t,
        1.0,
        GpuVgInstance {
            asset_slot: 0,
            flags: INST_ENABLED,
            lod_error_scale: 1.0,
            object_row: 0,
        },
    )
}

fn cut(dag: &SynthDag, resident: &[bool], f: &OrthoFace, inst: &RefInstance, tau: f32) -> Vec<u32> {
    let (slots, lookup, bounds) = (dag.slots(resident), dag.lookup(), dag.bounds());
    face_cut(f, inst, &dag.asset(&slots, &lookup, &bounds), tau)
}

fn triangles(dag: &SynthDag, drawn: &[u32]) -> u32 {
    drawn
        .iter()
        .map(|&s| dag.clusters[dag.index_of(s)].tri_count())
        .sum()
}

const TAUS: [f32; 9] = [0.5, 1.0, 2.0, 3.0, 7.0, 15.0, 31.0, 63.0, 1000.0];

#[test]
fn the_error_is_in_texels_and_the_root_error_is_over_every_threshold() {
    assert_eq!(project_error_ortho(&face(0.0, 50.0, 200), 3.0), 6.0);
    assert_eq!(project_error_ortho(&wide(), INF_ERROR), 3.0e38);
}

#[test]
fn clusters_outside_the_face_are_never_listed_and_those_inside_are() {
    let dag = build(64, false);
    let all = vec![true; dag.page_count()];
    let inst = instance_at([0.0; 3]);
    // Leaf i spans [2i - 1, 2i + 1]; this face spans [4.5, 15.5], so it holds leaves 2..=8.
    let narrow = face(10.0, 5.5, 11);
    let drawn = cut(&dag, &all, &narrow, &inst, 0.5);
    let mut x: Vec<f32> = drawn
        .iter()
        .map(|&s| dag.clusters[dag.index_of(s)].sphere[0])
        .collect();
    x.sort_by(f32::total_cmp);
    assert_eq!(x, (2..=8).map(|i| 2.0 * i as f32).collect::<Vec<_>>());

    // At any threshold it is the whole face's cut less what lies beyond the side planes.
    for tau in TAUS {
        // Same texel size as `narrow`, so the same levels.
        let whole = cut(&dag, &all, &face(63.0, 200.0, 400), &inst, tau);
        let inside: Vec<u32> = whole
            .iter()
            .copied()
            .filter(|&s| {
                !narrow.excludes(&RefBox::new(
                    &inst,
                    &bounds_of(&dag.clusters[dag.index_of(s)]),
                ))
            })
            .collect();
        assert_eq!(cut(&dag, &all, &narrow, &inst, tau), inside, "tau {tau}");
    }

    // Wholly beside the face, across either of its axes: nothing.
    for t in [
        [1000.0, 0.0, 0.0],
        [-1000.0, 0.0, 0.0],
        [0.0, 1000.0, 0.0],
        [0.0, -1000.0, 0.0],
    ] {
        for tau in TAUS {
            assert!(
                cut(&dag, &all, &wide(), &instance_at(t), tau).is_empty(),
                "{t:?} tau {tau}"
            );
        }
    }
}

#[test]
fn the_cut_has_no_holes() {
    for interleave in [false, true] {
        let dag = build(64, interleave);
        let all = vec![true; dag.page_count()];
        let root_only = dag.close_upward(
            &(0..dag.page_count())
                .map(|g| g == dag.root_group())
                .collect::<Vec<_>>(),
        );
        for resident in [&all, &root_only] {
            for tau in TAUS {
                let drawn = cut(&dag, resident, &wide(), &instance_at([0.0; 3]), tau);
                check_paths(&dag, &drawn, &format!("interleave={interleave} tau={tau}"));
            }
        }
    }
}

#[test]
fn the_triangle_count_never_rises_with_the_threshold() {
    let dag = build(64, true);
    let all = vec![true; dag.page_count()];
    let counts: Vec<u32> = TAUS
        .iter()
        .map(|&tau| triangles(&dag, &cut(&dag, &all, &wide(), &instance_at([0.0; 3]), tau)))
        .collect();
    assert!(counts.windows(2).all(|w| w[1] <= w[0]), "{counts:?}");
    assert!(counts[counts.len() - 1] < counts[0], "{counts:?}");
}

#[test]
fn distance_along_the_light_does_not_change_the_cut() {
    let dag = build(64, false);
    let all = vec![true; dag.page_count()];
    for tau in TAUS {
        let here = cut(&dag, &all, &wide(), &instance_at([0.0; 3]), tau);
        assert!(!here.is_empty());
        for z in [-1.0e5, -300.0, 300.0, 1.0e5] {
            assert_eq!(
                cut(&dag, &all, &wide(), &instance_at([0.0, 0.0, z]), tau),
                here,
                "z {z} tau {tau}"
            );
        }
    }
}
