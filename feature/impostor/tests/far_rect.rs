//! The far proxy's geometry (`vs_far` in `impostor_gbuffer.wgsl`), checked on the CPU: the
//! rectangle must cover the silhouette of the box seen from the eye and lie nearer the eye than any
//! point of the box, so that a ray through any pixel of the box meets the rectangle first.

type V = [f32; 3];

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> V {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}
fn abs(a: V) -> V {
    [a[0].abs(), a[1].abs(), a[2].abs()]
}

/// The rectangle as the shader builds it: its center, axes and half extents.
fn rectangle(eye: V, lo: V, hi: V) -> (V, V, V, [f32; 2]) {
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let half = [
        0.5 * (hi[0] - lo[0]),
        0.5 * (hi[1] - lo[1]),
        0.5 * (hi[2] - lo[2]),
    ];
    let v = norm(sub(eye, center));
    let axis = if v[1].abs() > 0.99 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let r = norm(cross(axis, v));
    let u = cross(v, r);
    let at = [
        center[0] + v[0] * dot(abs(v), half),
        center[1] + v[1] * dot(abs(v), half),
        center[2] + v[2] * dot(abs(v), half),
    ];
    (at, r, u, [dot(abs(r), half), dot(abs(u), half)])
}

#[test]
fn the_rectangle_covers_the_box_s_silhouette_and_lies_in_front_of_it() {
    let lo = [-3.0, 0.0, -2.0];
    let hi = [4.0, 14.0, 5.0];
    let center = [0.5, 7.0, 1.5];
    let eyes: [V; 6] = [
        [300.0, 1.5, 40.0],
        [-250.0, 90.0, 10.0],
        [10.0, 600.0, 10.0],
        [0.5, 7.0, 900.0],
        [400.0, -50.0, -300.0],
        [5.0, 8.0, 260.0],
    ];
    for eye in eyes {
        let (at, r, u, ext) = rectangle(eye, lo, hi);
        let v = norm(sub(eye, center));
        for i in 0..8 {
            let corner = [
                if i & 1 == 0 { lo[0] } else { hi[0] },
                if i & 2 == 0 { lo[1] } else { hi[1] },
                if i & 4 == 0 { lo[2] } else { hi[2] },
            ];
            // The ray from the eye to the corner meets the rectangle's plane before the corner...
            let ray = sub(corner, eye);
            let t = dot(sub(at, eye), v) / dot(ray, v);
            assert!(
                t > 0.0 && t <= 1.0 + 1e-4,
                "eye {eye:?} corner {corner:?}: t {t}"
            );
            // ...inside the rectangle.
            let hit = [
                eye[0] + ray[0] * t,
                eye[1] + ray[1] * t,
                eye[2] + ray[2] * t,
            ];
            let local = sub(hit, at);
            assert!(
                dot(local, r).abs() <= ext[0] + 1e-3,
                "eye {eye:?} corner {corner:?}: r"
            );
            assert!(
                dot(local, u).abs() <= ext[1] + 1e-3,
                "eye {eye:?} corner {corner:?}: u"
            );
        }
    }
}
