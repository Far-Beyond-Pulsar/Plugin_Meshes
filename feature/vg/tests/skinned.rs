//! A skinned instance drawn as virtual geometry, against the same mesh posed before it was
//! built: the whole graph draws both, and the images (the world normals of what is seen)
//! agree. The arm is bent out of the box its rest pose has, so a cull that tests the rest
//! pose drops it; the reference knows nothing of joints, so neither side can be wrong the
//! way the other is.
mod common;

use std::sync::Arc;

use common::*;
use glam::{Mat3, Mat4, Quat, Vec3};
use helio::Camera;
use helio_vg_build::{build_vgeo_observed, BuildOptions, MeshInput, Skin};
use helio_vg_format::skin::{blend, Influences, JointRows, PoseRow};
use helio_vg_format::{
    GpuVgInstance, VertexAttr, ATTR_STRIDE, INST_CONE_CULL, INST_ENABLED, INST_SKINNED,
};
use helio_vg_stream::{VgRuntime, VgRuntimeSettings, VgeoBytes};
use wgpu::util::DeviceExt;

/// "World Normals" of the lighting pass's debug views.
const WORLD_NORMALS: u32 = 5;
/// A detail nothing is simplified at.
const FINEST: f32 = 64.0;
/// Pixels of the picture that one drawn pixel changes much, which the upscaler spreads: those
/// next to it.
const DRAWN_PIXEL: usize = 9;
const JOINTS: usize = 4;
const LENGTH: f32 = 2.0;
const RADIUS: f32 = 0.18;
/// The mesh instance the rows are of: its row of the pose table.
const MESH_INSTANCE: u32 = 2;

/// An arm along x with a joint each `LENGTH / JOINTS`, each taking over from the one before
/// across a fifth of that.
struct Arm {
    vertices: Vec<(Vec3, Vec3)>,
    indices: Vec<u32>,
    influences: Vec<Influences>,
}

impl Arm {
    fn new(along: u32, around: u32) -> Self {
        let segment = LENGTH / JOINTS as f32;
        let (mut vertices, mut influences) = (Vec::new(), Vec::new());
        for i in 0..=along {
            // The ends close to a point: (x, radius) runs over a half circle there.
            let t = i as f32 / along as f32;
            let x = LENGTH * t;
            let end = (x.min(LENGTH - x) / RADIUS).min(1.0);
            let r = RADIUS * (1.0 - (1.0 - end).powi(2)).max(0.0).sqrt();
            let slope = if x < RADIUS {
                end - 1.0
            } else if LENGTH - x < RADIUS {
                1.0 - end
            } else {
                0.0
            };
            let joint = ((x / segment) as usize).min(JOINTS - 1);
            let into = x / segment - joint as f32;
            let of = if joint > 0 && into < 0.2 {
                Influences::of([
                    (joint as u16, 0.5 + into * 2.5),
                    (joint as u16 - 1, 0.5 - into * 2.5),
                ])
            } else {
                Influences::of([(joint as u16, 1.0)])
            };
            for j in 0..around {
                let a = std::f32::consts::TAU * j as f32 / around as f32;
                let out = Vec3::new(0.0, a.cos(), a.sin());
                let normal =
                    Vec3::new(slope, 0.0, 0.0) + out * (1.0 - slope * slope).max(0.0).sqrt();
                vertices.push((Vec3::new(x, 0.0, 0.0) + out * r, normal));
                influences.push(of.unwrap());
            }
        }
        let at = |i: u32, j: u32| i * around + j % around;
        let indices = (0..along)
            .flat_map(|i| {
                (0..around).flat_map(move |j| {
                    let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
                    [a, c, b, b, c, d]
                })
            })
            .collect();
        Self {
            vertices,
            indices,
            influences,
        }
    }

    /// The arm with its vertices where `pose` takes them, and no joints.
    fn posed(&self, pose: &[JointRows]) -> Vec<(Vec3, Vec3)> {
        self.vertices
            .iter()
            .zip(&self.influences)
            .map(|(&(p, n), influences)| {
                let m = matrix(&blend(influences, pose));
                (m.transform_point3(p), (Mat3::from_mat4(m) * n).normalize())
            })
            .collect()
    }

    fn file(&self, vertices: &[(Vec3, Vec3)], skinned: bool) -> Vec<u8> {
        let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.0.to_array()).collect();
        let attributes: Vec<u8> = vertices
            .iter()
            .flat_map(|v| {
                VertexAttr {
                    normal: v.1.to_array(),
                    tangent: [1.0, 0.0, 0.0],
                    bitangent_sign: 1.0,
                    uv0: [0.0; 2],
                    uv1: [0.0; 2],
                    color: helio_vg_format::VertexAttr::WHITE,
                    facet: 0,
                }
                .encode()
            })
            .collect();
        let parents: Vec<u32> = (0..JOINTS as u32)
            .map(|j| j.checked_sub(1).unwrap_or(Skin::NO_PARENT))
            .collect();
        let pivots: Vec<[f32; 3]> = (0..JOINTS).map(|j| pivot(j).to_array()).collect();
        let skin = Skin {
            influences: &self.influences,
            parents: &parents,
            pivots: &pivots,
        };
        build_vgeo_observed(
            &MeshInput {
                positions: &positions,
                attributes: &attributes,
                attribute_stride: ATTR_STRIDE as usize,
                indices: &self.indices,
                tri_material: &[],
            },
            skinned.then_some(&skin),
            &BuildOptions {
                content_id: [7, 0],
                ..Default::default()
            },
            false,
            &mut |_| {},
        )
        .unwrap()
    }
}

fn pivot(joint: usize) -> Vec3 {
    Vec3::new(LENGTH / JOINTS as f32 * joint as f32, 0.0, 0.0)
}

fn matrix(rows: &JointRows) -> Mat4 {
    let [x, y, z] = *rows;
    Mat4::from_cols_array_2d(&[x, y, z, [0.0, 0.0, 0.0, 1.0]]).transpose()
}

/// Every joint but the first turned by `angle` about `axis`, each carrying those after it.
fn bent(axis: Vec3, angle: f32) -> Vec<JointRows> {
    let mut to = Mat4::IDENTITY;
    (0..JOINTS)
        .map(|j| {
            if j > 0 {
                let turn = Mat4::from_quat(Quat::from_axis_angle(axis.normalize(), angle));
                to = to
                    * Mat4::from_translation(pivot(j))
                    * turn
                    * Mat4::from_translation(-pivot(j));
            }
            let m = to.transpose().to_cols_array_2d();
            [m[0], m[1], m[2]]
        })
        .collect()
}

/// One instance of the asset at `placed`, in the pose if one is given. Its bounds hold
/// `vertices`, where the pose has them. `detail` times finer than the default cut.
fn rows(
    device: &wgpu::Device,
    placed: Mat4,
    vertices: &[(Vec3, Vec3)],
    pose: Option<&[JointRows]>,
    detail: f32,
) -> Rows {
    let init = |label, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let points: Vec<Vec3> = vertices
        .iter()
        .map(|v| placed.transform_point3(v.0))
        .collect();
    let centre = points.iter().sum::<Vec3>() / points.len() as f32;
    let radius = points
        .iter()
        .map(|p| p.distance(centre))
        .fold(0.0, f32::max);
    let skinned = if pose.is_some() { INST_SKINNED } else { 0 };
    let instance = GpuVgInstance {
        asset_slot: 0,
        flags: INST_ENABLED | INST_CONE_CULL | skinned,
        lod_error_scale: detail,
        object_row: 0,
    };
    let mut row: helio_mesh_api::StaticObjectRow = bytemuck::Zeroable::zeroed();
    row.mesh_slot = MESH_INSTANCE;
    row.mesh_generation = 1;
    row.transform = placed.to_cols_array_2d();
    row.prev_transform = row.transform;
    let normal = Mat3::from_mat4(placed).inverse().transpose();
    row.normal_mat = normal.to_cols_array_2d().map(|c| [c[0], c[1], c[2], 0.0]);
    row.bounds = centre.extend(radius).to_array();
    let poses = pose.map(|pose| {
        // The rows of the instances before it, then its pose.
        let mut table = vec![[0u32; 4]; MESH_INSTANCE as usize + 1];
        let now = table.len() as u32;
        table[MESH_INSTANCE as usize] = bytemuck::cast(PoseRow {
            now,
            before: now,
            joints: pose.len() as u32,
            _pad: 0,
        });
        table.extend(pose.iter().flatten().map(|row| row.map(f32::to_bits)));
        init("test poses", bytemuck::cast_slice(&table))
    });
    Rows {
        instances: init("test instances", bytemuck::bytes_of(&instance)),
        objects: init("test objects", bytemuck::bytes_of(&row)),
        poses,
    }
}

/// Pixels of `a` covered by neither or by one image alone, and how far the normals of those
/// both cover are apart (the mean and the 99th percentile, in 255ths a channel).
#[derive(Debug)]
struct Apart {
    covered: usize,
    alone: usize,
    mean: f32,
    most: u8,
}

fn apart(a: &[u8], b: &[u8], empty: &[u8]) -> Apart {
    let mut apart: Vec<u8> = Vec::new();
    let mut alone = 0;
    for ((a, b), e) in a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .zip(empty.chunks_exact(4))
    {
        match (a != e, b != e) {
            (true, true) => apart.push(a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap()),
            (false, false) => {}
            _ => alone += 1,
        }
    }
    apart.sort_unstable();
    let covered = apart.len();
    Apart {
        covered,
        alone,
        mean: apart.iter().map(|x| f32::from(*x)).sum::<f32>() / covered.max(1) as f32,
        most: apart
            .get(covered.saturating_sub(1) * 99 / 100)
            .copied()
            .unwrap_or(0),
    }
}

#[test]
fn a_skinned_instance_is_drawn_as_the_mesh_its_pose_makes() {
    let Some((device, queue)) = device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: skinned virtual geometry");
        return;
    };
    if !helio_pass_vg::virtual_geometry_supported(&device) {
        return;
    }
    let arm = Arm::new(320, 96);
    let skinned = arm.file(&arm.vertices, true);
    let draw = |file: Option<&[u8]>, rows: Option<Rows>, eye: Vec3, at: Vec3| -> Vec<u8> {
        let runtime = VgRuntime::new(VgRuntimeSettings::default());
        if let Some(file) = file {
            runtime.request_asset(7, Arc::new(VgeoBytes::new(file.to_vec()).unwrap()));
        }
        let derived =
            rows.map(|rows| Box::new(SceneRows(rows)) as Box<dyn helio_core::SceneDerivation>);
        let mut renderer = build_with(
            &device,
            &queue,
            Some(&runtime),
            helio_feature_api::FeatureSet::new(),
            derived,
        );
        renderer.set_debug_mode(WORLD_NORMALS);
        let camera = Camera::perspective_look_at(
            eye,
            at,
            Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            320.0 / 180.0,
            0.05,
            100.0,
        );
        let texture = target_texture(&device);
        let view = texture.create_view(&Default::default());
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let start = std::time::Instant::now();
        // Frames after the asset is there: its finer pages stream, last frame's depth settles.
        let mut drawn = 0;
        while drawn < 16 {
            renderer.render(&camera, &view).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            assert!(start.elapsed().as_secs() < 300, "the asset never landed");
            if file.is_none() || runtime.any_ready() {
                drawn += 1;
            }
        }
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "GPU validation: {error:?}");
        read_image(&device, &queue, &texture)
    };

    let rest = bent(Vec3::Z, 0.0);
    let curl = bent(Vec3::new(0.0, 0.3, 1.0), 1.25);
    let placed = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.2),
        Quat::from_rotation_y(0.4),
        Vec3::new(-0.6, -0.5, 0.0),
    );
    // Where the pose has the last joint: outside what the arm occupies at rest.
    let hand =
        placed.transform_point3(matrix(&curl[JOINTS - 1]).transform_point3(pivot(JOINTS - 1)));
    // Whether the default cut is held to, beside the finest: there both sides are simplified,
    // each its own way, so each is measured against the finest cut of the posed mesh.
    let views = [
        (
            "at rest",
            false,
            &rest,
            Vec3::new(0.3, 0.4, 4.0),
            Vec3::new(0.3, 0.0, 0.0),
        ),
        (
            "curled",
            true,
            &curl,
            Vec3::new(0.3, 0.4, 4.0),
            Vec3::new(0.0, 0.2, 0.0),
        ),
        (
            "its hand alone",
            false,
            &curl,
            hand + Vec3::new(0.2, 0.3, 0.9),
            hand,
        ),
        (
            "curled, from behind",
            false,
            &curl,
            Vec3::new(-0.5, 0.6, -3.0),
            Vec3::new(0.0, 0.2, 0.0),
        ),
        (
            // No drawn pixel's centre is within a fiftieth of a pixel of the arm's outline here. One
            // on it is covered or not by rounding, which the upscaler spreads over 25 of the 160.
            "curled, far",
            true,
            &curl,
            Vec3::new(1.0, 3.0, 23.0),
            Vec3::new(0.0, 0.2, 0.0),
        ),
    ];
    for (name, default_cut, pose, eye, at) in views {
        let empty = draw(None, None, eye, at);
        let vertices = arm.posed(pose);
        let posed = arm.file(&vertices, false);
        let image = |kind: &str, pose: Option<&[JointRows]>, detail: f32| {
            let file = if pose.is_some() { &skinned } else { &posed };
            let image = draw(
                Some(file),
                Some(rows(&device, placed, &vertices, pose, detail)),
                eye,
                at,
            );
            if let Some(to) = std::env::var_os("SKINNED_IMAGES") {
                std::fs::write(
                    std::path::Path::new(&to).join(format!("{name} {kind}.rgba")),
                    &image,
                )
                .unwrap();
            }
            image
        };
        let want = image("want", None, FINEST);
        let fine = apart(&image("got", Some(pose), FINEST), &want, &empty);
        eprintln!("{name}: {fine:?}");
        assert!(fine.covered > 60, "{name}: {fine:?}");
        // The rasterizer's rounding of positions computed two ways, no more.
        assert!(
            fine.alone * 100 <= fine.covered && fine.mean < 1.0 && fine.most <= 16,
            "{name}: {fine:?}"
        );
        if default_cut {
            let still = apart(&image("want default", None, 1.0), &want, &empty);
            let moved = apart(&image("got default", Some(pose), 1.0), &want, &empty);
            eprintln!("{name}, default cut: posed before {still:?}, posed by its joints {moved:?}");
            // Simplifying a mesh that bends costs no more than twice what simplifying the
            // bent mesh does, a fiftieth of the picture's pixels aside, or one pixel of the
            // outline where that is less: the cut may be a pixel off anywhere.
            let slack = (fine.covered / 50 + 1).max(DRAWN_PIXEL);
            assert!(
                moved.alone <= 2 * still.alone + slack,
                "{name}: {moved:?} against {still:?}"
            );
            assert!(
                moved.mean <= 2.0 * still.mean + 2.0,
                "{name}: {moved:?} against {still:?}"
            );
        }
    }
}
