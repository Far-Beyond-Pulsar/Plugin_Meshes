//! Where a posed skinned mesh can be (Plugin_Meshes#103), and a ray against
//! it.
//!
//! A skinned vertex is the weighted mean of its joints' matrices applied to
//! its stored position (`skin_cache.wgsl`), so it lies inside the convex hull
//! of those points. A sphere around the vertices each joint influences, found
//! once when the mesh loads and carried by that joint's palette matrix, then
//! holds them in every pose: the sphere around those spheres bounds the posed
//! mesh. Morph targets at work widen each by the most they move one of its
//! vertices. It costs the joints of the mesh, and only when the pose changes.
//! Every cull reads the result (`SkeletalMeshComponent::bounds_local`: the
//! object rows of the camera, shadow and ray culls, the skin cache, picking
//! and focus).

use glam::{Mat3, Mat4, Vec3};
use skeletal_assets::math::Mat4 as AssetMat4;
use skeletal_assets::morph::morphed;
use skeletal_assets::skinning::skin_vertex;
use skeletal_assets::skmesh::{SkeletalMeshAsset, SkinnedVertex};

use super::SkeletalMeshComponent;

/// A vertex whose usable weights sum to no more than this stays where it is
/// stored (`skin_cache.wgsl`).
const MIN_WEIGHT: f32 = 0.00001;

#[derive(Clone, Copy, Debug)]
struct Sphere {
    center: Vec3,
    radius: f32,
}

/// The box of a set of points, grown a point at a time.
#[derive(Clone, Copy)]
struct Box3 {
    min: Vec3,
    max: Vec3,
}

impl Box3 {
    const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };

    fn add(&mut self, min: Vec3, max: Vec3) {
        self.min = self.min.min(min);
        self.max = self.max.max(max);
    }

    fn center(&self) -> Option<Vec3> {
        (self.min.x <= self.max.x).then(|| (self.min + self.max) * 0.5)
    }
}

/// The vertices each joint of a mesh influences, as spheres in mesh space.
#[derive(Debug, Default)]
pub(super) struct SkinBounds {
    /// The joints of the mesh (the matrices of its palette).
    joint_count: usize,
    /// `(joint, sphere of its vertices)`, the joints with any.
    joints: Vec<(usize, Sphere)>,
    /// The vertices no joint moves.
    unskinned: Option<Sphere>,
    /// Of each morph target, `(joint, how far it moves one of its vertices)`;
    /// the unskinned vertices are the joint after the last.
    morphs: Vec<Vec<(usize, f32)>>,
}

impl SkinBounds {
    pub(super) fn new(mesh: &SkeletalMeshAsset) -> Self {
        let joint_count = mesh.joints.len();
        let Some(lod) = mesh.lod0() else {
            return Self::default();
        };
        // The joints that move a vertex; none leaves it where it is stored.
        let influences = |vertex: &SkinnedVertex| {
            let mut total = 0.0;
            let joints: [Option<usize>; 4] = std::array::from_fn(|k| {
                let (joint, weight) = (usize::from(vertex.joints[k]), vertex.weights[k]);
                (weight > 0.0 && joint < joint_count).then(|| {
                    total += weight;
                    joint
                })
            });
            (total > MIN_WEIGHT).then_some(joints)
        };
        // One slot a joint, then the unskinned vertices'.
        let mut boxes = vec![Box3::EMPTY; joint_count + 1];
        for vertex in &lod.vertices {
            let p = Vec3::from_array(vertex.position);
            match influences(vertex) {
                Some(joints) => joints
                    .into_iter()
                    .flatten()
                    .for_each(|j| boxes[j].add(p, p)),
                None => boxes[joint_count].add(p, p),
            }
        }
        let mut radii = vec![0.0f32; joint_count + 1];
        for vertex in &lod.vertices {
            let p = Vec3::from_array(vertex.position);
            let mut grow = |slot: usize| {
                if let Some(center) = boxes[slot].center() {
                    radii[slot] = radii[slot].max(center.distance(p));
                }
            };
            match influences(vertex) {
                Some(joints) => joints.into_iter().flatten().for_each(&mut grow),
                None => grow(joint_count),
            }
        }
        let sphere = |slot: usize| {
            boxes[slot].center().map(|center| Sphere {
                center,
                radius: radii[slot],
            })
        };
        let morphs = lod.morphs.iter().map(|deltas| {
            let mut reach = vec![0.0f32; joint_count + 1];
            for delta in deltas {
                let Some(vertex) = lod.vertices.get(delta.vertex as usize) else {
                    continue;
                };
                let far = Vec3::from_array(delta.position).length();
                let mut grow = |slot: usize| reach[slot] = reach[slot].max(far);
                match influences(vertex) {
                    Some(joints) => joints.into_iter().flatten().for_each(&mut grow),
                    None => grow(joint_count),
                }
            }
            let reached = reach.into_iter().enumerate();
            reached.filter(|(_, far)| *far > 0.0).collect()
        });
        Self {
            morphs: morphs.collect(),
            joint_count,
            joints: (0..joint_count)
                .filter_map(|joint| sphere(joint).map(|s| (joint, s)))
                .collect(),
            unskinned: sphere(joint_count),
        }
    }

    /// The sphere (`[center.xyz, radius]`) holding every vertex posed by
    /// `palette` with its morph targets at `weights`; `None` when there is
    /// nothing to bound, the palette is not this mesh's, or the pose is not
    /// finite.
    pub(super) fn posed(&self, palette: &[[[f32; 4]; 4]], weights: &[f32]) -> Option<[f32; 4]> {
        if palette.len() != self.joint_count {
            return None;
        }
        let wider = self.wider(weights);
        let mut around = Box3::EMPTY;
        for s in self.spheres(palette, &wider) {
            around.add(
                s.center - Vec3::splat(s.radius),
                s.center + Vec3::splat(s.radius),
            );
        }
        let center = around.center()?;
        let radius = self
            .spheres(palette, &wider)
            .map(|s| center.distance(s.center) + s.radius)
            .fold(0.0, f32::max);
        // The GPU blends in `f32`: its rounding grows with the coordinates.
        let radius = radius + radius * 1e-4 + center.abs().max_element() * 1e-5;
        (center.is_finite() && radius.is_finite()).then_some([center.x, center.y, center.z, radius])
    }

    /// How much the morph targets at `weights` widen each joint's sphere, and
    /// the unskinned vertices'. Empty for none.
    fn wider(&self, weights: &[f32]) -> Vec<f32> {
        if weights.is_empty() || self.morphs.is_empty() {
            return Vec::new();
        }
        let mut wider = vec![0.0f32; self.joint_count + 1];
        for (reach, weight) in self.morphs.iter().zip(weights) {
            for (slot, far) in reach {
                wider[*slot] += far * weight.abs();
            }
        }
        wider
    }

    /// Every sphere as `palette` (one matrix a joint) places it, widened by
    /// [`Self::wider`].
    fn spheres<'a>(
        &'a self,
        palette: &'a [[[f32; 4]; 4]],
        wider: &'a [f32],
    ) -> impl Iterator<Item = Sphere> + 'a {
        let radius =
            |slot: usize, sphere: Sphere| sphere.radius + wider.get(slot).copied().unwrap_or(0.0);
        let unskinned = self.unskinned.map(|sphere| Sphere {
            radius: radius(self.joint_count, sphere),
            ..sphere
        });
        self.joints
            .iter()
            .map(move |&(joint, sphere)| {
                let matrix = Mat4::from_cols_array_2d(&palette[joint]);
                Sphere {
                    center: matrix.transform_point3(sphere.center),
                    radius: radius(joint, sphere) * stretch(Mat3::from_mat4(matrix)),
                }
            })
            .chain(unskinned)
    }
}

/// At least the most `matrix` lengthens a vector: the root of a bound on the
/// largest eigenvalue of its Gram matrix (its largest row sum, or its trace).
/// Exact for rotation with uniform scale.
fn stretch(matrix: Mat3) -> f32 {
    let gram = matrix.transpose() * matrix;
    let rows = [gram.x_axis, gram.y_axis, gram.z_axis]
        .map(|row| row.abs().element_sum())
        .into_iter()
        .fold(0.0, f32::max);
    let trace = gram.x_axis.x + gram.y_axis.y + gram.z_axis.z;
    rows.min(trace).max(0.0).sqrt()
}

impl SkeletalMeshComponent {
    /// The nearest parameter of the ray (mesh space) against the triangles as
    /// posed now. Skins the vertices on the CPU: for picking, after the bounds
    /// have let the ray through.
    pub(crate) fn raycast_posed(
        &self,
        shared: Option<&super::SharedPalette>,
        origin: Vec3,
        direction: Vec3,
    ) -> Option<f32> {
        let [x, y, z, radius] = self.bounds_local;
        let unit = direction.normalize_or_zero();
        let to_center = Vec3::new(x, y, z) - origin;
        let along = to_center.dot(unit);
        if along < -radius || (to_center - unit * along).length() > radius {
            return None;
        }
        let lod = self.loaded_mesh.as_ref()?.lod0()?;
        let palette: Vec<AssetMat4> = shared
            .map_or(&self.bone_palette, |shared| &shared.joints)
            .iter()
            .map(|m| AssetMat4(Mat4::from_cols_array_2d(m).to_cols_array()))
            .collect();
        let weights = shared.map_or(self.morph_weights(), |shared| &shared.weights);
        let posed: Vec<Vec3> = morphed(lod, weights)
            .iter()
            .map(|vertex| {
                let p = skin_vertex(vertex, &palette).position;
                Vec3::new(p.x, p.y, p.z)
            })
            .collect();
        // The finest level's, whichever it shows.
        lod.indices
            .chunks_exact(3)
            .filter_map(|triangle| {
                let corner = |k: usize| posed.get(triangle[k] as usize).copied();
                crate::mesh_spatial::ray_triangle(
                    origin,
                    direction,
                    [corner(0)?, corner(1)?, corner(2)?],
                )
            })
            .filter(|t| *t >= 0.0 && t.is_finite())
            .min_by(f32::total_cmp)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{drive_held_bones, rest_pose::RestPose};
    use super::*;
    use pulsar_scenedb::World;
    use skeletal_assets::math::{Transform, Vec3 as AssetVec3};
    use skeletal_assets::morph::MorphDelta;
    use skeletal_assets::skeleton::{Bone, Skeleton};
    use skeletal_assets::skmesh::{Joint, MeshLod, MeshSection};
    use std::sync::Arc;

    const BONES: [&str; 3] = ["root", "mid", "tip"];

    /// A chain of three bones one unit apart along +x, under an armature root
    /// scaled by `scale`.
    fn skeleton(scale: f32) -> Skeleton {
        let bone = |id: &str, parent: Option<&str>, x: f32, s: f32| Bone {
            id: id.into(),
            name: id.into(),
            parent: parent.map(str::to_string),
            bind_transform: Transform {
                translation: AssetVec3::new(x, 0.0, 0.0),
                scale: AssetVec3::new(s, s, s),
                ..Transform::IDENTITY
            },
        };
        Skeleton {
            bones: vec![
                bone("root", None, 0.0, scale),
                bone("mid", Some("root"), 1.0 / scale, 1.0),
                bone("tip", Some("mid"), 1.0 / scale, 1.0),
            ],
        }
    }

    /// A tube along the chain in mesh space (bone `k` at x = `k`), blending
    /// neighbouring joints; `stray` adds a vertex no joint moves.
    fn mesh(scale: f32, stray: bool) -> SkeletalMeshAsset {
        let mut vertices = Vec::new();
        for ring in 0..=20 {
            let x = ring as f32 * 0.15;
            let joint = (x.floor() as u16).min(1);
            let blend = (x - f32::from(joint)).clamp(0.0, 1.0);
            for side in 0..6 {
                let angle = side as f32 * std::f32::consts::TAU / 6.0;
                vertices.push(SkinnedVertex {
                    position: [x, 0.2 * angle.cos(), 0.2 * angle.sin()],
                    joints: [joint, joint + 1, 0, 0],
                    weights: [1.0 - blend, blend, 0.0, 0.0],
                    ..Default::default()
                });
            }
        }
        if stray {
            vertices.push(SkinnedVertex {
                position: [0.0, 0.5, 0.0],
                ..Default::default()
            });
        }
        let mut mesh = SkeletalMeshAsset::new(None);
        mesh.joints = BONES
            .iter()
            .enumerate()
            .map(|(k, bone)| Joint {
                bone: (*bone).into(),
                // Bound where the vertices are stored; the armature's scale is
                // in the skeleton only, as common exports are.
                inverse_bind: (Mat4::from_scale(Vec3::splat(1.0 / scale))
                    * Mat4::from_translation(Vec3::new(-(k as f32), 0.0, 0.0)))
                .to_cols_array(),
            })
            .collect();
        let mut indices = Vec::new();
        for ring in 0..20u32 {
            for side in 0..6u32 {
                let (a, b) = (ring * 6 + side, ring * 6 + (side + 1) % 6);
                indices.extend([a, b, a + 6, b, b + 6, a + 6]);
            }
        }
        mesh.lods = vec![MeshLod {
            screen_size_threshold: 1.0,
            sections: vec![MeshSection {
                first_index: 0,
                index_count: indices.len() as u32,
                material_slot: 0,
            }],
            indices,
            vertices,
            morphs: Vec::new(),
        }];
        mesh
    }

    fn component(scale: f32, stray: bool) -> SkeletalMeshComponent {
        let asset = mesh(scale, stray);
        let mut component = SkeletalMeshComponent {
            rest_pose: Arc::new(RestPose::new(&skeleton(scale)).unwrap()),
            skin_bounds: Arc::new(SkinBounds::new(&asset)),
            indices: asset.lods[0].indices.clone().into(),
            loaded_mesh: Some(Arc::new(asset)),
            ..Default::default()
        };
        component.show_pose(Arc::from(Vec::<String>::new()), Vec::new());
        component
    }

    /// Every vertex skinned by the CPU reference is inside the bounds, which
    /// are at most `loose` times as wide as the box of the posed vertices.
    fn assert_bounded(component: &SkeletalMeshComponent, loose: f32, what: &str) {
        let asset = component.loaded_mesh.as_ref().unwrap();
        let palette: Vec<AssetMat4> = component
            .bone_palette
            .iter()
            .map(|m| AssetMat4(Mat4::from_cols_array_2d(m).to_cols_array()))
            .collect();
        let [x, y, z, radius] = component.bounds_local;
        let center = Vec3::new(x, y, z);
        let vertices = morphed(&asset.lods[0], component.morph_weights());
        let posed: Vec<Vec3> = vertices
            .iter()
            .map(|v| skin_vertex(v, &palette))
            .map(|v| Vec3::new(v.position.x, v.position.y, v.position.z))
            .collect();
        let mut around = Box3::EMPTY;
        for &p in &posed {
            assert!(
                p.distance(center) <= radius,
                "{what}: {p} outside {center} r {radius}"
            );
            around.add(p, p);
        }
        let size = around.min.distance(around.max);
        assert!(
            radius <= size * loose + 0.1,
            "{what}: loose, {radius} for {size}"
        );
    }

    /// Model-space matrices of the chain: placed at `at`, each bone turned by
    /// `bend` more than the one before, scaled by `scale`.
    fn pose(at: Vec3, bend: f32, scale: Vec3) -> Vec<[[f32; 4]; 4]> {
        let mut parent = Mat4::from_translation(at) * Mat4::from_scale(scale);
        BONES
            .iter()
            .enumerate()
            .map(|(k, _)| {
                let step = if k == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::X / scale.x
                };
                let local = Mat4::from_translation(step)
                    * Mat4::from_rotation_z(bend)
                    * Mat4::from_rotation_y(bend * 0.5);
                parent *= local;
                parent.to_cols_array_2d()
            })
            .collect()
    }

    fn names() -> Arc<[String]> {
        BONES
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .into()
    }

    #[test]
    fn bounds_hold_every_animated_vertex() {
        let mut component = component(1.0, true);
        assert_bounded(&component, 1.0, "rest");
        for step in 0..24 {
            let t = step as f32 * 0.5;
            component.show_pose(
                names(),
                pose(Vec3::new(t, -t, 0.3 * t), t.sin() * 2.5, Vec3::ONE),
            );
            assert_bounded(&component, 2.0, "animated");
        }
        // Uneven scale under rotation shears the lower bones.
        component.show_pose(names(), pose(Vec3::ZERO, 0.9, Vec3::new(3.0, 0.5, 1.5)));
        assert_bounded(&component, 4.0, "uneven scale");
    }

    /// Morph targets take the bounds and the picking with them, set or gone.
    #[test]
    fn bounds_and_picking_follow_the_morph_targets() {
        let mut component = component(1.0, true);
        let mut asset = SkeletalMeshAsset::clone(component.loaded_mesh.as_ref().unwrap());
        // The last ring, and the vertex no joint moves.
        let vertices = asset.lods[0].vertices.len() as u32;
        let raised = (vertices - 7..vertices).map(|vertex| MorphDelta {
            vertex,
            position: [0.0, 4.0, 0.0],
            normal: [0.0; 3],
        });
        asset.morph_targets = vec!["tall".into()];
        asset.lods[0].morphs = vec![raised.collect()];
        component.skin_bounds = Arc::new(SkinBounds::new(&asset));
        component.loaded_mesh = Some(Arc::new(asset));
        let radius = component.bounds_local[3];
        let hit = |mesh: &SkeletalMeshComponent| {
            mesh.raycast_posed(None, Vec3::new(2.9625, 3.0, 10.0), -Vec3::Z)
        };
        assert!(hit(&component).is_none());

        component.set_morph_target("tall", Some(1.0));
        assert_bounded(&component, 2.0, "set");
        assert!(hit(&component).is_some());
        let curves = Arc::new([("tall".to_string(), -2.0)].into());
        component.clear_morph_targets();
        component.show_pose_with(names(), pose(Vec3::ZERO, 0.7, Vec3::ONE), curves);
        assert_bounded(&component, 2.0, "by a curve");
        component.show_pose_with(
            names(),
            pose(Vec3::ZERO, 0.0, Vec3::ONE),
            Default::default(),
        );
        assert!((component.bounds_local[3] - radius).abs() < 1e-4);
    }

    /// A rig throws the bones far from the object, at scale 1 and under a
    /// scaled armature.
    #[test]
    fn bounds_follow_a_ragdoll_off_its_object() {
        for scale in [1.0, 0.01] {
            let mut world = World::new();
            let entity = world.spawn();
            world.insert(entity, component(scale, false));
            let at_rest = world
                .get::<SkeletalMeshComponent>(entity)
                .unwrap()
                .bounds_local;
            let body = |x: f32, y: f32, turn: f32| {
                (Mat4::from_translation(Vec3::new(x, y, 0.0)) * Mat4::from_rotation_z(turn))
                    .to_cols_array_2d()
            };
            assert!(drive_held_bones(
                &mut world,
                entity,
                vec![
                    (0, body(20.0, -30.0, 1.6)),
                    (1, body(21.0, -31.5, -0.4)),
                    (2, body(23.0, -31.0, 2.8)),
                ],
            ));
            let component = world.get::<SkeletalMeshComponent>(entity).unwrap();
            assert_bounded(component, 2.0, "ragdoll");
            let [x, y, _, _] = component.bounds_local;
            assert!(
                x > 15.0 && y < -25.0,
                "scale {scale}: {at_rest:?} did not move"
            );
            // Picked where it lies, not where it stood.
            assert!(
                component
                    .raycast_posed(None, Vec3::new(0.5, 0.0, 10.0), -Vec3::Z)
                    .is_none()
            );
        }
    }

    #[test]
    fn a_ray_hits_the_posed_triangles() {
        let mut component = component(1.0, false);
        component.show_pose(names(), pose(Vec3::new(0.0, 5.0, 0.0), 0.0, Vec3::ONE));
        let hit = component.raycast_posed(None, Vec3::new(0.3, 5.0, 10.0), -Vec3::Z);
        assert!(hit.is_some_and(|t| (t - 9.8).abs() < 0.2), "{hit:?}");
    }
}
