//! Morph targets of a rigged source, and the animation of their weights.
//!
//! A rig has each name once: a head and its lashes that both have a `blink`
//! close together, driven by one curve.

use std::collections::{HashMap, HashSet};

use glam::{Mat3, Mat4, Vec3};
use solid_rs::Scene;
use solid_rs::scene::{Animation, AnimationTarget, Interpolation, Mesh, MorphTarget, NodeId};

use crate::rig_converter::Curve;

/// What a morph target at weight 1 adds to one vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigMorphDelta {
    /// Index in [`crate::ImportedLod::vertices`].
    pub vertex: u32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

/// The weight of a morph target over a clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedCurve {
    /// One of [`crate::ImportedRig::morph_targets`].
    pub name: String,
    /// Time in seconds and weight, in order.
    pub keys: Vec<(f32, f32)>,
    /// Each key holds until the next, instead of a straight line between them.
    pub step: bool,
}

/// A vertex moves less than this far (0.01 mm) and turns less than this: the
/// target leaves it alone. Exporters write tiny noise for every vertex.
const STILL: f32 = 1e-5;
const STILL_NORMAL: f32 = 1e-3;
/// Weights under this are none.
const STILL_WEIGHT: f32 = 1e-5;
/// Keys a second a cubic weight curve is read at between its own.
const CUBIC_RATE: f32 = 30.0;

/// The names of `mesh`'s targets, each one once.
fn names(mesh: &Mesh) -> Vec<String> {
    let mut used = HashSet::new();
    let targets = mesh.morph_targets.iter().enumerate();
    targets
        .map(|(n, target)| {
            let base = match target.name.trim() {
                "" => format!("target_{n}"),
                name => name.to_string(),
            };
            let mut name = base.clone();
            let mut n = 2;
            while !used.insert(name.clone()) {
                name = format!("{base}_{n}");
                n += 1;
            }
            name
        })
        .collect()
}

/// The morph targets of a rig's meshes.
pub(crate) struct RigMorphs {
    pub names: Vec<String>,
    /// For each mesh of the rig, which of `names` its targets are.
    of_mesh: HashMap<usize, Vec<usize>>,
}

impl RigMorphs {
    pub(crate) fn of(scene: &Scene, meshes: impl Iterator<Item = usize>) -> Self {
        let mut all = Self {
            names: Vec::new(),
            of_mesh: HashMap::new(),
        };
        for index in meshes {
            let mesh = &scene.meshes[index];
            if mesh.morph_targets.is_empty() || all.of_mesh.contains_key(&index) {
                continue;
            }
            if mesh.morph_weights.iter().any(|w| w.abs() > STILL_WEIGHT) {
                log::warn!(
                    "Mesh '{}' rests with morph targets at work; it is imported without them, and \
                     only animations set them",
                    mesh.name
                );
            }
            let of = names(mesh).into_iter().map(|name| {
                let known = all.names.iter().position(|n| *n == name);
                known.unwrap_or_else(|| {
                    all.names.push(name);
                    all.names.len() - 1
                })
            });
            let of = of.collect();
            all.of_mesh.insert(index, of);
        }
        all
    }

    /// Add the vertices mesh `index` moves to `lod`, one list for each of
    /// `names`. Its vertices are the ones from `base` on, and `at` places
    /// them, if the mesh is not where the rig has it.
    pub(crate) fn add(
        &self,
        scene: &Scene,
        index: usize,
        base: u32,
        at: Option<Mat4>,
        scale: f32,
        lod: &mut Vec<Vec<RigMorphDelta>>,
    ) {
        lod.resize(self.names.len(), Vec::new());
        let Some(targets) = self.of_mesh.get(&index) else {
            return;
        };
        let mesh = &scene.meshes[index];
        let linear = at.map_or(Mat3::IDENTITY, Mat3::from_mat4);
        let turned = at.map_or(Mat3::IDENTITY, |at| {
            Mat3::from_mat4(at.inverse().transpose())
        });
        let mut surface = None;
        for (target, &name) in mesh.morph_targets.iter().zip(targets) {
            let normals = if target.normal_deltas.is_empty() {
                let surface = surface.get_or_insert_with(|| Surface::of(mesh));
                surface.normal_deltas(mesh, target)
            } else {
                target.normal_deltas.clone()
            };
            for (v, vertex) in mesh.vertices.iter().enumerate() {
                let position = target.position_deltas.get(v).copied().unwrap_or_default();
                let position = linear * position * scale;
                let normal = vertex.normal.unwrap_or(Vec3::Y);
                let to = normal + normals.get(v).copied().unwrap_or_default();
                let unit = |n: Vec3| (turned * n).try_normalize();
                let normal = match (unit(normal), unit(to)) {
                    (Some(from), Some(to)) => to - from,
                    _ => Vec3::ZERO,
                };
                let moves = position.length() > STILL || normal.length() > STILL_NORMAL;
                if moves && position.is_finite() && normal.is_finite() {
                    lod[name].push(RigMorphDelta {
                        vertex: base + v as u32,
                        position: position.to_array(),
                        normal: normal.to_array(),
                    });
                }
            }
        }
    }

    /// The weight curves of `animation`. A weight that is always 0 has none:
    /// that is what a target without a curve has.
    pub(crate) fn curves(
        &self,
        scene: &Scene,
        animation: &Animation,
    ) -> crate::Result<Vec<ImportedCurve>> {
        let mut curves: Vec<ImportedCurve> = Vec::new();
        for channel in &animation.channels {
            let AnimationTarget::MorphWeight {
                node_id,
                target_index,
            } = channel.target
            else {
                continue;
            };
            let mesh = scene.node(node_id).and_then(|node| node.mesh);
            let targets = mesh.and_then(|mesh| self.of_mesh.get(&mesh));
            let Some(&name) = targets.and_then(|targets| targets.get(target_index)) else {
                continue;
            };
            let curve = Curve::of(channel, 1);
            if !curve.is_valid() {
                return Err(crate::AssetError::InvalidData(format!(
                    "animation '{}' has malformed key times or output values",
                    animation.name
                )));
            }
            let keys = keys(&curve);
            if keys.iter().all(|(_, weight)| weight.abs() <= STILL_WEIGHT) {
                continue;
            }
            let name = &self.names[name];
            // A second mesh's channel for the same name says the same again.
            if curves.iter().any(|curve| curve.name == *name) {
                continue;
            }
            curves.push(ImportedCurve {
                name: name.clone(),
                keys,
                step: channel.interpolation == Interpolation::Step,
            });
        }
        Ok(curves)
    }
}

/// The keys of a weight curve; a cubic one as the straight lines through it.
fn keys(curve: &Curve) -> Vec<(f32, f32)> {
    let mut keys = Vec::with_capacity(curve.times.len());
    for (k, &time) in curve.times.iter().enumerate() {
        keys.push((time, curve.key(k)[0]));
        let Some(next) = curve.times.get(k + 1) else {
            break;
        };
        if curve.interpolation == Interpolation::CubicSpline {
            let steps = ((next - time) * CUBIC_RATE).ceil().clamp(1.0, 1e4) as u32;
            for step in 1..steps {
                let time = time + (next - time) * step as f32 / steps as f32;
                if let Some(value) = curve.sample(time) {
                    keys.push((time, value[0]));
                }
            }
        }
    }
    if keys[0].0 < 0.0 {
        // A clip begins at 0.
        let begins = curve.sample(0.0).map_or(keys[0].1, |value| value[0]);
        keys.retain(|(time, _)| *time > 0.0);
        keys.insert(0, (0.0, begins));
    }
    thinned(&keys, curve.interpolation == Interpolation::Step)
}

/// `keys` without the ones the others say already: exporters write one a
/// frame, and most say 0 again.
fn thinned(keys: &[(f32, f32)], step: bool) -> Vec<(f32, f32)> {
    /// How far a weight may be off.
    const OFF: f32 = 5e-4;
    /// Keys left out in a row, at most.
    const RUN: usize = 256;
    let mut kept = vec![keys[0]];
    let mut last = 0;
    for next in 2..=keys.len() {
        let (from, to) = (keys[last], keys.get(next));
        let said = to.is_some_and(|to| {
            let on_line = |(time, value): &(f32, f32)| {
                let line = if step {
                    from.1
                } else {
                    from.1 + (to.1 - from.1) * (time - from.0) / (to.0 - from.0)
                };
                (value - line).abs() <= OFF
            };
            next - last <= RUN && keys[last + 1..next].iter().all(on_line)
        });
        if !said {
            last = next - 1;
            kept.push(keys[last]);
        }
    }
    kept
}

/// The nodes whose meshes `animation` changes the shape of.
pub(crate) fn changed_nodes(scene: &Scene, animation: &Animation) -> HashSet<NodeId> {
    let channels = animation.channels.iter();
    channels
        .filter_map(|channel| {
            let AnimationTarget::MorphWeight {
                node_id,
                target_index,
            } = channel.target
            else {
                return None;
            };
            let mesh = scene.meshes.get(scene.node(node_id)?.mesh?)?;
            let changes = channel.values.iter().any(|w| w.abs() > STILL_WEIGHT);
            (changes && target_index < mesh.morph_targets.len()).then_some(node_id)
        })
        .collect()
}

/// A mesh's smooth surface, for targets that do not say how normals turn.
struct Surface {
    /// Vertices at the same place are one corner: seams stay smooth.
    corner: Vec<usize>,
    /// The normal of each corner, as long as the area around it is large.
    normals: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    /// The triangles each corner is in.
    around: Vec<Vec<u32>>,
}

fn area_normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

impl Surface {
    fn of(mesh: &Mesh) -> Self {
        let mut corners: HashMap<[u32; 3], usize> = HashMap::new();
        let place = |v: &solid_rs::geometry::Vertex| {
            // Minus zero is zero.
            let at = (v.position + Vec3::ZERO).to_array().map(f32::to_bits);
            let next = corners.len();
            *corners.entry(at).or_insert(next)
        };
        let corner: Vec<usize> = mesh.vertices.iter().map(place).collect();
        let mut surface = Self {
            normals: vec![Vec3::ZERO; corners.len()],
            around: vec![Vec::new(); corners.len()],
            triangles: Vec::new(),
            corner,
        };
        let lists = mesh
            .primitives
            .iter()
            .filter(|p| p.topology == solid_rs::geometry::Topology::TriangleList);
        for triangle in lists.flat_map(|p| p.indices.as_chunks::<3>().0) {
            if triangle.iter().any(|v| *v as usize >= mesh.vertices.len()) {
                continue;
            }
            let normal = area_normal(triangle.map(|v| mesh.vertices[v as usize].position));
            for v in triangle {
                let corner = surface.corner[*v as usize];
                surface.normals[corner] += normal;
                surface.around[corner].push(surface.triangles.len() as u32);
            }
            surface.triangles.push(*triangle);
        }
        surface
    }

    /// How `target` turns the normal of each vertex: the change of the smooth
    /// normal, so hard edges stay as hard as they are.
    fn normal_deltas(&self, mesh: &Mesh, target: &MorphTarget) -> Vec<Vec3> {
        let delta = |v: usize| target.position_deltas.get(v).copied().unwrap_or_default();
        let mut touched: Vec<u32> = (0..mesh.vertices.len())
            .filter(|v| delta(*v) != Vec3::ZERO)
            .flat_map(|v| self.around[self.corner[v]].iter().copied())
            .collect();
        touched.sort_unstable();
        touched.dedup();
        let mut turned: HashMap<usize, Vec3> = HashMap::new();
        for triangle in touched.iter().map(|t| self.triangles[*t as usize]) {
            let rest = triangle.map(|v| mesh.vertices[v as usize].position);
            let moved = [0, 1, 2].map(|i| rest[i] + delta(triangle[i] as usize));
            let change = area_normal(moved) - area_normal(rest);
            for v in triangle {
                *turned.entry(self.corner[v as usize]).or_default() += change;
            }
        }
        let of_corner = |corner: &usize| {
            let change = turned.get(corner)?;
            let rest = self.normals[*corner];
            Some((rest + *change).try_normalize()? - rest.try_normalize()?)
        };
        let deltas = self.corner.iter().map(|c| of_corner(c).unwrap_or_default());
        deltas.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use solid_rs::builder::SceneBuilder;
    use solid_rs::geometry::{Primitive, SkinWeights, Transform, Vertex};
    use solid_rs::scene::{AnimationChannel, Skin};

    /// A flat square facing +Z with a target that lifts its corner (1, 1) and
    /// says nothing about normals, and one that lifts nothing.
    fn square(name: &str, targets: &[&str]) -> Mesh {
        let mut mesh = Mesh::new(name);
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            let mut vertex = Vertex::new(Vec3::new(x, y, 0.0)).with_normal(Vec3::Z);
            vertex.skin_weights = Some(SkinWeights {
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
            mesh.vertices.push(vertex);
        }
        mesh.primitives = vec![Primitive::triangles(vec![0, 1, 2, 0, 2, 3], None)];
        mesh.morph_targets = targets
            .iter()
            .enumerate()
            .map(|(n, name)| {
                let mut position_deltas = vec![Vec3::ZERO; 4];
                position_deltas[2] = Vec3::Z * if n == 0 { 1.0 } else { 1e-9 };
                MorphTarget {
                    name: name.to_string(),
                    position_deltas,
                    ..Default::default()
                }
            })
            .collect();
        mesh
    }

    fn weight(
        node_id: NodeId,
        target_index: usize,
        interpolation: Interpolation,
        values: &[f32],
    ) -> AnimationChannel {
        AnimationChannel {
            target: AnimationTarget::MorphWeight {
                node_id,
                target_index,
            },
            interpolation,
            times: vec![0.0, 1.0],
            values: values.to_vec(),
        }
    }

    fn clip(name: &str, channels: Vec<AnimationChannel>) -> Animation {
        let mut animation = Animation::new(name);
        animation.channels = channels;
        animation
    }

    fn centimetres(rig_node_animations: bool) -> crate::LoadConfig {
        crate::LoadConfig {
            import_scale: Vec3::splat(0.01),
            rig_node_animations,
            ..Default::default()
        }
    }

    #[test]
    fn a_skins_meshes_share_targets_by_name() {
        let mut b = SceneBuilder::new();
        let joint = b.add_root_node("Joint");
        let skin = Skin {
            joints: vec![joint],
            ..Skin::new("Skin")
        };
        let skin = b.push_skin(skin);
        let mut nodes = Vec::new();
        for mesh in [
            square("Head", &["blink", "smile"]),
            square("Lashes", &["", "blink", "blink"]),
        ] {
            let mesh = b.push_mesh(mesh);
            let node = b.add_root_node("Part");
            b.attach_mesh(node, mesh);
            b.attach_skin(node, skin);
            nodes.push(node);
        }
        let cubic = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        b.push_animation(clip(
            "Talk",
            vec![
                weight(nodes[0], 0, Interpolation::CubicSpline, &cubic),
                weight(nodes[0], 1, Interpolation::Linear, &[0.0, 0.0]),
                weight(nodes[1], 1, Interpolation::Linear, &[0.0, 0.5]),
                weight(nodes[1], 2, Interpolation::Step, &[0.0, 0.5]),
                weight(nodes[1], 9, Interpolation::Step, &[0.0, 0.5]),
            ],
        ));
        b.push_animation(clip("Nothing", Vec::new()));
        let scene = b.build();
        let rigs = crate::extract_rigs(&scene, &centimetres(false)).unwrap();
        let rig = &rigs[0];
        assert_eq!(rig.morph_targets, ["blink", "smile", "target_0", "blink_2"]);

        let morphs = &rig.lods[0].morphs;
        assert_eq!(morphs.len(), 4);
        // The square's corner, bound to a normal that leans to the lower corner.
        assert_eq!(
            morphs[0][0].vertex, 0,
            "its normal turns with its triangles"
        );
        let lifted = morphs[0].iter().find(|d| d.vertex == 2).unwrap();
        assert!(
            (lifted.position[2] - 0.01).abs() < 1e-7,
            "in the import's unit"
        );
        let turned = Vec3::from(lifted.normal) + Vec3::Z;
        let expected = Vec3::new(-1.0, -1.0, 2.0).normalize();
        assert!((turned - expected).length() < 1e-5, "{turned}");
        assert!(morphs[1].is_empty(), "noise moves nothing");
        assert!(morphs[2].iter().all(|d| d.vertex >= 4), "the second mesh's");

        assert_eq!(rig.animations.len(), 1, "an empty clip is none");
        let talk = &rig.animations[0];
        assert!(talk.tracks.is_empty());
        assert_eq!(talk.duration, 1.0);
        let names: Vec<&str> = talk.curves.iter().map(|c| &*c.name).collect();
        assert_eq!(
            names,
            ["blink", "blink_2"],
            "one for a name, none for zeros"
        );
        let blink = &talk.curves[0];
        // A key a frame, without those on a straight line between others.
        assert_eq!(blink.keys.first(), Some(&(0.0, 0.0)));
        assert_eq!(blink.keys.last(), Some(&(1.0, 1.0)));
        assert!((20..=31).contains(&blink.keys.len()), "{:?}", blink.keys);
        for &(time, weight) in &blink.keys {
            let eased = time * time * (3.0 - 2.0 * time);
            assert!((weight - eased).abs() < 1e-3, "{time}: {weight}");
        }
        assert!(!blink.step && talk.curves[1].step);
    }

    #[test]
    fn keys_the_others_say_already_are_left_out_and_a_clip_begins_at_zero() {
        let frames: Vec<(f32, f32)> = (0..=60)
            .map(|i| (i as f32 / 30.0, (i as f32 / 10.0 - 2.0).clamp(0.0, 1.0)))
            .collect();
        let times: Vec<f32> = thinned(&frames, false)
            .iter()
            .map(|key| key.0 * 30.0)
            .collect();
        assert_eq!(times, [0.0, 20.0, 30.0, 60.0]);
        let steps = [(0.0, 0.0), (1.0, 0.0), (2.0, 1.0), (3.0, 1.0)];
        assert_eq!(thinned(&steps, true), [(0.0, 0.0), (2.0, 1.0), (3.0, 1.0)]);
        assert_eq!(thinned(&steps[..1], false), [(0.0, 0.0)]);

        let channel = AnimationChannel {
            times: vec![-1.0, 1.0],
            ..weight(NodeId(0), 0, Interpolation::Linear, &[0.0, 1.0])
        };
        assert_eq!(keys(&Curve::of(&channel, 1)), [(0.0, 0.5), (1.0, 1.0)]);
    }

    #[test]
    fn a_face_without_a_skin_is_a_rig_where_its_node_is() {
        let mut b = SceneBuilder::new();
        let mesh = b.push_mesh(square("Face", &["smile"]));
        let node = b.add_root_node("Face");
        b.attach_mesh(node, mesh);
        let turned = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        b.set_transform(
            node,
            Transform {
                translation: Vec3::X * 100.0,
                rotation: turned,
                scale: Vec3::splat(2.0),
            },
        );
        let linear = Interpolation::Linear;
        b.push_animation(clip("Smile", vec![weight(node, 0, linear, &[0.0, 1.0])]));
        let scene = b.build();
        assert!(
            crate::extract_rigs(&scene, &centimetres(false))
                .unwrap()
                .is_empty()
        );
        assert_eq!(crate::unrigged_animations(&scene, &[]), ["Smile"]);

        let rigs = crate::extract_rigs(&scene, &centimetres(true)).unwrap();
        let rig = &rigs[0];
        assert_eq!(rig.animations[0].curves[0].keys, [(0.0, 0.0), (1.0, 1.0)]);
        let deltas = &rig.lods[0].morphs[0];
        let lifted = deltas.iter().find(|d| d.vertex == 2).unwrap();
        let expected = Vec3::X * 0.02;
        assert!((Vec3::from(lifted.position) - expected).length() < 1e-6);
        let normal = Vec3::X + Vec3::from(lifted.normal);
        let expected = turned * Vec3::new(-1.0, -1.0, 2.0).normalize();
        assert!((normal - expected).length() < 1e-5, "{normal}");
    }
}
