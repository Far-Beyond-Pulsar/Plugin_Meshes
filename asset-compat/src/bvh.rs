//! Recorded motion as `.bvh`: a skeleton and one long take, no mesh.
//!
//! The scene [`BvhLoader`] gives is a rigged model like any other, so a take
//! imports as a skeleton, a body and an animation:
//!
//! - **Root.** The file has the hips in the room. An animation of ours has its
//!   way over the ground in a root bone and the body on top of it, so one is
//!   made: under the hips, looking where they look, with the sway of each step
//!   smoothed out. The body is where the take has it, seen from where the
//!   take begins: a clip starts at the origin and looks along +z, wherever in
//!   the room the recording did.
//! - **Unit.** The file does not say one. A person's height does.
//! - **Keys.** A take has one per joint and frame. Those that lie on the line
//!   between their neighbours, to less than anyone sees, are left out.
//! - **Face.** The format has no face. A joint named `blend.` and a shape's
//!   name, with one position channel and nothing below it, is the weight of a
//!   morph target of that name and no bone: a motion capture take writes one
//!   for each value of the face. The body has the targets, which move nothing.
//! - **Body.** A spike from each joint to the next, to see the motion by until
//!   it is on a character.

use solid_rs::SolidError;
use solid_rs::builder::SceneBuilder;
use solid_rs::geometry::{Primitive, SkinWeights, Transform, Vertex};
use solid_rs::glam::{EulerRot, Mat4, Quat, Vec3};
use solid_rs::scene::{
    Animation, AnimationChannel, AnimationTarget, Interpolation, Mesh, MorphTarget, NodeId, Scene,
    Skin,
};
use solid_rs::traits::{FormatInfo, LoadOptions, Loader, ReadSeek};

/// Seconds to each side that the root's way is smoothed over: a step.
const SMOOTH: f32 = 0.5;
/// How far a pose may be from the take where a key is left out: metres, and
/// radians of one joint.
const MOVED: f32 = 0.001;
const TURNED: f32 = 0.004;
/// The longest a joint goes without a key, in seconds.
const LONGEST: f32 = 1.0;
/// Joints and frames a file may have: far more than a take, less than memory.
const MOST_JOINTS: usize = 4096;
const MOST_VALUES: usize = 200_000_000;

/// What the name of a joint that is a weight of the face begins with.
const FACE: &str = "blend.";

static FORMAT: FormatInfo = FormatInfo {
    name: "Biovision Hierarchy",
    id: "bvh",
    extensions: &["bvh"],
    mime_types: &[],
    can_load: true,
    can_save: false,
    spec_version: None,
};

pub struct BvhLoader;

impl Loader for BvhLoader {
    fn load(&self, reader: &mut dyn ReadSeek, _: &LoadOptions) -> solid_rs::Result<Scene> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        // Names from older tools are not always UTF-8.
        let take = Take::parse(&String::from_utf8_lossy(&bytes)).map_err(SolidError::Parse)?;
        Ok(take.scene())
    }

    fn format_info(&self) -> &FormatInfo {
        &FORMAT
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Channel {
    Move(usize),
    Turn(usize),
}

struct Joint {
    name: String,
    parent: Option<usize>,
    offset: Vec3,
    channels: Vec<Channel>,
    /// Where its value of a frame begins.
    first: usize,
    /// The tips below it that no joint follows.
    ends: Vec<Vec3>,
}

struct Take {
    /// Parents come before their children.
    joints: Vec<Joint>,
    /// The morph targets the face has, and where the weight of each is in a frame.
    faces: Vec<(String, usize)>,
    /// Seconds from one frame to the next.
    step: f32,
    /// Values in a frame.
    width: usize,
    values: Vec<f32>,
}

impl Take {
    fn parse(text: &str) -> Result<Self, String> {
        let mut words = text.split_ascii_whitespace();
        let mut joints: Vec<Joint> = Vec::new();
        // The joints that are open, and whether the innermost is an end site.
        let mut open: Vec<usize> = Vec::new();
        let mut at_end = false;
        let mut width = 0;
        expect(&mut words, "HIERARCHY")?;
        loop {
            let word = words.next().ok_or("the file ends in its hierarchy")?;
            match word.to_ascii_uppercase().as_str() {
                "ROOT" | "JOINT" => {
                    if joints.len() == MOST_JOINTS {
                        return Err(format!("more than {MOST_JOINTS} joints"));
                    }
                    if joints.is_empty() != open.is_empty() {
                        return Err("more than one root".into());
                    }
                    // A name can have spaces: it goes on to the brace.
                    let name: Vec<&str> = words.by_ref().take_while(|word| *word != "{").collect();
                    joints.push(Joint {
                        name: name.join(" "),
                        parent: open.last().copied(),
                        offset: Vec3::ZERO,
                        channels: Vec::new(),
                        first: width,
                        ends: Vec::new(),
                    });
                    open.push(joints.len() - 1);
                }
                "END" => {
                    expect(&mut words, "Site")?;
                    expect(&mut words, "{")?;
                    at_end = true;
                }
                "OFFSET" => {
                    let offset = Vec3::new(
                        number(&mut words)?,
                        number(&mut words)?,
                        number(&mut words)?,
                    );
                    let joint = open.last().ok_or("an offset outside a joint")?;
                    if at_end {
                        joints[*joint].ends.push(offset);
                    } else {
                        joints[*joint].offset = offset;
                    }
                }
                "CHANNELS" => {
                    let joint = *open.last().ok_or("channels outside a joint")?;
                    let count = number(&mut words)? as usize;
                    if count > 6 {
                        return Err(format!("{count} channels on one joint"));
                    }
                    joints[joint].first = width;
                    for _ in 0..count {
                        let word = words.next().ok_or("the file ends in its channels")?;
                        joints[joint].channels.push(channel(word)?);
                    }
                    width += count;
                }
                "}" if at_end => at_end = false,
                "}" => {
                    open.pop().ok_or("one brace too many")?;
                }
                "MOTION" if open.is_empty() && !joints.is_empty() => break,
                other => return Err(format!("'{other}' in the hierarchy")),
            }
        }
        expect(&mut words, "Frames:")?;
        let frames = number(&mut words)? as usize;
        expect(&mut words, "Frame")?;
        expect(&mut words, "Time:")?;
        let step = number(&mut words)?;
        if !(step > 0.0 && step < 10.0) {
            return Err(format!("frames {step} seconds long"));
        }
        let count = frames.checked_mul(width).filter(|n| *n <= MOST_VALUES);
        let count = count.ok_or("more frames than fit in memory")?;
        if count == 0 {
            return Err("no motion".into());
        }
        let mut values = Vec::new();
        for _ in 0..count {
            match words.next() {
                Some(word) => values.push(finite(word)?),
                // A recording that was cut off is worth what it has.
                None => break,
            }
        }
        values.truncate(values.len() / width * width);
        if values.is_empty() {
            return Err("no motion".into());
        }
        let faces = take_faces(&mut joints);
        let mut take = Self {
            joints,
            faces,
            step,
            width,
            values,
        };
        take.to_metres();
        Ok(take)
    }

    fn frames(&self) -> usize {
        self.values.len() / self.width
    }

    /// Where each joint stands in the bind pose, from the root joint.
    fn at_rest(&self) -> Vec<Vec3> {
        let mut at: Vec<Vec3> = Vec::with_capacity(self.joints.len());
        for joint in &self.joints {
            let from = joint.parent.map_or(Vec3::ZERO, |parent| at[parent]);
            at.push(from + joint.offset);
        }
        at
    }

    fn to_metres(&mut self) {
        let at = self.at_rest();
        let tips = self.joints.iter().zip(&at).flat_map(|(joint, at)| {
            let ends = joint.ends.iter().map(move |end| *at + *end);
            ends.chain([*at])
        });
        let (low, high) = tips.fold((f32::MAX, f32::MIN), |(low, high), tip| {
            (low.min(tip.y), high.max(tip.y))
        });
        let unit = match high - low {
            tall if tall > 100.0 => 0.01,
            tall if tall > 20.0 => 0.0254,
            _ => 1.0,
        };
        for joint in &mut self.joints {
            joint.offset *= unit;
            joint.ends.iter_mut().for_each(|end| *end *= unit);
        }
        for frame in self.values.chunks_exact_mut(self.width) {
            for joint in &self.joints {
                for (value, channel) in frame[joint.first..].iter_mut().zip(&joint.channels) {
                    if let Channel::Move(_) = channel {
                        *value *= unit;
                    }
                }
            }
        }
    }

    /// A joint's place in its parent at a frame.
    fn pose(&self, frame: usize, joint: usize) -> (Vec3, Quat) {
        let joint = &self.joints[joint];
        let values = &self.values[frame * self.width + joint.first..];
        let (mut at, mut turn) = (joint.offset, Quat::IDENTITY);
        let moves = joint.channels.iter().any(|c| matches!(c, Channel::Move(_)));
        if moves {
            at = Vec3::ZERO;
        }
        for (channel, value) in joint.channels.iter().zip(values) {
            match channel {
                Channel::Move(axis) => at[*axis] = *value,
                Channel::Turn(axis) => {
                    turn *= Quat::from_axis_angle(Vec3::AXES[*axis], value.to_radians());
                }
            }
        }
        (at, turn)
    }

    /// The way over the ground under the root joint: a place and a heading a
    /// frame, without the sway of the steps.
    fn way(&self) -> Vec<(Vec3, Quat)> {
        let raw: Vec<(Vec3, Vec3)> = (0..self.frames())
            .map(|frame| {
                let (at, turn) = self.pose(frame, 0);
                let ahead = (turn * Vec3::Z).with_y(0.0);
                (at.with_y(0.0), ahead.normalize_or(Vec3::Z))
            })
            .collect();
        let reach = (SMOOTH / self.step).round() as usize;
        let weights: Vec<f32> = (0..=reach)
            .map(|away| (-0.5 * (away as f32 / reach.max(1) as f32 * 3.0).powi(2)).exp())
            .collect();
        (0..raw.len())
            .map(|frame| {
                // As far to one side as to the other, or the ends lag.
                let reach = reach.min(frame).min(raw.len() - 1 - frame);
                let (mut at, mut ahead, mut sum) = (Vec3::ZERO, Vec3::ZERO, 0.0);
                for other in frame - reach..=frame + reach {
                    let weight = weights[other.abs_diff(frame)];
                    at += raw[other].0 * weight;
                    ahead += raw[other].1 * weight;
                    sum += weight;
                }
                let ahead = ahead.normalize_or(raw[frame].1);
                let heading = Quat::from_euler(EulerRot::YXZ, ahead.x.atan2(ahead.z), 0.0, 0.0);
                (at / sum, heading)
            })
            .collect()
    }

    fn scene(&self) -> Scene {
        let mut scene = SceneBuilder::named("bvh");
        let root = scene.add_root_node("root");
        let mut nodes: Vec<NodeId> = Vec::with_capacity(self.joints.len());
        let at_rest = self.at_rest();
        // The bind pose stands on the ground.
        let ends = self.joints.iter().zip(&at_rest).flat_map(|(joint, at)| {
            let ends = joint.ends.iter().map(move |end| at.y + end.y);
            ends.chain([at.y])
        });
        let lift = -ends.fold(f32::MAX, f32::min);
        for (index, joint) in self.joints.iter().enumerate() {
            let parent = joint.parent.map_or(root, |parent| nodes[parent]);
            let node = scene.add_child_node(parent, &joint.name);
            let mut at = joint.offset;
            if index == 0 {
                at.y += lift;
            }
            scene.set_transform(node, Transform::IDENTITY.with_translation(at));
            nodes.push(node);
        }

        let mut skin = Skin::new("body");
        skin.skeleton_root = Some(root);
        skin.joints = nodes.clone();
        let up = Vec3::Y * lift;
        skin.inverse_bind_matrices = at_rest
            .iter()
            .map(|at| Mat4::from_translation(-(*at + up)))
            .collect();
        let skin = scene.push_skin(skin);
        let body = scene.push_mesh(self.body(&at_rest, up));
        let shown = scene.add_root_node("body");
        scene.attach_mesh(shown, body);
        scene.attach_skin(shown, skin);
        let mut animation = self.animation(root, &nodes);
        self.add_faces(&mut animation, shown);
        scene.push_animation(animation);
        scene.build()
    }

    /// A spike with four sides from each joint to whatever hangs on it.
    fn body(&self, at_rest: &[Vec3], up: Vec3) -> Mesh {
        let mut mesh = Mesh::new("body");
        let mut indices = Vec::new();
        for (index, joint) in self.joints.iter().enumerate() {
            let children = self.joints.iter().filter(|j| j.parent == Some(index));
            let to = children.map(|child| child.offset);
            for along in to.chain(joint.ends.iter().copied()) {
                if along.length() < 1e-4 {
                    continue;
                }
                let from = at_rest[index] + up;
                let side = along.any_orthonormal_vector();
                let other = along.normalize().cross(side);
                let thick = (along.length() * 0.12).clamp(0.01, 0.05);
                let ring = [side, other, -side, -other].map(|out| from + along * 0.2 + out * thick);
                for corner in 0..4 {
                    let (a, b) = (ring[corner], ring[(corner + 1) % 4]);
                    for triangle in [[from, b, a], [a, b, from + along]] {
                        let normal = (triangle[1] - triangle[0])
                            .cross(triangle[2] - triangle[0])
                            .normalize_or_zero();
                        for point in triangle {
                            indices.push(mesh.vertices.len() as u32);
                            let weights = SkinWeights {
                                joints: [index as u16, 0, 0, 0],
                                weights: [1.0, 0.0, 0.0, 0.0],
                            };
                            mesh.vertices.push(
                                Vertex::new(point)
                                    .with_normal(normal)
                                    .with_uv(solid_rs::glam::Vec2::ZERO)
                                    .with_skin_weights(weights),
                            );
                        }
                    }
                }
            }
        }
        mesh.primitives.push(Primitive::triangles(indices, None));
        mesh.morph_targets = (self.faces.iter())
            .map(|(name, _)| MorphTarget {
                name: name.clone(),
                ..Default::default()
            })
            .collect();
        mesh.compute_bounds();
        mesh
    }

    fn animation(&self, root: NodeId, nodes: &[NodeId]) -> Animation {
        let mut animation = Animation::new("take");
        let mut way = self.way();
        for (index, node) in nodes.iter().enumerate() {
            let mut poses: Vec<(Vec3, Quat)> = (0..self.frames())
                .map(|frame| self.pose(frame, index))
                .collect();
            if index == 0 {
                for (pose, (at, heading)) in poses.iter_mut().zip(&way) {
                    let back = heading.inverse();
                    *pose = (back * (pose.0 - *at), back * pose.1);
                }
            }
            self.add_track(&mut animation, *node, poses);
        }
        let (first, looks) = way[0];
        for (at, heading) in &mut way {
            *at = looks.inverse() * (*at - first);
            *heading = looks.inverse() * *heading;
        }
        self.add_track(&mut animation, root, way);
        animation
    }

    /// The weights of the face, a key a frame.
    fn add_faces(&self, animation: &mut Animation, body: NodeId) {
        let times: Vec<f32> = (0..self.frames()).map(|f| f as f32 * self.step).collect();
        for (target_index, (_, at)) in self.faces.iter().enumerate() {
            let frames = self.values.chunks_exact(self.width);
            animation.channels.push(AnimationChannel {
                target: AnimationTarget::MorphWeight {
                    node_id: body,
                    target_index,
                },
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: frames.map(|frame| frame[*at]).collect(),
            });
        }
    }

    fn add_track(&self, animation: &mut Animation, node: NodeId, mut poses: Vec<(Vec3, Quat)>) {
        // The short way round from each key to the next.
        for frame in 1..poses.len() {
            if poses[frame].1.dot(poses[frame - 1].1) < 0.0 {
                poses[frame].1 = -poses[frame].1;
            }
        }
        let kept = self.kept(&poses);
        let times: Vec<f32> = kept.iter().map(|frame| *frame as f32 * self.step).collect();
        let channel = |target, values| AnimationChannel {
            target,
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values,
        };
        let places = kept.iter().flat_map(|frame| poses[*frame].0.to_array());
        let turns = kept.iter().flat_map(|frame| poses[*frame].1.to_array());
        animation.channels.push(channel(
            AnimationTarget::Translation(node),
            places.collect(),
        ));
        animation
            .channels
            .push(channel(AnimationTarget::Rotation(node), turns.collect()));
    }

    /// The frames to keep of a joint's `poses`: from each the farthest that a
    /// straight line reaches without leaving the ones between.
    fn kept(&self, poses: &[(Vec3, Quat)]) -> Vec<usize> {
        let longest = ((LONGEST / self.step) as usize).max(1);
        let last = poses.len() - 1;
        let fits = |from: usize, to: usize| {
            let ((at, turn), (at_end, turn_end)) = (poses[from], poses[to]);
            (from + 1..to).all(|frame| {
                let along = (frame - from) as f32 / (to - from) as f32;
                let (place, facing) = poses[frame];
                at.lerp(at_end, along).distance(place) < MOVED
                    && turn.slerp(turn_end, along).angle_between(facing) < TURNED
            })
        };
        let mut kept = vec![0];
        let mut from = 0;
        while from < last {
            let end = last.min(from + longest);
            // Doubling, then halving: whole spans are looked at few times.
            let (mut good, mut ahead) = (from + 1, 2);
            while from + ahead <= end && fits(from, from + ahead) {
                good = from + ahead;
                ahead *= 2;
            }
            let mut bad = (from + ahead).min(end + 1);
            while bad - good > 1 {
                let middle = (good + bad) / 2;
                if fits(from, middle) {
                    good = middle;
                } else {
                    bad = middle;
                }
            }
            kept.push(good);
            from = good;
        }
        kept
    }
}

/// Takes the weights of the face ([`FACE`]) out of `joints`: each one's name
/// and where its value of a frame is.
fn take_faces(joints: &mut Vec<Joint>) -> Vec<(String, usize)> {
    let mut parents = vec![false; joints.len()];
    for parent in joints.iter().filter_map(|joint| joint.parent) {
        parents[parent] = true;
    }
    let mut faces = Vec::new();
    // Where each joint is among those that stay.
    let mut now = Vec::with_capacity(joints.len());
    let mut stay = 0;
    let mut parents = parents.into_iter();
    joints.retain_mut(|joint| {
        let above = parents.next().unwrap_or(false);
        let shape = joint.name.strip_prefix(FACE).filter(|s| !s.is_empty());
        let weight = matches!(joint.channels[..], [Channel::Move(_)]);
        let face = shape.filter(|_| weight && !above && joint.parent.is_some());
        now.push(face.is_none().then_some(stay));
        if let Some(shape) = face {
            faces.push((shape.to_string(), joint.first));
            return false;
        }
        stay += 1;
        // Its parent has a child, so it stayed.
        joint.parent = joint.parent.and_then(|parent| now[parent]);
        true
    });
    faces
}

fn channel(word: &str) -> Result<Channel, String> {
    let (axis, kind) = word.split_at_checked(1).unwrap_or_default();
    let axis = match axis {
        "X" | "x" => 0,
        "Y" | "y" => 1,
        "Z" | "z" => 2,
        _ => return Err(format!("a channel named '{word}'")),
    };
    match kind.to_ascii_lowercase().as_str() {
        "position" => Ok(Channel::Move(axis)),
        "rotation" => Ok(Channel::Turn(axis)),
        _ => Err(format!("a channel named '{word}'")),
    }
}

fn expect<'a>(words: &mut impl Iterator<Item = &'a str>, wanted: &str) -> Result<(), String> {
    match words.next() {
        Some(word) if word.eq_ignore_ascii_case(wanted) => Ok(()),
        other => Err(format!("'{}' for '{wanted}'", other.unwrap_or("the end"))),
    }
}

fn number<'a>(words: &mut impl Iterator<Item = &'a str>) -> Result<f32, String> {
    finite(words.next().ok_or("the file ends too early")?)
}

fn finite(word: &str) -> Result<f32, String> {
    let value = word.parse::<f32>().ok().filter(|value| value.is_finite());
    value.ok_or_else(|| format!("'{word}' for a number"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hips and a leg with two joints, in centimetres.
    fn take(frames: &[&str]) -> String {
        format!(
            "HIERARCHY\nROOT Hips\n{{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition \
             Yrotation Xrotation Zrotation\nJOINT Left Knee\n{{\nOFFSET 0 -60 0\nCHANNELS 3 \
             Yrotation Xrotation Zrotation\nEnd Site\n{{\nOFFSET 0 -60 10\n}}\n}}\n}}\nMOTION\n\
             Frames: {}\nFrame Time: 0.1\n{}\n",
            frames.len(),
            frames.join("\n")
        )
    }

    fn world(scene: &Scene, name: &str, time: f32) -> Mat4 {
        fn find(scene: &Scene, from: Mat4, node: NodeId, name: &str, time: f32) -> Option<Mat4> {
            let node = scene.node(node)?;
            let (mut at, mut turn) = (node.transform.translation, node.transform.rotation);
            for channel in &scene.animations[0].channels {
                let next = channel.times.partition_point(|key| *key <= time);
                let next = next.clamp(1, channel.times.len() - 1);
                let (a, b) = (channel.times[next - 1], channel.times[next]);
                let along = (time - a) / (b - a);
                let value = |key: usize, wide: usize| &channel.values[key * wide..][..wide];
                match channel.target {
                    AnimationTarget::Translation(id) if id == node.id => {
                        let of = |key| Vec3::from_slice(value(key, 3));
                        at = of(next - 1).lerp(of(next), along);
                    }
                    AnimationTarget::Rotation(id) if id == node.id => {
                        let of = |key| Quat::from_slice(value(key, 4));
                        turn = of(next - 1).slerp(of(next), along);
                    }
                    _ => {}
                }
            }
            let here = from * Mat4::from_rotation_translation(turn, at);
            if node.name == name {
                return Some(here);
            }
            let mut below = node.children.iter();
            below.find_map(|child| find(scene, here, *child, name, time))
        }
        let mut roots = scene.roots.iter();
        roots
            .find_map(|root| find(scene, Mat4::IDENTITY, *root, name, time))
            .expect("the bone")
    }

    #[test]
    fn a_take_has_its_way_in_the_root_and_its_pose_as_recorded() {
        // Walks along x, looking along x, and sways sideways each step.
        let frames: Vec<String> = (0..60)
            .map(|i| {
                let sway = if i % 10 < 5 { 2.0 } else { -2.0 };
                format!("{} 120 {sway} 90 0 0 0 {} 0", i * 10, i % 7 * 5)
            })
            .collect();
        let lines: Vec<&str> = frames.iter().map(String::as_str).collect();
        let take = Take::parse(&take(&lines)).unwrap();
        let scene = take.scene();
        let first = world(&scene, "root", 0.0);
        assert!(
            first.abs_diff_eq(Mat4::IDENTITY, 1e-4),
            "it begins at the origin"
        );
        // Where in the room that is.
        let turn = Quat::from_rotation_y(90f32.to_radians());
        let room = Mat4::from_rotation_translation(turn, Vec3::new(0.0, 0.0, 0.02));
        let world = |name: &str, time: f32| room * world(&scene, name, time);
        for frame in [0, 13, 30, 41, 58] {
            let time = frame as f32 * 0.1;
            let hips = world("Hips", time);
            let sway = if frame % 10 < 5 { 0.02 } else { -0.02 };
            let there = Vec3::new(frame as f32 * 0.1, 1.2, sway);
            assert!(hips.w_axis.truncate().distance(there) < 3e-3, "{frame}");
            // The knee bends about the hips' own x, which looks along -z.
            let knee = world("Left Knee", time);
            let bend = (frame % 7 * 5) as f32;
            let toe = knee.transform_point3(Vec3::new(0.0, -0.6, 0.1));
            let local = Quat::from_rotation_y(90f32.to_radians())
                * Quat::from_rotation_x(bend.to_radians())
                * Vec3::new(0.0, -0.6, 0.1);
            let wanted = there + Vec3::NEG_Y * 0.6 + local;
            assert!(toe.distance(wanted) < 1e-2, "{frame}: {toe} {wanted}");
            let root = world("root", time);
            assert_eq!(root.w_axis.y, 0.0);
        }
        let root = world("root", 3.0);
        assert!(root.transform_vector3(Vec3::Z).distance(Vec3::X) < 1e-3);
        assert!(root.w_axis.z.abs() < 0.01, "the sway is the body's");
    }

    /// Its face joints become curves with the shapes' names, in no unit.
    #[test]
    fn a_face_is_curves_and_no_bones() {
        let face = "JOINT blend.Blink L\n{\nOFFSET 0 0 0\nCHANNELS 1 Xposition\n\
                    End Site\n{\nOFFSET 0 0 0\n}\n}\nJOINT Left Knee";
        let frames: Vec<String> = (0..11)
            .map(|i| format!("0 120 0 0 0 0 {} 0 {} 0", i as f32 / 10.0, i * 3))
            .collect();
        let lines: Vec<&str> = frames.iter().map(String::as_str).collect();
        let text = take(&lines).replace("JOINT Left Knee", face);
        let read = Take::parse(&text).unwrap();
        assert_eq!(read.faces, [("Blink L".to_string(), 6)]);
        assert_eq!(read.joints[1].name, "Left Knee");
        assert_eq!((read.joints[1].parent, read.joints[1].first), (Some(0), 7));

        let config = crate::LoadConfig::default();
        let rig = crate::extract_rigs(&read.scene(), &config)
            .unwrap()
            .remove(0);
        assert!(rig.bones.iter().all(|bone| !bone.name.contains("blend")));
        let clip = &rig.animations[0];
        let [curve] = &clip.curves[..] else {
            panic!("one curve: {:?}", clip.curves);
        };
        assert_eq!(curve.name, "Blink L");
        // Straight up, so two keys say it.
        let ends = [(0.0, 0.0), (1.0, 1.0)];
        for (key, end) in curve.keys.iter().zip(ends) {
            assert!((key.0 - end.0).abs() < 1e-4 && (key.1 - end.1).abs() < 1e-4);
        }
        assert_eq!(curve.keys.len(), 2, "{:?}", curve.keys);
    }

    #[test]
    fn keys_on_a_line_are_left_out() {
        let frames: Vec<String> = (0..50).map(|i| format!("0 120 {i} 0 0 0 0 0 0")).collect();
        let lines: Vec<&str> = frames.iter().map(String::as_str).collect();
        let scene = Take::parse(&take(&lines)).unwrap().scene();
        for channel in &scene.animations[0].channels {
            assert!(channel.times.len() <= 7, "{:?}", channel.times);
            assert!((channel.duration() - 4.9).abs() < 1e-4);
        }
    }

    #[test]
    fn a_broken_file_is_an_error_and_a_short_one_is_what_it_has() {
        let whole = take(&["0 120 0 0 0 0 0 0 0", "0 120 1 0 0 0 0 0 0"]);
        for cut in ["Xposition", "OFFSET 0 -60", "MOTION", "0.1"] {
            let broken = whole.replacen(cut, "?", 1);
            assert!(Take::parse(&broken).is_err(), "{cut}");
        }
        let cut = &whole[..whole.trim_end().len() - 6];
        assert_eq!(Take::parse(cut).unwrap().frames(), 1);
        assert!(Take::parse("").is_err());
    }
}
