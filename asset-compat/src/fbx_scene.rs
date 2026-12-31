//! What a loaded FBX scene needs before the conversion, which reads a scene as
//! glTF means it.

use std::collections::HashSet;

use solid_rs::glam::Mat4;
use solid_rs::scene::{NodeId, Scene};

/// Make each skin's inverse bind matrices start from the mesh's own space.
///
/// An FBX cluster's bind is where its joint was in the world, so the loader's
/// inverse bind matrices start from world space. A skinned mesh's vertices are
/// in its node's space, and the conversion, as glTF has it, ignores that node's
/// transform. Without it a character whose mesh node is scaled or turned, as
/// Blender and Maya export them, comes out at the wrong size or lying down.
pub(crate) fn bind_from_mesh_space(scene: &mut Scene) {
    let mut bound = HashSet::new();
    let mut seen: HashSet<NodeId> = HashSet::new();
    let mut stack: Vec<(NodeId, Mat4)> =
        scene.roots.iter().map(|&id| (id, Mat4::IDENTITY)).collect();
    let mut meshes = Vec::new();
    while let Some((id, above)) = stack.pop() {
        let Some(node) = scene.node(id) else {
            continue;
        };
        if !seen.insert(id) {
            continue;
        }
        let world = above * node.transform.to_matrix();
        if let (Some(_), Some(skin)) = (node.mesh, node.skin) {
            meshes.push((skin, world));
        }
        stack.extend(node.children.iter().map(|&child| (child, world)));
    }
    for (skin, world) in meshes {
        // FBX has one skin for each geometry; two nodes drawing it share a bind.
        if !bound.insert(skin) {
            continue;
        }
        if let Some(skin) = scene.skins.get_mut(skin) {
            for bind in &mut skin.inverse_bind_matrices {
                *bind *= world;
            }
        }
    }
}

/// A text FBX writes an object's class before its name (`Model::Hips`); a binary
/// one does not. Names are kept as the binary form has them, so both give the
/// same bones, materials and clips.
pub(crate) fn strip_class_prefixes(scene: &mut Scene) {
    fn strip(name: &mut String) {
        for class in [
            "Model::",
            "Material::",
            "Geometry::",
            "AnimStack::",
            "Deformer::",
        ] {
            if let Some(rest) = name.strip_prefix(class) {
                *name = rest.to_owned();
                return;
            }
        }
    }
    scene
        .nodes
        .iter_mut()
        .for_each(|node| strip(&mut node.name));
    scene
        .meshes
        .iter_mut()
        .for_each(|mesh| strip(&mut mesh.name));
    scene
        .materials
        .iter_mut()
        .for_each(|material| strip(&mut material.name));
    scene.skins.iter_mut().for_each(|skin| {
        strip(&mut skin.name);
    });
    scene
        .animations
        .iter_mut()
        .for_each(|clip| strip(&mut clip.name));
}
