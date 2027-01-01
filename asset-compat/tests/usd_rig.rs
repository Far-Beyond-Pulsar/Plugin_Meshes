//! A skinned USD file gives a rig.

const ARM: &[u8] = include_bytes!("fixtures/blender_arm.usdc");

#[test]
fn a_blender_arm_has_its_bones_weights_and_clip() {
    let scene = helio_asset_compat::load_scene_bytes(ARM, "usd", None).unwrap();
    let [rig] = scene.rigs.as_slice() else {
        panic!("{} rigs", scene.rigs.len());
    };
    let bones: Vec<&str> = rig.bones.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(bones, ["root", "Rig", "Armature", "Lower", "Upper"]);
    // The file is Z up; skinned at rest the arm stands up Y.
    let mut worlds: Vec<glam::Mat4> = Vec::new();
    for bone in &rig.bones {
        let local = glam::Mat4::from_scale_rotation_translation(
            bone.scale.into(),
            glam::Quat::from_array(bone.rotation),
            bone.translation.into(),
        );
        worlds.push(bone.parent.map_or(local, |p| worlds[p] * local));
    }
    let highest = rig.lods[0]
        .vertices
        .iter()
        .map(|v| {
            let joint = &rig.joints[usize::from(v.joints[0])];
            let skin = worlds[joint.bone] * glam::Mat4::from_cols_array(&joint.inverse_bind);
            skin.transform_point3(v.position.into()).y
        })
        .fold(f32::MIN, f32::max);
    assert!((highest - 2.0).abs() < 1e-4, "{highest}");
    let [clip] = rig.animations.as_slice() else {
        panic!("{} clips", rig.animations.len());
    };
    assert_eq!(clip.name, "RigAction");
    assert!((clip.duration - 1.0).abs() < 1e-4);
}
