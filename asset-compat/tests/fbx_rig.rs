//! A skinned, animated text FBX laid out as modelling programs export one: the
//! mesh in metres with Z up under a node that turns and scales it, the joints
//! in centimetres with Y up.

#![expect(clippy::disallowed_methods)]

use std::fs;

use glam::{Mat4, Quat, Vec3};
use helio_asset_compat::{
    load_scene_file_with_values, ImportedRig, OptionValue, OptionValues, RigVertex,
};

const IDENTITY: &str = "1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1";
/// The arm's bind: one metre (100 units) up.
const ARM_BIND: &str = "1,0,0,0,0,1,0,0,0,0,1,0,0,100,0,1";
/// One second in FBX time.
const SECOND: i64 = 46_186_158_000;

/// Two bones, `Root` and `Arm` (one metre above it), and a strip of four
/// vertices: the lower two on `Root`, the upper two on `Arm`. `Wave` turns the
/// arm a quarter turn about Z over a second.
fn rig() -> String {
    format!(
        r#"; FBX 7.4.0 project file
Objects:  {{
    Geometry: 1, "Geometry::Strip", "Mesh" {{
        Vertices: *12 {{ a: 0,0,0, 0.1,0,0, 0,0,1, 0.1,0,2 }}
        PolygonVertexIndex: *6 {{ a: 0,1,-3, 2,1,-4 }}
    }}
    Model: 2, "Model::Body", "Mesh" {{
        Properties70:  {{
            P: "Lcl Rotation", "Lcl Rotation", "", "A",-90,0,0
            P: "Lcl Scaling", "Lcl Scaling", "", "A",100,100,100
        }}
    }}
    Model: 3, "Model::Root", "LimbNode" {{
    }}
    Model: 4, "Model::Arm", "LimbNode" {{
        Properties70:  {{
            P: "Lcl Translation", "Lcl Translation", "", "A",0,100,0
        }}
    }}
    Material: 5, "Material::Skin", "" {{
    }}
    Deformer: 6, "Deformer::Skin", "Skin" {{
    }}
    Deformer: 7, "SubDeformer::Root", "Cluster" {{
        Indexes: *2 {{ a: 0,1 }}
        Weights: *2 {{ a: 1,1 }}
        TransformLink: *16 {{ a: {IDENTITY} }}
    }}
    Deformer: 8, "SubDeformer::Arm", "Cluster" {{
        Indexes: *2 {{ a: 2,3 }}
        Weights: *2 {{ a: 1,1 }}
        TransformLink: *16 {{ a: {ARM_BIND} }}
    }}
    AnimationStack: 9, "AnimStack::Wave", "" {{
    }}
    AnimationLayer: 10, "AnimLayer::Base", "" {{
    }}
    AnimationCurveNode: 11, "AnimCurveNode::R", "" {{
    }}
    AnimationCurve: 12, "AnimCurve::", "" {{
        KeyTime: *2 {{ a: 0,{SECOND} }}
        KeyValueFloat: *2 {{ a: 0,90 }}
    }}
}}
Connections:  {{
    C: "OO",2,0
    C: "OO",3,0
    C: "OO",4,3
    C: "OO",1,2
    C: "OO",5,2
    C: "OO",6,1
    C: "OO",7,6
    C: "OO",8,6
    C: "OO",3,7
    C: "OO",4,8
    C: "OO",10,9
    C: "OO",11,10
    C: "OP",11,4, "Lcl Rotation"
    C: "OP",12,11, "d|Z"
}}
"#
    )
}

fn load() -> ImportedRig {
    let dir = std::env::temp_dir().join(format!("helio_fbx_rig_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("character.fbx");
    fs::write(&path, rig()).unwrap();
    let mut values = OptionValues::new();
    values.set("merge_meshes", OptionValue::Bool(true));
    values.set("unit_scale", OptionValue::Float(0.01));
    let scene = load_scene_file_with_values(&path, &values);
    let _ = fs::remove_dir_all(&dir);
    let mut rigs = scene.expect("the rig loads").rigs;
    assert_eq!(rigs.len(), 1);
    rigs.remove(0)
}

/// Where each vertex is when bone `n`'s local rotation is turned by `turn`.
fn posed(rig: &ImportedRig, turned: usize, turn: Quat) -> Vec<Vec3> {
    let mut world: Vec<Mat4> = Vec::new();
    for (index, bone) in rig.bones.iter().enumerate() {
        let mut rotation = Quat::from_array(bone.rotation);
        if index == turned {
            rotation = turn;
        }
        let local = Mat4::from_scale_rotation_translation(
            bone.scale.into(),
            rotation,
            bone.translation.into(),
        );
        world.push(bone.parent.map_or(Mat4::IDENTITY, |parent| world[parent]) * local);
    }
    let skin = |vertex: &RigVertex| {
        (0..4).fold(Vec3::ZERO, |sum, k| {
            let joint = &rig.joints[usize::from(vertex.joints[k])];
            let matrix = world[joint.bone] * Mat4::from_cols_array(&joint.inverse_bind);
            sum + matrix.transform_point3(vertex.position.into()) * vertex.weights[k]
        })
    };
    rig.lods[0].vertices.iter().map(skin).collect()
}

fn has(points: &[Vec3], want: [f32; 3]) {
    let want = Vec3::from(want);
    assert!(
        points.iter().any(|p| p.distance(want) < 1e-4),
        "{want} is not in {points:?}"
    );
}

#[test]
fn a_skinned_fbx_has_its_bones_weights_bind_pose_and_clip() {
    let rig = load();
    let names: Vec<&str> = rig.bones.iter().map(|bone| bone.name.as_str()).collect();
    assert_eq!(names, ["Root", "Arm"]);
    assert_eq!(rig.bones[1].parent, Some(0));
    assert!(Vec3::from(rig.bones[1].translation).distance(Vec3::Y) < 1e-5);
    assert_eq!(rig.material_names, ["Skin"]);
    for vertex in &rig.lods[0].vertices {
        assert!((vertex.weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    // At the bind pose the strip stands two metres up, as the program drew it.
    let at_rest = posed(&rig, usize::MAX, Quat::IDENTITY);
    for want in [
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 2.0, 0.0],
    ] {
        has(&at_rest, want);
    }

    assert_eq!(rig.animations.len(), 1);
    let clip = &rig.animations[0];
    assert_eq!(clip.name, "Wave");
    assert!((clip.duration - 1.0).abs() < 1e-5, "{}", clip.duration);
    assert_eq!(clip.tracks.len(), 1);
    let track = &clip.tracks[0];
    assert_eq!(track.bone, 1);
    let last = track.keys.last().expect("keys");
    let waved = posed(&rig, 1, Quat::from_array(last.rotation));
    has(&waved, [0.1, 0.0, 0.0]);
    has(&waved, [-1.0, 1.1, 0.0]);
}
