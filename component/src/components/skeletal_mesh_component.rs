//! Skinned meshes placed in the scene and their SceneDB asset bindings.
//!
//! The asset files are addressed by typed stable ids. SceneDB owns the loaded
//! mesh; the component mirrors the vertex skin stream and the current joint
//! palette into the renderer's shared GPU scene.
//!
//! The mesh shows the pose an animator gives it
//! ([`SkeletalMeshComponent::show_pose`], through
//! `helio_component::skinning::SkinnedMeshAccess`): the animation plugin owns
//! the pose, the mesh its bind poses and palette. A bone the pose does not
//! cover (every bone, with no animator) is at its skeleton's rest pose
//! ([`rest_pose`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine_class_derive::{engine_class, register_scene_props_applier, world_component};
use helio_mesh_api::PackedVertex;
use pulsar_reflection::{
    AssetKind, AssetRef, ScenePropsProjector, SkeletalMeshAssetKind, SkeletonAssetKind,
};
use pulsar_scenedb::{AssetId, AssetPayload, AssetView};
use serde_json::Value;
use skeletal_assets::diagnostics::Diagnostic;
use std::collections::HashMap;

use crate::components::{MeshGeometryKey, StaticMeshDraw};
use crate::mesh_cache::MeshSection;

/// The skinned mesh's class name: its records and the animator's lookup.
pub const SKELETAL_MESH_COMPONENT: &str = "SkeletalMeshComponent";
pub const SKELETAL_MESH_ASSET_KIND: &str = SkeletalMeshAssetKind::KIND;
pub const SKELETAL_SKIN_HANDLES_BUFFER: &str = "skeletal_skin_vertices::handles";
pub const SKELETAL_PALETTE_HANDLES_BUFFER: &str = "skeletal_bone_palette::handles";

/// Per-vertex skin data: the meshes api owns the row (`SKIN_VERTICES`).
pub use helio_mesh_api::SkinVertex;

mod links;
pub use links::relink_skeletal_meshes;
mod pose_holder;
pub use pose_holder::{drive_held_bones, held_pose, release_held_bones, set_animated_meshes};
mod bounds;
mod rest_pose;
pub use rest_pose::skeleton_file_changed;

#[derive(Clone)]
pub struct LoadedSkeletalMesh(
    pub Arc<skeletal_assets::skmesh::SkeletalMeshAsset>,
    Arc<rest_pose::RestPose>,
    Arc<bounds::SkinBounds>,
);

/// A skinned mesh placed in the scene. The authored link is a typed UUID;
/// loaded data and GPU-ready geometry are derived and never serialized.
#[engine_class(
    category = "Rendering",
    default,
    clone,
    debug,
    serialize,
    deserialize,
    scene_store
)]
pub struct SkeletalMeshComponent {
    #[property]
    pub mesh: Option<AssetRef<SkeletalMeshAssetKind>>,

    /// The resolved [`Self::mesh`]. SceneDB counts an `AssetId` field as a
    /// reference by itself, on both sides of every write: a field read, so a
    /// write looks nothing up ([`relink_skeletal_meshes`] follows the index).
    #[serde(skip)]
    pub mesh_asset_id: AssetId,
    /// The skeleton the mesh is bound to, read from the mesh header. The mesh
    /// is the only authority; the component never stores a skeleton ref.
    #[serde(skip)]
    pub mesh_skeleton: Option<AssetRef<SkeletonAssetKind>>,
    /// The file [`Self::mesh_skeleton`] resolved to: what tells a changed
    /// skeleton file.
    #[serde(skip)]
    skeleton_file: Option<PathBuf>,
    /// The loaded mesh's skeleton at rest.
    #[serde(skip)]
    rest_pose: Arc<rest_pose::RestPose>,
    /// What bounds the loaded mesh in any pose.
    #[serde(skip)]
    skin_bounds: Arc<bounds::SkinBounds>,
    /// Repairable problems with the component's asset links, recomputed whenever
    /// they change. Never serialized.
    #[serde(skip)]
    pub diagnostics: Vec<Diagnostic>,
    /// A skeleton ref found in an old saved component; kept only to report a
    /// disagreement with the mesh.
    #[serde(skip)]
    legacy_skeleton: Option<AssetRef<SkeletonAssetKind>>,
    #[serde(skip)]
    pub loaded_mesh: Option<Arc<skeletal_assets::skmesh::SkeletalMeshAsset>>,
    /// What the loaded mesh's material slots draw, in slot order
    /// ([`Self::slot_materials`]); empty until it has loaded.
    #[serde(skip)]
    slot_materials: Arc<[helio_mats::instance::MaterialSource]>,
    /// The pose an animator shows (model-space matrices by skeleton bone id,
    /// [`Self::show_pose`]); empty for the rest pose. Kept so a reloaded mesh
    /// shows it again.
    #[serde(skip)]
    pose_bones: Arc<[String]>,
    #[serde(skip)]
    pose: Vec<[[f32; 4]; 4]>,
    /// What the mesh showed before a physics rig drove its bones; `None` while
    /// no rig does ([`pose_holder`]).
    #[serde(skip)]
    under_rig: Option<pose_holder::ShownPose>,
    #[serde(skip)]
    pub bounds_local: [f32; 4],
    #[serde(skip)]
    pub mesh_sections: Vec<MeshSection>,
    #[serde(skip)]
    pub geometry_key: MeshGeometryKey,

    /// The rest mesh: its vertices and indices in the meshes' pools, joined
    /// into object rows by the scene join. The skin cache's pass blends them
    /// with the skin influences and the palette below into the instance's
    /// posed vertices (`crate::skin_cache`), which every drawer and the
    /// ray-traced scene read.
    #[gpu(buffer = "builtin_mesh_vertex", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub vertices: Vec<PackedVertex>,
    #[gpu(buffer = "builtin_mesh_index", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub indices: Vec<u32>,
    // `helio_mesh_api::SKIN_VERTICES` (an attribute takes no const;
    // `skin_buffers_are_the_mesh_api_keys` pins it).
    #[gpu(buffer = "skeletal_skin_vertices", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub skin_vertices: Vec<SkinVertex>,
    /// The joint palette the pose gives: one matrix a joint, the joint's
    /// bone in the pose times its inverse bind.
    #[serde(skip)]
    pub bone_palette: Vec<[[f32; 4]; 4]>,
    /// [`Self::bone_palette`] followed by the palette of the pose shown
    /// before it, mirrored for the skin cache's pass: it blends both, so the
    /// previous positions motion vectors need cost no read of the cache.
    // `helio_mesh_api::SKELETAL_BONE_PALETTE` (pinned as above).
    #[gpu(buffer = "skeletal_bone_palette")]
    #[serde(skip)]
    pub gpu_bone_palettes: Vec<[[f32; 4]; 4]>,
}

#[register_scene_props_applier]
impl ScenePropsProjector for SkeletalMeshComponent {
    const CLASS_NAME: &'static str = SKELETAL_MESH_COMPONENT;
    fn apply_scene_props(props: &mut HashMap<String, Value>, _component_data: Option<&Value>) {
        props.remove("mesh");
        props.remove("skeleton");
    }
}

#[world_component(
    decode = decode_skeletal_mesh_component,
    property_written = skeletal_mesh_property_written
)]
impl SkeletalMeshComponent {}

impl SkeletalMeshComponent {
    /// Rebuild all resolved SceneDB references after a decode or authored edit.
    pub fn attach_assets(&mut self) {
        register_skeletal_mesh_assets();
        self.mesh_asset_id = asset_id_for_ref(self.mesh.as_ref());
        self.mesh_skeleton = mesh_skeleton_ref(self.mesh.as_ref());
        self.skeleton_file = self.mesh_skeleton.as_ref().and_then(path_for_ref);
        if self.mesh_asset_id.is_zero() {
            self.loaded_mesh = None;
            self.clear_mesh();
        }
        self.refresh_diagnostics();
    }

    /// What the mesh is bound to, as an animator reads it.
    pub fn binding(&self) -> helio_component::skinning::SkinBinding {
        helio_component::skinning::SkinBinding {
            mesh: self.mesh.as_ref().map(|mesh| mesh.as_str().to_string()),
            skeleton: self.mesh_skeleton.as_ref().map(|s| s.as_str().to_string()),
        }
    }

    /// What each material slot of the mesh draws: the material the mesh asset
    /// assigns it, or the default surface.
    pub fn slot_materials(&self) -> &[helio_mats::instance::MaterialSource] {
        static DEFAULT: std::sync::LazyLock<[helio_mats::instance::MaterialSource; 1]> =
            std::sync::LazyLock::new(|| [crate::mesh_materials::default_source()]);
        if self.slot_materials.is_empty() {
            &*DEFAULT
        } else {
            &self.slot_materials
        }
    }

    /// Show `pose` (model-space matrices, `bones` naming each skeleton bone)
    /// and refresh the joint palette: each joint's bone in the pose times the
    /// joint's inverse bind matrix. A bone the pose does not name is at the
    /// skeleton's rest pose.
    pub fn show_pose(&mut self, bones: Arc<[String]>, pose: Vec<[[f32; 4]; 4]>) {
        self.pose_bones = bones;
        self.pose = pose;
        self.refresh_palette();
    }

    fn refresh_palette(&mut self) {
        let Some(mesh) = &self.loaded_mesh else {
            self.bone_palette.clear();
            self.gpu_bone_palettes.clear();
            return;
        };
        let world: HashMap<_, _> = self
            .pose_bones
            .iter()
            .zip(&self.pose)
            .map(|(id, m)| {
                (
                    id.clone(),
                    skeletal_assets::math::Mat4(glam::Mat4::from_cols_array_2d(m).to_cols_array()),
                )
            })
            .collect();
        let palette = mesh
            .joints
            .iter()
            .map(|joint| {
                let bones = if world.contains_key(&joint.bone) {
                    &world
                } else {
                    &self.rest_pose.bones
                };
                let m = skeletal_assets::skinning::joint_matrix(joint, bones);
                glam::Mat4::from_cols_array(&m.0).to_cols_array_2d()
            })
            .collect();
        self.set_palette(palette);
    }

    /// Show `current` (one matrix a joint) after whatever palette was shown
    /// before it (none, or another joint count: no motion). A changed palette
    /// moves [`Self::bounds_local`] with it.
    pub fn set_palette(&mut self, current: Vec<[[f32; 4]; 4]>) {
        if current != self.bone_palette {
            if let Some(bounds) = self.skin_bounds.posed(&current) {
                self.bounds_local = bounds;
            }
        }
        let previous = if self.bone_palette.len() == current.len() {
            std::mem::take(&mut self.bone_palette)
        } else {
            current.clone()
        };
        self.bone_palette = current;
        self.gpu_bone_palettes.clear();
        self.gpu_bone_palettes.extend_from_slice(&self.bone_palette);
        self.gpu_bone_palettes.extend_from_slice(&previous);
    }

    fn clear_mesh(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.skin_vertices.clear();
        self.bone_palette.clear();
        self.gpu_bone_palettes.clear();
        self.mesh_sections.clear();
        self.slot_materials = Default::default();
        self.rest_pose = Default::default();
        self.skin_bounds = Default::default();
        self.bounds_local = [0.0, 0.0, 0.0, 0.5];
        self.geometry_key = MeshGeometryKey::NONE;
    }

    fn load_mesh(&mut self, asset: &skeletal_assets::skmesh::SkeletalMeshAsset) {
        self.clear_mesh();
        let Some(lod) = asset.lod0() else {
            return;
        };
        self.vertices = lod
            .vertices
            .iter()
            .map(|v| {
                let normal = glam::Vec3::from_array(v.normal).normalize_or_zero();
                PackedVertex::from_components(
                    v.position,
                    normal.to_array(),
                    v.uv,
                    [1.0, 0.0, 0.0],
                    1.0,
                )
            })
            .collect();
        self.indices = lod.indices.clone();
        self.skin_vertices = lod
            .vertices
            .iter()
            .map(|v| SkinVertex {
                joints: v.joints.map(u32::from),
                weights: v.weights,
            })
            .collect();
        self.mesh_sections = lod
            .sections
            .iter()
            .map(|s| MeshSection {
                first_index: s.first_index,
                index_count: s.index_count,
                material_slot: s.material_slot,
            })
            .collect();
        self.bounds_local = bounding_sphere(lod.vertices.iter().map(|v| v.position));
        // SceneDB's keyed mesh pools use this identity to make the geometry
        // resident exactly once per source mesh while poses change separately.
        let key = asset
            .id
            .to_string()
            .bytes()
            .fold(0xcbf29ce484222325u128, |h, b| {
                (h ^ u128::from(b)).wrapping_mul(0x100000001b3)
            })
            .max(1);
        self.geometry_key = MeshGeometryKey(key);
    }

    /// Recompute [`Self::diagnostics`] from the resolved links.
    pub fn refresh_diagnostics(&mut self) {
        self.diagnostics = link_diagnostics(
            self.mesh.as_ref(),
            self.mesh_asset_id.is_zero(),
            self.mesh_skeleton.as_ref(),
            self.legacy_skeleton.as_ref(),
        );
        for d in &self.diagnostics {
            tracing::warn!(code = d.code, "{}", d.message);
        }
    }
}

fn bounding_sphere(positions: impl Iterator<Item = [f32; 3]>) -> [f32; 4] {
    let points: Vec<_> = positions.map(glam::Vec3::from_array).collect();
    if points.is_empty() {
        return [0.0, 0.0, 0.0, 0.5];
    }
    let min = points
        .iter()
        .copied()
        .reduce(glam::Vec3::min)
        .unwrap_or(glam::Vec3::ZERO);
    let max = points
        .iter()
        .copied()
        .reduce(glam::Vec3::max)
        .unwrap_or(glam::Vec3::ZERO);
    let center = (min + max) * 0.5;
    let radius = points
        .iter()
        .map(|p| p.distance(center))
        .fold(0.0, f32::max);
    [center.x, center.y, center.z, radius]
}

/// Problems with a component's asset links, as repairable diagnostics.
pub(crate) fn link_diagnostics(
    mesh: Option<&AssetRef<SkeletalMeshAssetKind>>,
    mesh_unresolved: bool,
    mesh_skeleton: Option<&AssetRef<SkeletonAssetKind>>,
    legacy_skeleton: Option<&AssetRef<SkeletonAssetKind>>,
) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    if mesh.is_some() && mesh_unresolved {
        out.push(
            Diagnostic::error(
                "component.mesh_unresolved",
                "The skeletal mesh is not in this project's asset index",
            )
            .at("mesh")
            .repair("Pick the mesh again or restore the missing file"),
        );
    } else if mesh.is_some() && mesh_skeleton.is_none() {
        out.push(
            Diagnostic::error(
                "component.mesh_without_skeleton",
                "The skeletal mesh names no skeleton, so it cannot be posed",
            )
            .at("mesh")
            .repair("Bind the mesh to a skeleton in the Skeletal Mesh editor"),
        );
    }
    if let Some(legacy) = legacy_skeleton {
        if mesh_skeleton.is_some_and(|m| m != legacy) {
            out.push(
                Diagnostic::warning(
                    "component.legacy_skeleton_disagrees",
                    "This component was saved with a skeleton that differs from its mesh's; the mesh's skeleton is used and the old value is dropped on the next save",
                )
                .at("skeleton")
                .repair("Check that the mesh is the one you meant, then save the scene"),
            );
        }
    }
    out
}

/// The skeleton the mesh at `mesh` is bound to, read from its header only.
fn mesh_skeleton_ref(
    mesh: Option<&AssetRef<SkeletalMeshAssetKind>>,
) -> Option<AssetRef<SkeletonAssetKind>> {
    let path = path_for_ref(mesh?)?;
    match skeletal_assets::skmesh::SkeletalMeshAsset::peek_header_at(&path) {
        Ok((_, skeleton)) => skeleton.map(|s| s.to_ref()),
        Err(error) => {
            tracing::warn!(%error, path = %path.display(), "could not read the skeletal mesh header");
            None
        }
    }
}

/// The project file a typed reference resolves to, through the file index.
fn path_for_ref<K: AssetKind>(reference: &AssetRef<K>) -> Option<PathBuf> {
    let root = PathBuf::from(engine_state::get_project_path()?);
    let path = engine_fs::open_project_file_index(&root)
        .ok()
        .flatten()
        .and_then(|index| {
            index
                .path_for_asset_id_kind(K::KIND, reference.as_str())
                .ok()
                .flatten()
        });
    let first_miss = engine_fs::first_unresolved(K::KIND, reference.as_str(), path.is_some());
    let Some(path) = path else {
        if first_miss {
            tracing::warn!(
                kind = K::KIND,
                id = reference.as_str(),
                "skeletal asset id is not indexed in this project"
            );
        }
        return None;
    };
    let full_path = root.join(&path);
    Some(engine_fs::virtual_fs::canonicalize(&full_path).unwrap_or(full_path))
}

fn asset_id_for_ref<K: AssetKind>(reference: Option<&AssetRef<K>>) -> AssetId {
    let Some(path) = reference.and_then(path_for_ref) else {
        return AssetId::ZERO;
    };
    AssetId::declare(K::KIND, &path.to_string_lossy())
}

pub fn register_skeletal_mesh_assets() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        pulsar_scenedb::register_loader(SKELETAL_MESH_ASSET_KIND, load_skeletal_mesh);
        pulsar_scenedb::register_binding::<SkeletalMeshComponent>(
            SKELETAL_MESH_ASSET_KIND,
            bind_skeletal_mesh,
        );
    });
}

fn load_skeletal_mesh(source: &str) -> Result<AssetPayload, String> {
    let bytes = engine_fs::virtual_fs::read_file(Path::new(source))
        .map_err(|e| format!("could not read skeletal mesh '{source}': {e}"))?;
    let mesh = skeletal_assets::skmesh::SkeletalMeshAsset::decode(&bytes)
        .map_err(|e| format!("could not decode skeletal mesh '{source}': {e}"))?;
    let rest = rest_pose::RestPose::load(&mesh);
    let bounds = bounds::SkinBounds::new(&mesh);
    Ok(Arc::new(LoadedSkeletalMesh(
        Arc::new(mesh),
        Arc::new(rest),
        Arc::new(bounds),
    )))
}

fn bind_skeletal_mesh(component: &mut SkeletalMeshComponent, view: &AssetView) {
    if view.id != component.mesh_asset_id {
        return;
    }
    if let Some(loaded) = view.payload::<LoadedSkeletalMesh>() {
        component.load_mesh(&loaded.0);
        component.rest_pose = loaded.1.clone();
        component.skin_bounds = loaded.2.clone();
        component.slot_materials =
            crate::mesh_materials::skinned_sources(&loaded.0.material_slots, path_for_ref).into();
        component.loaded_mesh = Some(loaded.0.clone());
    } else {
        component.loaded_mesh = None;
        component.clear_mesh();
    }
    component.refresh_palette();
}

fn decode_skeletal_mesh_component(data: &Value) -> Result<SkeletalMeshComponent, String> {
    let mut component: SkeletalMeshComponent = pulsar_world_registry::decode_json(data)?;
    // Scenes saved before the mesh became the only skeleton authority carry a
    // `skeleton` ref. It is not part of the component any more; if it disagrees
    // with the mesh the user is told, and the next save drops it.
    component.legacy_skeleton = data
        .get("skeleton")
        .and_then(Value::as_str)
        .and_then(AssetRef::parse);
    component.attach_assets();
    Ok(component)
}

fn skeletal_mesh_property_written(component: &mut SkeletalMeshComponent, property: Option<&str>) {
    if matches!(property, None | Some("mesh")) {
        component.attach_assets();
    }
    component.refresh_diagnostics();
}

fn skeletal_mesh_draw_dispatch(
    mirror: &pulsar_scenedb::gpu::GpuMirrorHandle,
    row: u32,
    data: *const (),
    is_new_insert: bool,
) {
    // SAFETY: SceneDB invokes the registration only for this component id.
    let component = unsafe { &*(data as *const SkeletalMeshComponent) };
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &skinned_draw(component), is_new_insert);
}

/// The draw data for the skinned `mesh`: each section with its own slot's
/// material row.
fn skinned_draw(mesh: &SkeletalMeshComponent) -> StaticMeshDraw {
    StaticMeshDraw {
        bounds_local: mesh.bounds_local,
        flags: helio_mesh_api::INSTANCE_FLAG_MOVABLE | helio_mesh_api::INSTANCE_FLAG_SKINNED,
        // Skinned meshes are never virtual geometry.
        vg_asset: [0; 4],
        // Nor do they have impostors.
        impostor: [0; 4],
        sections: mesh.mesh_sections.iter().map(Into::into).collect(),
    }
}

fn skeletal_mesh_draw_clear(mirror: &pulsar_scenedb::gpu::GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<StaticMeshDraw>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<SkeletalMeshComponent>,
        dispatch: skeletal_mesh_draw_dispatch,
    }
}
pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<SkeletalMeshComponent>,
        clear: skeletal_mesh_draw_clear,
    }
}

#[cfg(test)]
mod authority_tests {
    use super::*;

    /// The skin buffers' `#[gpu(buffer = ...)]` attributes (which take no
    /// const) name the meshes api's keys.
    #[test]
    fn skin_buffers_are_the_mesh_api_keys() {
        assert_eq!(
            helio_mesh_api::SKELETAL_SKIN_VERTICES,
            "skeletal_skin_vertices"
        );
        assert_eq!(
            helio_mesh_api::SKELETAL_BONE_PALETTE,
            "skeletal_bone_palette"
        );
    }

    const MESH: &str = "11111111-1111-4111-8111-111111111111";
    const SKELETON_A: &str = "aaaaaaaa-0000-4000-8000-00000000000a";
    const SKELETON_B: &str = "bbbbbbbb-0000-4000-8000-00000000000b";

    fn skeleton(id: &str) -> Option<AssetRef<SkeletonAssetKind>> {
        AssetRef::parse(id)
    }

    fn codes(d: &[Diagnostic]) -> Vec<&'static str> {
        d.iter().map(|d| d.code).collect()
    }

    #[test]
    fn the_component_has_no_authored_skeleton_and_old_values_do_not_come_back() {
        let old = serde_json::json!({
            "mesh": MESH,
            "skeleton": SKELETON_B,
            "animation": null,
            "playing": true,
            "looping": false,
            "playback_rate": 1.0
        });
        let component = decode_skeletal_mesh_component(&old).expect("old scenes still load");
        assert_eq!(component.mesh.as_ref().map(|m| m.as_str()), Some(MESH));
        let saved = serde_json::to_value(&component).unwrap();
        assert!(
            saved.get("skeleton").is_none(),
            "the skeleton is no longer written: {saved}"
        );
        assert_eq!(saved["mesh"], MESH);
        // and a fresh component never writes one either
        assert!(
            serde_json::to_value(SkeletalMeshComponent::default())
                .unwrap()
                .get("skeleton")
                .is_none()
        );
    }

    #[test]
    fn an_old_skeleton_that_disagrees_with_the_mesh_is_a_repairable_diagnostic() {
        let mesh: AssetRef<SkeletalMeshAssetKind> = AssetRef::parse(MESH).unwrap();
        let agree = link_diagnostics(
            Some(&mesh),
            false,
            skeleton(SKELETON_A).as_ref(),
            skeleton(SKELETON_A).as_ref(),
        );
        assert!(agree.is_empty(), "{agree:?}");
        let disagree = link_diagnostics(
            Some(&mesh),
            false,
            skeleton(SKELETON_A).as_ref(),
            skeleton(SKELETON_B).as_ref(),
        );
        assert_eq!(codes(&disagree), ["component.legacy_skeleton_disagrees"]);
        assert!(disagree[0].repair.is_some());
        assert_eq!(
            disagree[0].severity,
            skeletal_assets::issue::Severity::Warning
        );
        // no legacy value, no diagnostic
        assert!(
            link_diagnostics(Some(&mesh), false, skeleton(SKELETON_A).as_ref(), None).is_empty()
        );
    }

    #[test]
    fn unresolved_meshes_and_meshes_without_skeletons_are_reported() {
        let mesh: AssetRef<SkeletalMeshAssetKind> = AssetRef::parse(MESH).unwrap();
        assert_eq!(
            codes(&link_diagnostics(Some(&mesh), true, None, None)),
            ["component.mesh_unresolved"]
        );
        assert_eq!(
            codes(&link_diagnostics(Some(&mesh), false, None, None)),
            ["component.mesh_without_skeleton"]
        );
        // no mesh at all is not an error: the component is simply empty
        assert!(link_diagnostics(None, true, None, None).is_empty());
    }

    /// The mesh turns the pose an animator shows it into its palette (each
    /// joint's bone times the joint's inverse bind) and shows its bind pose
    /// with no pose.
    #[test]
    fn the_mesh_skins_the_pose_it_is_shown_and_its_bind_pose_without_one() {
        let translate = |x: f32, y: f32| glam::Mat4::from_translation(glam::Vec3::new(x, y, 0.0));
        let mut asset = skeletal_assets::skmesh::SkeletalMeshAsset::new(None);
        asset.joints = vec![
            skeletal_assets::skmesh::Joint {
                bone: "a".into(),
                inverse_bind: translate(-1.0, 0.0).to_cols_array(),
            },
            skeletal_assets::skmesh::Joint {
                bone: "b".into(),
                inverse_bind: glam::Mat4::IDENTITY.to_cols_array(),
            },
        ];
        let mut mesh = SkeletalMeshComponent {
            loaded_mesh: Some(Arc::new(asset)),
            ..Default::default()
        };
        mesh.show_pose(Arc::from(Vec::<String>::new()), Vec::new());
        let identity = glam::Mat4::IDENTITY.to_cols_array_2d();
        assert_eq!(mesh.bone_palette, vec![identity; 2], "the bind pose");

        let bones: Arc<[String]> = vec!["b".to_string(), "a".to_string()].into();
        mesh.show_pose(
            bones,
            vec![
                translate(0.0, 2.0).to_cols_array_2d(),
                translate(1.0, 0.0).to_cols_array_2d(),
            ],
        );
        assert_eq!(
            mesh.bone_palette[0], identity,
            "a's bone over its inverse bind"
        );
        assert_eq!(mesh.bone_palette[1], translate(0.0, 2.0).to_cols_array_2d());
        assert_eq!(mesh.bone_palette.len(), 2, "one matrix a joint");
        assert_eq!(
            mesh.gpu_bone_palettes[2..],
            [identity, identity],
            "then the previous pose's"
        );
    }

    /// The scene join draws a section with the row its `material_slot` names.
    #[test]
    fn each_section_of_a_skinned_mesh_draws_with_its_own_slot() {
        let mut mesh = SkeletalMeshComponent::default();
        mesh.mesh_sections = [(0, 3, 2), (3, 6, 0), (9, 3, 1)]
            .map(|(first_index, index_count, material_slot)| MeshSection {
                first_index,
                index_count,
                material_slot,
            })
            .to_vec();
        let drawn: Vec<_> = skinned_draw(&mesh)
            .sections
            .iter()
            .map(|s| (s.first_index, s.index_count, s.material_slot))
            .collect();
        assert_eq!(drawn, [(0, 3, 2), (3, 6, 0), (9, 3, 1)]);
    }

    /// Every section of a skinned mesh draws with its own slot's material: a
    /// row a slot, since the scene join skips a section whose slot has none.
    #[test]
    fn each_material_slot_of_a_skinned_mesh_has_the_material_the_asset_names() {
        use crate::mesh_materials::{MeshMaterialInstances, MeshMaterialRows, skinned_sources};
        use pulsar_scenedb::World;

        let slot = |material: Option<&str>| skeletal_assets::skmesh::MaterialSlot {
            id: 0,
            name: String::new(),
            material_id: None,
            material: material.map(str::to_string),
        };
        let slots = [
            slot(Some("materials/hull.mat")),
            slot(None),
            slot(Some("materials/gear.mat")),
        ];
        let sources = skinned_sources(&slots, |_| None);
        let assets: Vec<_> = sources.iter().map(|source| source.asset.as_str()).collect();
        assert_eq!(assets, ["materials/hull.mat", "", "materials/gear.mat"]);

        // An id wins over the path beside it: the file may have moved.
        let mut moved = slot(Some("materials/hull.mat"));
        moved.material_id = Some(Default::default());
        let found = skinned_sources(&[moved], |_| Some("elsewhere/hull.mat".into()));
        assert_eq!(found[0].asset, "elsewhere/hull.mat");

        let mut world = World::new();
        let mut instances = MeshMaterialInstances::default();
        let entity = world.spawn();
        world.insert(entity, SkeletalMeshComponent::default());
        instances.step(&mut world);
        let rows = |world: &World| world.get::<MeshMaterialRows>(entity).unwrap().rows.clone();
        assert_eq!(
            rows(&world).len(),
            1,
            "the default until the mesh has loaded"
        );
        world
            .get_mut::<SkeletalMeshComponent>(entity)
            .unwrap()
            .slot_materials = sources.into();
        instances.step(&mut world);
        let held = rows(&world);
        assert_eq!(held.len(), 3);
        assert!(held[0] != held[1] && held[1] != held[2] && held[0] != held[2]);
        // A new pose alone changes none of them.
        world
            .get_mut::<SkeletalMeshComponent>(entity)
            .unwrap()
            .show_pose(Arc::from(Vec::<String>::new()), Vec::new());
        instances.step(&mut world);
        assert_eq!(rows(&world), held);
    }
}
