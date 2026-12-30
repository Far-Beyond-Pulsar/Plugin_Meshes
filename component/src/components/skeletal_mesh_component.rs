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

#[cfg(feature = "gpu")]
mod draw_rows;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine_class_derive::{engine_class, register_scene_props_applier, world_component};
use helio_component::skinning::PoseCurves;
use helio_mesh_api::PackedVertex;
use pulsar_reflection::{
    AssetKind, AssetRef, ScenePropsProjector, SkeletalMeshAssetKind, SkeletonAssetKind,
};
use pulsar_scenedb::{AssetId, AssetPayload, AssetView};
use serde_json::Value;
use skeletal_assets::diagnostics::Diagnostic;
use std::collections::HashMap;

use crate::components::MeshGeometryKey;
use crate::mesh_cache::MeshSection;

/// The skinned mesh's class name: its records and the animator's lookup.
pub const SKELETAL_MESH_COMPONENT: &str = "SkeletalMeshComponent";
pub const SKELETAL_MESH_ASSET_KIND: &str = SkeletalMeshAssetKind::KIND;
pub const SKELETAL_SKIN_HANDLES_BUFFER: &str = "skeletal_skin_vertices::handles";

/// Per-vertex skin data: the meshes api owns the row (`SKIN_VERTICES`).
pub use helio_mesh_api::SkinVertex;

mod links;
mod morphs;
pub use links::relink_skeletal_meshes;
mod pose_holder;
pub use pose_holder::{drive_held_bones, held_pose, release_held_bones, set_animated_meshes};
mod bounds;
mod clusters;
#[cfg(feature = "gpu")]
pub(crate) use clusters::Clusters;
pub use skeletal_assets::skmesh::CLUSTERS_EXTENSION;
mod geometry;
#[cfg(feature = "gpu")]
pub(crate) use geometry::ask_for_levels;
#[cfg(all(test, feature = "gpu"))]
pub(crate) use geometry::tests::mesh as mesh_of_levels;
pub use geometry::{SkinnedLevels, choose_skinned_levels};
mod rest_pose;
mod seen;
#[cfg(feature = "gpu")]
pub(crate) use seen::now;
mod shared_pose;
pub use rest_pose::skeleton_file_changed;
pub use shared_pose::{
    SharedPalette, ShownShared, shared_palette, show_own_pose, show_own_poses, show_shared_pose,
    show_shared_poses,
};

#[derive(Clone)]
pub struct LoadedSkeletalMesh(
    pub Arc<skeletal_assets::skmesh::SkeletalMeshAsset>,
    Arc<rest_pose::RestPose>,
    Arc<bounds::SkinBounds>,
    Arc<[geometry::Level]>,
    Option<Arc<clusters::Clusters>>,
);

/// A skinned mesh placed in the scene. The authored link is a typed UUID;
/// loaded data and GPU-ready geometry are derived and never serialized.
#[engine_class(
    category = "Rendering",
    clone,
    debug,
    serialize,
    deserialize,
    scene_store
)]
pub struct SkeletalMeshComponent {
    #[property]
    pub mesh: Option<AssetRef<SkeletalMeshAssetKind>>,

    /// Decals paint this object. Off: a decal whose box reaches it leaves it as it is, for a
    /// surface with a look of its own (moss, a plant, glass) among surfaces that take them.
    #[property]
    #[serde(default = "yes")]
    pub receives_decals: bool,

    /// Draw this mesh through virtual geometry: clusters of it, each as fine as the screen can
    /// show, posed on the graphics card. It draws classically until its cluster data is
    /// prepared and resident, with a blended material, and whenever the project's virtual
    /// geometry mode is Off. What rays see of it follows the mesh's own levels of detail
    /// either way.
    #[property]
    #[serde(default)]
    pub virtual_geometry: bool,

    /// The resolved [`Self::mesh`]. SceneDB counts an `AssetId` field as a
    /// reference by itself, on both sides of every write: a field read, so a
    /// write looks nothing up ([`relink_skeletal_meshes`] follows the index).
    #[serde(skip)]
    pub mesh_asset_id: AssetId,
    /// The skeleton the mesh is bound to, read from the mesh header. The mesh
    /// is the only authority; the component never stores a skeleton ref.
    #[serde(skip)]
    pub mesh_skeleton: Option<AssetRef<SkeletonAssetKind>>,
    /// The file [`Self::mesh`] resolved to.
    #[serde(skip)]
    mesh_file: Option<ProjectFile>,
    /// The file [`Self::mesh_skeleton`] resolved to: what tells a changed
    /// skeleton file.
    #[serde(skip)]
    skeleton_file: Option<ProjectFile>,
    /// The loaded mesh's skeleton at rest.
    #[serde(skip)]
    rest_pose: Arc<rest_pose::RestPose>,
    /// What bounds the loaded mesh in any pose.
    #[serde(skip)]
    skin_bounds: Arc<bounds::SkinBounds>,
    /// The loaded mesh's levels of detail, and the one it shows.
    #[serde(skip)]
    levels: Arc<[geometry::Level]>,
    #[serde(skip)]
    level: usize,
    /// What virtual geometry would draw of the loaded mesh; `None` where it cannot.
    #[serde(skip)]
    clusters: Option<Arc<clusters::Clusters>>,
    /// What sets the weights of the mesh's morph targets, and the weights.
    #[serde(skip)]
    morphs: morphs::Morphs,
    /// How large its renderers last had it.
    #[serde(skip)]
    seen: seen::Seen,
    /// Which bone of [`Self::pose`] moves each joint, for the pose's bones.
    #[serde(skip)]
    joint_bones: Option<Arc<[Option<u32>]>>,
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
    /// ([`Self::slot_materials`]); empty until it has loaded, and where nothing
    /// draws.
    #[serde(skip)]
    slot_materials: Arc<[helio_mats::asset::MaterialSource]>,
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
    /// ray-traced scene read. Shared by every component that shows the mesh.
    #[gpu(buffer = "builtin_mesh_vertex", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub vertices: Arc<[PackedVertex]>,
    #[gpu(buffer = "builtin_mesh_index", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub indices: Arc<[u32]>,
    // `helio_mesh_api::SKIN_VERTICES` (an attribute takes no const;
    // `skin_buffers_are_the_mesh_api_keys` pins it).
    #[gpu(buffer = "skeletal_skin_vertices", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub skin_vertices: Arc<[SkinVertex]>,
    /// The vertices the mesh's morph targets move ([`morphs`]).
    // `helio_mesh_api::SKIN_MORPHS`, pinned like the skin vertices.
    #[gpu(buffer = "skeletal_morphs", mirror = Once, content_id = "geometry_key", shared)]
    #[serde(skip)]
    pub morph_words: Arc<[u32]>,
    /// The joint palette the pose gives: one matrix a joint, the joint's
    /// bone in the pose times its inverse bind. The skin cache uploads it, with
    /// those of every other mesh it poses, in the frame that shows it: a pose
    /// nobody sees goes nowhere, and showing one is a write to memory.
    #[serde(skip)]
    pub bone_palette: Vec<[[f32; 4]; 4]>,
    /// The palette of the pose shown before it, for motion vectors: the skin
    /// cache's pass blends both, so previous positions cost no read of the
    /// cache. Empty where the mesh did not move here from another pose.
    #[serde(skip)]
    pub previous_palette: Vec<[[f32; 4]; 4]>,
}

fn yes() -> bool {
    true
}

impl Default for SkeletalMeshComponent {
    fn default() -> Self {
        Self {
            receives_decals: true,
            virtual_geometry: false,
            mesh: Default::default(),
            mesh_asset_id: Default::default(),
            mesh_skeleton: Default::default(),
            mesh_file: Default::default(),
            skeleton_file: Default::default(),
            rest_pose: Default::default(),
            skin_bounds: Default::default(),
            levels: Default::default(),
            level: 0,
            clusters: None,
            morphs: Default::default(),
            seen: Default::default(),
            joint_bones: Default::default(),
            diagnostics: Default::default(),
            legacy_skeleton: Default::default(),
            loaded_mesh: Default::default(),
            slot_materials: Default::default(),
            pose_bones: Default::default(),
            pose: Default::default(),
            under_rig: Default::default(),
            bounds_local: Default::default(),
            mesh_sections: Default::default(),
            geometry_key: Default::default(),
            vertices: Default::default(),
            indices: Default::default(),
            skin_vertices: Default::default(),
            morph_words: Default::default(),
            bone_palette: Default::default(),
            previous_palette: Default::default(),
        }
    }
}

#[register_scene_props_applier]
impl ScenePropsProjector for SkeletalMeshComponent {
    const CLASS_NAME: &'static str = SKELETAL_MESH_COMPONENT;
    fn apply_scene_props(props: &mut HashMap<String, Value>, _component_data: Option<&Value>) {
        props.remove("mesh");
        props.remove("skeleton");
    }
}

/// The file an asset link resolved to.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ProjectFile {
    path: PathBuf,
    /// As levels name files: from the project's folder, the same on every
    /// machine.
    name: String,
}

/// A pose on a mesh ([`SkeletalMeshComponent::posed`]).
struct Posed {
    /// The bone of the pose that moves each joint.
    joint_bones: Arc<[Option<u32>]>,
    palette: Vec<[[f32; 4]; 4]>,
    /// Of each morph target, as [`SkeletalMeshComponent::morph_weights`].
    weights: Vec<f32>,
    /// Where it is, if it moved.
    bounds: Option<[f32; 4]>,
}

#[world_component(
    decode = decode_skeletal_mesh_component,
    property_written = skeletal_mesh_property_written
)]
impl SkeletalMeshComponent {}

impl SkeletalMeshComponent {
    /// The files its shape at rest is read from, as paths in the project: its
    /// mesh, and the skeleton that names. A link that leads to no file, or to
    /// two, is given as its id. No file has that name, so no version is found
    /// and no reach is stated.
    pub(crate) fn shape_files(&self) -> Vec<String> {
        fn named(file: &Option<ProjectFile>, id: &str) -> String {
            file.as_ref()
                .map_or(id, |file| file.name.as_str())
                .to_owned()
        }
        let mesh = self.mesh.as_ref();
        let mesh = mesh.map(|link| named(&self.mesh_file, link.as_str()));
        let skeleton = self.mesh_skeleton.as_ref();
        let skeleton = skeleton.map(|link| named(&self.skeleton_file, link.as_str()));
        mesh.into_iter().chain(skeleton).collect()
    }

    /// Where those files are, its mesh first, and again the id of a skeleton that
    /// leads to none: a mesh without a skeleton has another shape. `None` without
    /// a mesh file.
    pub(crate) fn shape_paths(&self) -> Option<Vec<&Path>> {
        let mesh = self.mesh_file.as_ref()?.path.as_path();
        let skeleton = self.mesh_skeleton.as_ref().map(|link| {
            let file = self.skeleton_file.as_ref();
            file.map_or(Path::new(link.as_str()), |file| file.path.as_path())
        });
        Some(std::iter::once(mesh).chain(skeleton).collect())
    }

    /// How far the mesh in its file goes from its object's origin at rest, in
    /// the object's units. `None` where there is none to show, for a file that by
    /// now names another skeleton than [`Self::shape_files`] does, and for one
    /// whose skeleton's file cannot be read: that may scale it.
    pub(crate) fn rest_radius(&self) -> Option<f32> {
        let file = self.mesh_file.as_ref()?;
        let bytes = engine_fs::virtual_fs::read_file(&file.path).ok()?;
        let mesh = skeletal_assets::skmesh::SkeletalMeshAsset::decode(&bytes).ok()?;
        if mesh.skeleton.as_ref().map(|id| id.to_ref()) != self.mesh_skeleton {
            return None;
        }
        let rest = match &self.skeleton_file {
            Some(file) => rest_pose::RestPose::read(&file.path)?,
            None => Default::default(),
        };
        let mut shown = Self {
            rest_pose: Arc::new(rest),
            skin_bounds: Arc::new(bounds::SkinBounds::new(&mesh)),
            loaded_mesh: Some(Arc::new(mesh)),
            ..Default::default()
        };
        shown.show_pose(Arc::from([]), Vec::new());
        let [x, y, z, radius] = shown.skin_bounds.posed(&shown.bone_palette, &[])?;
        Some(glam::Vec3::new(x, y, z).length() + radius)
    }

    /// Rebuild all resolved SceneDB references after a decode or authored edit.
    pub fn attach_assets(&mut self) {
        register_skeletal_mesh_assets();
        self.mesh_file = self.mesh.as_ref().and_then(file_for_ref);
        let mesh = self.mesh_file.as_ref().map(|file| file.path.as_path());
        self.mesh_asset_id = mesh.map_or(AssetId::ZERO, asset_id_of_file);
        self.mesh_skeleton = mesh.and_then(mesh_skeleton_ref);
        self.skeleton_file = self.mesh_skeleton.as_ref().and_then(file_for_ref);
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

    /// A number for [`Self::binding`], without making it.
    pub fn bound(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        // Every animator asks in every phase.
        let mut hash = rustc_hash::FxHasher::default();
        self.mesh.as_ref().map(|m| m.as_str()).hash(&mut hash);
        let skeleton = self.mesh_skeleton.as_ref();
        skeleton.map(|s| s.as_str()).hash(&mut hash);
        hash.finish()
    }

    /// A renderer has it `span` of its view's height large, or would were it
    /// `in_view`. Whether that asks for another level of detail than it shows.
    pub fn drawn_as(&self, span: f32, in_view: bool) -> bool {
        self.seen.note(span, in_view);
        self.level_due().is_some()
    }

    /// As if no renderer had drawn it yet.
    #[cfg(test)]
    pub(crate) fn seen_forgotten(&self) {
        self.seen.forget();
    }

    /// How much of the view's height its renderers last had it span, less for
    /// one out of view. `None` before it was drawn.
    pub fn span(&self) -> Option<f32> {
        self.seen.attention()
    }

    /// What each material slot of the mesh draws: the material the mesh asset
    /// assigns it, or the default surface.
    #[cfg(feature = "gpu")]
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
    /// skeleton's rest pose. The curves shown stay.
    pub fn show_pose(&mut self, bones: Arc<[String]>, pose: Vec<[[f32; 4]; 4]>) {
        self.show_pose_with(bones, pose, self.morphs.curves.clone());
    }

    /// [`Self::show_pose`] with the pose's `curves`, which weigh the morph
    /// targets they are named like.
    pub fn show_pose_with(
        &mut self,
        bones: Arc<[String]>,
        pose: Vec<[[f32; 4]; 4]>,
        curves: PoseCurves,
    ) {
        let posed = self.posed(&bones, &pose, &curves);
        self.place(bones, pose, curves, posed);
    }

    /// What showing `pose` (`bones` naming each) makes of the mesh; `None`
    /// while it has not loaded.
    fn posed(
        &self,
        bones: &Arc<[String]>,
        pose: &[[[f32; 4]; 4]],
        curves: &PoseCurves,
    ) -> Option<Posed> {
        self.loaded_mesh.as_ref()?;
        let known = self.joint_bones.as_ref();
        let joint_bones = known
            .filter(|_| Arc::ptr_eq(&self.pose_bones, bones))
            .map_or_else(|| self.joint_bones(bones), Arc::clone);
        let palette = self.palette_of(&joint_bones, pose);
        let weights = self.weights_with(curves);
        Some(Posed {
            bounds: self.moved_bounds(&palette, &weights),
            joint_bones,
            palette,
            weights,
        })
    }

    /// Show `pose`, `posed` being what [`Self::posed`] made of it.
    fn place(
        &mut self,
        bones: Arc<[String]>,
        pose: Vec<[[f32; 4]; 4]>,
        curves: PoseCurves,
        posed: Option<Posed>,
    ) {
        self.morphs.curves = curves;
        self.pose_bones = bones;
        self.pose = pose;
        self.joint_bones = None;
        if let Some(posed) = posed {
            self.joint_bones = Some(posed.joint_bones);
            self.morphs.weights = posed.weights;
            self.place_palette(posed.palette, posed.bounds);
        } else {
            self.bone_palette.clear();
            self.previous_palette.clear();
            self.morphs.weights.clear();
        }
    }

    fn refresh_palette(&mut self) {
        let pose = std::mem::take(&mut self.pose);
        self.show_pose(self.pose_bones.clone(), pose);
    }

    /// Which of `bones` moves each joint of the loaded mesh; `None` for one
    /// that is not among them.
    fn joint_bones(&self, bones: &[String]) -> Arc<[Option<u32>]> {
        let at: HashMap<&str, u32> = bones.iter().map(String::as_str).zip(0..).collect();
        let joints = self.loaded_mesh.iter().flat_map(|mesh| &mesh.joints);
        joints
            .map(|joint| at.get(joint.bone.as_str()).copied())
            .collect()
    }

    /// The joint palette of `pose`: each joint's bone (`bones`, by joint) in
    /// it times the joint's inverse bind matrix. A joint whose bone the pose
    /// does not have is at the skeleton's rest pose.
    fn palette_of(&self, bones: &[Option<u32>], pose: &[[[f32; 4]; 4]]) -> Vec<[[f32; 4]; 4]> {
        let joints = self.loaded_mesh.iter().flat_map(|mesh| &mesh.joints);
        joints
            .zip(bones)
            .map(|(joint, bone)| {
                let m = match bone.and_then(|bone| pose.get(bone as usize)) {
                    Some(m) => {
                        glam::Mat4::from_cols_array_2d(m)
                            * glam::Mat4::from_cols_array(&joint.inverse_bind)
                    }
                    None => glam::Mat4::from_cols_array(
                        &skeletal_assets::skinning::joint_matrix(joint, &self.rest_pose.bones).0,
                    ),
                };
                m.to_cols_array_2d()
            })
            .collect()
    }

    /// Show `current` (one matrix a joint) after whatever palette was shown
    /// before it (none, or another joint count: no motion). A changed palette
    /// moves [`Self::bounds_local`] with it.
    pub fn set_palette(&mut self, current: Vec<[[f32; 4]; 4]>) {
        let bounds = self.moved_bounds(&current, &self.morphs.weights);
        self.place_palette(current, bounds);
    }

    /// Where `palette` and the morph targets' `weights` put the mesh, if they
    /// are not the ones shown now.
    fn moved_bounds(&self, palette: &[[[f32; 4]; 4]], weights: &[f32]) -> Option<[f32; 4]> {
        let changed = palette != self.bone_palette || weights != self.morphs.weights;
        let bounds = changed.then(|| self.skin_bounds.posed(palette, weights));
        bounds.flatten()
    }

    fn place_palette(&mut self, current: Vec<[[f32; 4]; 4]>, bounds: Option<[f32; 4]>) {
        if let Some(bounds) = bounds {
            self.bounds_local = bounds;
        }
        self.previous_palette = std::mem::replace(&mut self.bone_palette, current);
        if self.previous_palette.len() != self.bone_palette.len() {
            self.previous_palette.clear();
        }
    }

    fn clear_mesh(&mut self) {
        self.vertices = Arc::default();
        self.indices = Arc::default();
        self.skin_vertices = Arc::default();
        self.morph_words = Arc::default();
        self.morphs.weights.clear();
        self.levels = Arc::default();
        self.level = 0;
        self.clusters = None;
        self.joint_bones = None;
        self.bone_palette.clear();
        self.previous_palette.clear();
        self.mesh_sections.clear();
        self.slot_materials = Default::default();
        self.rest_pose = Default::default();
        self.skin_bounds = Default::default();
        self.bounds_local = [0.0, 0.0, 0.0, 0.5];
        self.geometry_key = MeshGeometryKey::NONE;
    }

    /// Show `levels` of detail of a mesh, the finest first.
    fn load_mesh(&mut self, levels: Arc<[geometry::Level]>) {
        self.clear_mesh();
        self.levels = levels;
        self.show_level(0);
        self.bounds_local = bounding_sphere(self.vertices.iter().map(|v| v.position));
    }

    /// `asset` as if it had loaded, to be drawn as clusters.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn hold(&mut self, asset: &skeletal_assets::skmesh::SkeletalMeshAsset) {
        self.load_mesh(geometry::levels(asset).into());
        self.clusters = clusters::Clusters::of(asset, &Default::default(), "hero.skmesh");
        self.loaded_mesh = Some(Arc::new(asset.clone()));
        self.virtual_geometry = true;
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

/// The skeleton the mesh in the file at `path` is bound to, read from its
/// header only.
fn mesh_skeleton_ref(path: &Path) -> Option<AssetRef<SkeletonAssetKind>> {
    engine_fs::read_ahead::remembered("skmesh.skeleton", path, || {
        match skeletal_assets::skmesh::SkeletalMeshAsset::peek_header_at(path) {
            Ok((_, skeleton)) => Some(skeleton.map(|s| s.to_ref())),
            Err(error) => {
                tracing::warn!(%error, path = %path.display(), "could not read the skeletal mesh header");
                None
            }
        }
    })
    .flatten()
}

/// [`file_for_ref`], where it is.
fn path_for_ref<K: AssetKind>(reference: &AssetRef<K>) -> Option<PathBuf> {
    Some(file_for_ref(reference)?.path)
}

/// The project file a typed reference resolves to, through the file index.
fn file_for_ref<K: AssetKind>(reference: &AssetRef<K>) -> Option<ProjectFile> {
    let root = PathBuf::from(engine_state::get_project_path()?);
    let path = engine_fs::asset_file_for_id(&root, K::KIND, reference.as_str())?;
    let name = engine_fs::asset_path_for_id(&root, K::KIND, reference.as_str())?;
    let name = name.strip_prefix(&root).unwrap_or(&name);
    let name = name.to_string_lossy().replace('\\', "/");
    Some(ProjectFile { path, name })
}

/// Ask what attaching the skinned mesh saved as `data` asks about its files
/// (`AssetReadAheadRegistration`).
pub(crate) fn read_skeletal_mesh_ahead(data: &Value) {
    let mesh = data.get("mesh").and_then(Value::as_str);
    let mesh = mesh.and_then(AssetRef::<SkeletalMeshAssetKind>::parse);
    let mesh = mesh.as_ref().and_then(path_for_ref);
    let skeleton = mesh.as_deref().and_then(mesh_skeleton_ref);
    skeleton.as_ref().and_then(path_for_ref);
}

/// The asset of the skinned mesh in the file at `path`.
fn asset_id_of_file(path: &Path) -> AssetId {
    AssetId::declare(SKELETAL_MESH_ASSET_KIND, &path.to_string_lossy())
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
    let levels = geometry::levels(&mesh);
    // Only what draws needs it.
    let clusters = if cfg!(feature = "gpu") {
        clusters::Clusters::of(&mesh, &rest, source)
    } else {
        None
    };
    Ok(Arc::new(LoadedSkeletalMesh(
        Arc::new(mesh),
        Arc::new(rest),
        Arc::new(bounds),
        levels.into(),
        clusters,
    )))
}

fn bind_skeletal_mesh(component: &mut SkeletalMeshComponent, view: &AssetView) {
    if view.id != component.mesh_asset_id {
        return;
    }
    if let Some(loaded) = view.payload::<LoadedSkeletalMesh>() {
        component.load_mesh(loaded.3.clone());
        component.rest_pose = loaded.1.clone();
        component.skin_bounds = loaded.2.clone();
        component.clusters = loaded.4.clone();
        #[cfg(feature = "gpu")]
        {
            component.slot_materials =
                crate::mesh_materials::skinned_sources(&loaded.0.material_slots, path_for_ref)
                    .into();
        }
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

/// The skinned mesh `placed` is.
#[cfg(feature = "prepare")]
pub(crate) fn placed_skeletal_mesh(
    placed: &asset_preparation::Placed,
) -> Result<SkeletalMeshComponent, String> {
    decode_skeletal_mesh_component(&placed.data)
}

fn skeletal_mesh_property_written(component: &mut SkeletalMeshComponent, property: Option<&str>) {
    if matches!(property, None | Some("mesh")) {
        component.attach_assets();
    }
    component.refresh_diagnostics();
}

#[cfg(test)]
mod authority_tests {
    use super::*;

    /// The skin buffers' `#[gpu(buffer = ...)]` attributes (which take no
    /// const) name the meshes api's keys.
    #[cfg(feature = "gpu")]
    #[test]
    fn skin_buffers_are_the_mesh_api_keys() {
        assert_eq!(
            helio_mesh_api::SKELETAL_SKIN_VERTICES,
            "skeletal_skin_vertices"
        );
        assert_eq!(helio_mesh_api::SKELETAL_MORPHS, "skeletal_morphs");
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

    /// A crowd of one character holds its rest geometry once, not once each.
    #[test]
    fn instances_of_one_mesh_share_its_rest_geometry() {
        let mut asset = skeletal_assets::skmesh::SkeletalMeshAsset::new(None);
        let vertex = skeletal_assets::skmesh::SkinnedVertex::default();
        let mut lod = skeletal_assets::skmesh::MeshLod::default();
        lod.vertices = vec![vertex; 3];
        lod.indices = vec![0, 1, 2];
        asset.lods = vec![lod];
        let levels: Arc<[geometry::Level]> = geometry::levels(&asset).into();
        let [a, b] = [(); 2].map(|()| {
            let mut mesh = SkeletalMeshComponent::default();
            mesh.load_mesh(levels.clone());
            mesh
        });
        assert_eq!((a.vertices.len(), a.indices.len()), (3, 3));
        assert!(Arc::ptr_eq(&a.vertices, &b.vertices));
        assert!(Arc::ptr_eq(&a.indices, &b.indices));
        assert!(Arc::ptr_eq(&a.skin_vertices, &b.skin_vertices));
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
            mesh.previous_palette,
            [identity, identity],
            "beside the previous pose's"
        );
    }
}
