//! Baking a `SplineMeshComponent`: its source mesh is bent along the spline on the same object,
//! written as a mesh asset of the project and shown by the object's `StaticMeshComponent`. It
//! bakes when a property of the component is edited, and at a level save and at Play for a
//! spline that changed since. The curve is the splines plugin's (`splines_api`); without that
//! plugin the baked mesh stays as it is.

use std::path::{Path, PathBuf};

use engine_backend::scene::lock::SceneLockExt as _;
use engine_backend::scene::{SharedScene, reload_updated_asset};
use glam::Mat3;
use meshes_component::mesh_cache::{
    content_id_for_bytes, content_id_for_path, encode_asset, prime_content_id_cache,
};
use meshes_component::mesh_files::load_mesh_asset_upload;
use meshes_component::spline_mesh::{BendSettings, bend};
use meshes_component::{MeshAssetPath, SplineMeshComponent, StaticMeshComponent};
use pulsar_scene_model::SceneWorldExt as _;
use pulsar_scenedb::{Entity, World};
use splines_api::{ArcTable, Curve, SplineCurve};

/// The project folder the baked meshes go to: one file an object, replaced on a rebake.
const FOLDER: &str = "assets/spline_meshes";

/// A property of the component on `owner` was edited.
pub fn property_edited(world: &mut World, owner: Entity, instance: Entity) {
    if let Err(error) = rebake(world, owner, instance) {
        tracing::warn!("Spline mesh not baked: {error}");
    }
}

/// Before a level is saved: every spline mesh follows its curve.
pub fn before_save(scene: &SharedScene, _level: &Path) {
    rebake_all(scene);
}

/// Before Play, as before a save.
pub fn before_play(scene: &SharedScene) {
    rebake_all(scene);
}

fn rebake_all(scene: &SharedScene) {
    let mut scene = scene.write_traced();
    let world = &mut scene.world;
    let found: Vec<(Entity, Entity)> = world
        .query::<&SplineMeshComponent>()
        .filter_map(|(instance, _)| {
            let owner = pulsar_scene_model::attachments::owner_of(world, instance)?;
            Some((owner, instance))
        })
        .collect();
    for (owner, instance) in found {
        if let Err(error) = rebake(world, owner, instance) {
            tracing::warn!("Spline mesh not baked: {error}");
        }
    }
}

/// Bakes the mesh of `instance` and shows it on `owner`. A bake equal to the file on disk
/// writes nothing.
fn rebake(world: &mut World, owner: Entity, instance: Entity) -> Result<(), String> {
    let component = world
        .get::<SplineMeshComponent>(instance)
        .ok_or("the component is gone")?;
    let source = component.source.as_str().trim().to_string();
    if source.is_empty() {
        return Ok(());
    }
    let settings = BendSettings {
        forward: component.forward_axis,
        scale: component.scale,
        roll_start: component.roll_start,
        roll_end: component.roll_end,
    };
    let root = PathBuf::from(engine_state::get_project_path().ok_or("no project is open")?);
    let id = world
        .stable_id_of(owner)
        .ok_or("the object has no id")?
        .to_string();
    let file = format!("{FOLDER}/{}.mesh", file_name(&id));
    if source.replace('\\', "/") == file {
        return Err("the source is the baked mesh itself".into());
    }
    // In the object's own space: the baked mesh is drawn with the object's transform.
    let table = {
        let splines = SplineCurve::resolve().ok_or("the splines plugin is absent")?;
        let spline = splines.on(world, owner).ok_or("the object has no spline")?;
        let curve = Curve {
            points: splines.points.get(world, spline).ok_or("no points")?,
            algorithm: *splines.algorithm.get(world, spline).ok_or("no algorithm")?,
            closed: *splines.closed.get(world, spline).ok_or("no closed flag")?,
            tension: *splines.tension.get(world, spline).ok_or("no tension")?,
        };
        let resolution = *splines
            .resolution
            .get(world, spline)
            .ok_or("no resolution")?;
        ArcTable::new(&curve, resolution, Mat3::IDENTITY)
    };
    let source_file = helio_component::subsystems::resolve_asset_path(&root, &source);
    let upload = load_mesh_asset_upload(&source_file)
        .ok_or_else(|| format!("{source} could not be read"))?;
    let baked = bend(&upload, table.length(), settings, |distance| {
        table.at(distance)
    })?;

    let path = root.join(&file);
    let content = content_id_for_bytes(&baked.geometry);
    if content_id_for_path(&path) != Some(content) {
        let folder = root.join(FOLDER);
        engine_fs::virtual_fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        engine_fs::virtual_fs::write_file(&path, &encode_asset(&baked, content))
            .map_err(|e| e.to_string())?;
        prime_content_id_cache(&path, content);
        // Meshes showing the file load it again. Done on the world held here, not
        // announced on the asset bus, whose listeners lock this world.
        let event =
            pulsar_events::AssetUpdated::new(plugin_editor_api::AssetKind::Mesh).with_path(&path);
        reload_updated_asset(world, &event);
    }
    show(world, owner, &file)
}

/// Points the object's static mesh at `file`.
fn show(world: &mut World, owner: Entity, file: &str) -> Result<(), String> {
    let mesh = pulsar_scene_model::attachments::instances(world, owner)
        .iter()
        .copied()
        .find(|instance| world.get::<StaticMeshComponent>(*instance).is_some())
        .ok_or("the object has no StaticMeshComponent to show it")?;
    let shown = world
        .get::<StaticMeshComponent>(mesh)
        .is_some_and(|mesh| mesh.mesh_asset.as_str() == file);
    if shown {
        return Ok(());
    }
    pulsar_world_registry::set_world_component_property(
        "StaticMeshComponent",
        world,
        mesh,
        "mesh_asset",
        Box::new(MeshAssetPath::new(file)),
    )
    .map_err(|_| "the static mesh did not take the baked mesh".to_string())
}

/// `id` as a file name.
fn file_name(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::file_name;

    #[test]
    fn an_id_makes_a_file_name_inside_the_folder() {
        assert_eq!(file_name("ab-1_c"), "ab-1_c");
        assert_eq!(file_name("../x/y"), "___x_y");
    }
}
