//! What of an imported model a level places: its lamps, for the plugin that
//! makes lights of them, and the components that show its meshes.

use std::path::Path;

use asset_import::Imported;
use asset_import::db::relative_key;
use helio_asset_compat::ConvertedScene;
use helio_light_api::LightType;
use plugin_editor_api::{ModelComponent, SourceLamp, SourceLampKind};
use serde_json::json;

use super::{instances, rig};
use crate::mesh_cache;

/// The lamps of `scene`, where they stand in it.
pub(super) fn lamps(scene: &ConvertedScene) -> Vec<SourceLamp> {
    scene
        .lights
        .iter()
        .zip(&scene.light_sources)
        .map(|(row, source)| {
            let [x, y, z, outer] = row.direction_outer;
            let direction = glam::Vec3::new(x, y, z);
            let half_angle = |cosine: f32| cosine.clamp(-1.0, 1.0).acos();
            let is = |kind: LightType| row.light_type == kind as u32;
            let kind = if is(LightType::Directional) {
                SourceLampKind::Directional
            } else if is(LightType::Spot) {
                SourceLampKind::Spot {
                    inner: half_angle(row.inner_angle),
                    outer: half_angle(outer),
                }
            } else if is(LightType::Area) {
                SourceLampKind::Area {
                    width: row.shape[2],
                    height: row.shape[3],
                }
            } else {
                SourceLampKind::Point
            };
            // A node scaled unevenly can lean its width out of its plane. Only
            // an area light's row has a width at all.
            let width = glam::Vec4::from_array(row.tangent).truncate();
            let across = (width - direction * width.dot(direction))
                .try_normalize()
                .unwrap_or_else(|| direction.any_orthonormal_vector());
            let [red, green, blue, intensity] = row.color_intensity;
            let [px, py, pz, _] = row.position_range;
            SourceLamp {
                key: source.key.clone(),
                kind,
                color: [red, green, blue],
                intensity,
                range: source.range,
                position: [px, py, pz],
                direction: direction.to_array(),
                across: across.to_array(),
            }
        })
        .collect()
}

/// The components that show `imported` as its source does, all at the model's
/// origin. `skins` are the source skins of its rigs: the record also keeps
/// skeletal meshes of skins the source has no more. None for a source that
/// became a list of instances, which nothing places yet.
pub(super) fn meshes(
    imported: &Imported,
    skins: &[Option<usize>],
    project_root: &Path,
) -> Vec<ModelComponent> {
    if imported
        .outputs
        .iter()
        .any(|output| output.kind == instances::OUTPUT_KIND)
    {
        return Vec::new();
    }
    let skeletal = imported
        .outputs
        .iter()
        .filter(|output| output.kind == rig::KIND_SKMESH && skins.contains(&output.source_skin))
        .filter_map(|output| {
            Some(ModelComponent {
                key: output.id.clone()?,
                class_name: "SkeletalMeshComponent".to_owned(),
                data: json!({ "mesh": output.id }),
                place: None,
            })
        });
    let whole = imported.parts.is_empty().then_some(&imported.asset);
    let parts = imported.parts.iter().map(|part| &part.asset);
    let fixed = whole
        .into_iter()
        .chain(parts)
        .filter(|path| path.extension().is_some_and(|ext| ext == "mesh"))
        .map(|path| {
            let settings = mesh_cache::read_asset_settings(path);
            ModelComponent {
                // The one mesh of a source keeps its key when it is moved.
                key: match whole {
                    Some(_) => "mesh".to_owned(),
                    None => path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                },
                class_name: "StaticMeshComponent".to_owned(),
                data: json!({
                    "mesh_asset": relative_key(project_root, path),
                    "virtual_geometry": settings.virtual_geometry,
                    "impostor": settings.impostor,
                }),
                place: None,
            }
        });
    skeletal.chain(fixed).collect()
}
