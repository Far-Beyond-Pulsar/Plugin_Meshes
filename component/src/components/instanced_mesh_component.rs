//! Many placements of one mesh with no level object each: the component names
//! the mesh, its materials and a set of a `.meshinstances` file
//! (`helio_mesh_api::instance_sets`); `crate::instanced_mesh_host` loads the
//! set onto the GPU and `helio-pass-instance-sets` draws it. Description:
//! Pulsar-Native's `docs/public/docs/engine-dev/geometry/mesh-instance-sets.md`.

use super::{MeshAssetPath, StaticMeshMaterialSlots};
use engine_class_derive::{engine_class, world_component};

/// A mesh drawn at every placement of one set of an instance file.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
pub struct InstancedMeshComponent {
    /// The mesh that is placed.
    #[property]
    #[serde(default)]
    pub mesh_asset: MeshAssetPath,

    /// The materials of the mesh's slots; none: the mesh's own.
    #[property]
    #[serde(default)]
    pub material_slots: StaticMeshMaterialSlots,

    /// The `.meshinstances` file, relative to the project.
    #[property]
    #[serde(default)]
    pub instances: String,

    /// Which set of the file, 0 the first.
    #[property]
    #[serde(default)]
    pub set: u32,

    /// Draw the mesh's clusters. Off, or while they are not resident, the
    /// placements are drawn as ordinary geometry.
    #[property]
    #[serde(default = "yes")]
    pub virtual_geometry: bool,

    #[property]
    #[serde(default = "yes")]
    pub cast_shadows: bool,

    /// Decals paint every placement. Off: a decal whose box reaches one leaves it as it is, for a
    /// surface with a look of its own (moss, a plant, glass) among surfaces that take them.
    #[property]
    #[serde(default = "yes")]
    pub receives_decals: bool,

    /// Show the faces that point away from the camera and hide the ones that
    /// point at it, as a mirror does; a mirrored placement then shows its own.
    #[property]
    #[serde(default)]
    pub reverse_culling: bool,

    /// Metres from the camera where a placement starts to dissolve. At or past
    /// `draw_distance` there is no dissolve.
    #[property(min = 0.0, max = 100000.0, step = 1.0)]
    #[serde(default)]
    pub fade_start: f32,

    /// Metres from the camera past which a placement is not drawn, nor its
    /// shadow; 0: always drawn.
    #[property(min = 0.0, max = 100000.0, step = 1.0)]
    #[serde(default)]
    pub draw_distance: f32,
}

fn yes() -> bool {
    true
}

impl Default for InstancedMeshComponent {
    fn default() -> Self {
        Self {
            mesh_asset: MeshAssetPath::default(),
            material_slots: StaticMeshMaterialSlots::default(),
            instances: String::new(),
            set: 0,
            virtual_geometry: true,
            cast_shadows: true,
            receives_decals: true,
            reverse_culling: false,
            fade_start: 0.0,
            draw_distance: 0.0,
        }
    }
}

impl InstancedMeshComponent {
    /// Where its placements dissolve and end, in metres (0 and 0: nowhere).
    pub fn fade(&self) -> (f32, f32) {
        let end = if self.draw_distance > 0.0 {
            self.draw_distance
        } else {
            0.0
        };
        let start = if self.fade_start >= 0.0 {
            self.fade_start.min(end)
        } else {
            end
        };
        (start, end)
    }
}

#[world_component]
impl InstancedMeshComponent {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_names_only_what_it_changes() {
        let read: InstancedMeshComponent = serde_json::from_value(serde_json::json!({
            "mesh_asset": "rock.mesh", "instances": "level.meshinstances", "set": 3, "draw_distance": 200.0
        }))
        .unwrap();
        assert!(read.virtual_geometry && read.cast_shadows && read.receives_decals);
        assert_eq!((read.set, read.mesh_asset.as_str()), (3, "rock.mesh"));
    }

    #[test]
    fn a_fade_ends_where_the_set_does() {
        let of = |fade_start, draw_distance| {
            InstancedMeshComponent {
                fade_start,
                draw_distance,
                ..Default::default()
            }
            .fade()
        };
        assert_eq!(of(50.0, 100.0), (50.0, 100.0));
        assert_eq!(of(100.0, 100.0), (100.0, 100.0), "a hard cut");
        assert_eq!(of(300.0, 100.0), (100.0, 100.0));
        assert_eq!(of(50.0, 0.0), (0.0, 0.0), "never");
        assert_eq!(of(f32::NAN, f32::NAN), (0.0, 0.0));
    }
}
