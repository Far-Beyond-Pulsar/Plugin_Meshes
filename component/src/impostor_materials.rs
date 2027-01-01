//! The materials a mesh in a scene is drawn with, as an impostor atlas is
//! made of them: what they are made of (the atlas's identity), whether they
//! changed, and what a bake traces.

use std::hash::{Hash, Hasher};

use helio_mats::asset::MaterialInputs;
use helio_mats::instance::MaterialInstanceComponent;
#[cfg(feature = "prepare")]
use helio_mats::instance::{resolved_key, resolved_row, row_of};
#[cfg(feature = "prepare")]
use helio_mats::{MaterialProgram, MaterialPrograms};
#[cfg(feature = "prepare")]
use helio_pass_impostor::BakeSlot;
#[cfg(feature = "prepare")]
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::{Entity, World};

use crate::components::StaticMeshMaterialSlot;
use crate::mesh_materials::{MeshMaterials, slot_source};

/// The material instances of `entity`'s slots.
fn instances(
    world: &World,
    entity: Entity,
) -> impl Iterator<Item = Option<&MaterialInstanceComponent>> {
    world
        .get::<MeshMaterials>(entity)
        .into_iter()
        .flat_map(|held| &held.0)
        .map(move |&instance| world.get::<MaterialInstanceComponent>(instance))
}

/// The material assets `entity`'s slots name.
#[cfg(feature = "prepare")]
pub(crate) fn sources(world: &World, entity: Entity) -> Vec<String> {
    instances(world, entity)
        .flatten()
        .map(MaterialInstanceComponent::source)
        .filter(|source| !source.asset_id().is_zero())
        .map(|source| source.asset.clone())
        .collect()
}

/// What the materials `entity`'s slots name are made of, or which has not
/// loaded. A slot with a surface of its own names none.
pub(crate) fn inputs(world: &World, entity: Entity) -> Result<Vec<MaterialInputs>, String> {
    if world
        .get::<MeshMaterials>(entity)
        .is_none_or(|held| held.0.is_empty())
    {
        return Err("the mesh has no material instances".into());
    }
    instances(world, entity)
        .filter_map(|instance| {
            let Some(instance) = instance else {
                return Some(Err("a material instance is missing".into()));
            };
            let source = instance.source();
            if source.asset_id().is_zero() {
                return None;
            }
            Some(match instance.bound() {
                Some(material) => Ok(material.inputs()),
                None => Err(format!("the material '{}' did not load", source.asset)),
            })
        })
        .collect()
}

/// What the materials the `slots` of a mesh outside any world name are made of: each is
/// loaded now, on the caller's thread (a worker), with the materials plugin's loader. The
/// same answer [`inputs`] gives for a mesh object with these slots.
pub(crate) fn slot_inputs(slots: &[StaticMeshMaterialSlot]) -> Result<Vec<MaterialInputs>, String> {
    use helio_mats::asset::{MATERIAL_ASSET_KIND, MaterialPayload};
    slots
        .iter()
        .filter_map(|slot| {
            let source = slot_source(slot);
            // A slot with a surface of its own names none.
            if source.asset_id().is_zero() {
                return None;
            }
            Some(
                helio_component::asset_component::load_asset_now(
                    MATERIAL_ASSET_KIND,
                    &source.asset,
                )
                .and_then(|payload| {
                    payload
                        .downcast::<MaterialPayload>()
                        .map(|material| material.0.inputs())
                        .map_err(|_| format!("'{}' is not a material", source.asset))
                })
                .map_err(|error| format!("the material '{}' did not load: {error}", source.asset)),
            )
        })
        .collect()
}

/// Which material contents are bound to `entity`'s slots: moves when one
/// loads, changes or is replaced. Only compared within a run.
pub(crate) fn signature(world: &World, entity: Entity) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    for instance in instances(world, entity) {
        instance
            .and_then(MaterialInstanceComponent::bound_version)
            .hash(&mut hasher);
    }
    hasher.finish()
}

/// Why no atlas can stand for a mesh of these materials, if none can: a
/// bake is of opaque surfaces.
pub(crate) fn refusal(materials: &[MaterialInputs]) -> Option<String> {
    materials
        .iter()
        .any(|material| material.translucent)
        .then(|| {
            "a material is translucent, and impostors are baked for opaque surfaces only".to_owned()
        })
}

/// The materials of `entity`'s slots as a bake traces them, and the programs
/// they name; or which is not there yet.
#[cfg(feature = "prepare")]
pub(crate) fn slots(
    world: &World,
    mirror: &GpuMirrorHandle,
    entity: Entity,
) -> Result<(Vec<BakeSlot>, MaterialPrograms), String> {
    let instances = world
        .get::<MeshMaterials>(entity)
        .filter(|held| !held.0.is_empty())
        .ok_or("the mesh has no material instances")?;
    let mut programs = MaterialPrograms::default();
    let slots = instances
        .0
        .iter()
        .map(|&instance| {
            let component = world
                .get::<MaterialInstanceComponent>(instance)
                .ok_or("a material instance is missing")?;
            let source = component.source();
            if !source.asset_id().is_zero() && component.bound().is_none() {
                return Err(format!("the material '{}' did not load", source.asset));
            }
            let (Some(row), Some(key)) = (
                resolved_row(mirror, instance),
                resolved_key(mirror, instance),
            ) else {
                return Err("a material has no row in video memory".to_owned());
            };
            let program = MaterialProgram {
                template: key.material_class,
                graph_hash: key.graph_hash,
            };
            Ok(slot(row_of(instance), row.flags, program, &mut programs))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((slots, programs))
}

/// The slot of the material in row `row` with `flags`, evaluated by `program`.
#[cfg(feature = "prepare")]
fn slot(
    row: u32,
    flags: u32,
    program: MaterialProgram,
    programs: &mut MaterialPrograms,
) -> BakeSlot {
    BakeSlot {
        row,
        program: programs.index(program),
        two_sided: flags & helio_mats::FLAG_DOUBLE_SIDED != 0,
        solid: flags & helio_mats::FLAG_ALPHA_TEST == 0 && program == MaterialProgram::TABLE,
    }
}

#[cfg(all(test, feature = "prepare"))]
mod tests {
    use super::*;

    #[test]
    fn a_translucent_material_is_refused_with_its_reason() {
        let opaque = MaterialInputs::default();
        assert_eq!(refusal(std::slice::from_ref(&opaque)), None);
        let glass = MaterialInputs {
            translucent: true,
            ..Default::default()
        };
        let reason = refusal(&[opaque, glass]).expect("refused");
        assert!(reason.contains("translucent"), "{reason}");
    }

    #[test]
    fn a_slot_is_solid_without_a_cut_out_or_a_graph() {
        let graph = MaterialProgram {
            template: 0,
            graph_hash: 7,
        };
        let mut programs = MaterialPrograms::default();
        let plain = slot(40, 0, MaterialProgram::TABLE, &mut programs);
        assert!(plain.solid && !plain.two_sided);
        let cut = slot(
            41,
            helio_mats::FLAG_ALPHA_TEST,
            MaterialProgram::TABLE,
            &mut programs,
        );
        assert!(!cut.solid);
        let drawn = slot(42, helio_mats::FLAG_DOUBLE_SIDED, graph, &mut programs);
        assert!(!drawn.solid && drawn.two_sided);
        assert_eq!((plain.program, drawn.program), (0, 1));
        assert_eq!(programs.programs(), [MaterialProgram::TABLE, graph]);
    }
}
