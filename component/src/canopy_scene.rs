//! Coarse volumes in the ray-traced scene (`helio_mesh_api::CanopyVolumes`): a forest's canopy as one
//! box a cell, traced as a thin tinted sheet so global illumination's rays and the sun's are
//! attenuated by what a plant stops, without an entity or a TLAS instance a plant.
//!
//! The volumes are not entities. They hold the last slots of the TLAS, after every mesh: before a
//! mesh joins or leaves the TLAS the tail is taken off ([`CanopyTail::detach`]), and it is put back
//! when the set of volumes, the frame's origin or the density changed, or after a mesh moved the
//! tail ([`CanopyTail::attach`]). So the meshes' slot bookkeeping (`ray_scene.rs`) never sees them:
//! a canopy slot's entity is [`Entity::DANGLING`], which no entry has.
//!
//! A volume is one shared unit box (`BOX_VERTICES` / `BOX_INDICES`, in the proxy pool's layout,
//! published as `RAY_PROXY_VERTICES` / `RAY_PROXY_INDICES` while any volume is held) with a
//! [`RayInstance`] row flagged proxy and two-sided. Its transmission is what a ray keeps crossing one
//! face: a ray crossing the box (two faces) keeps `1 - density` of its light (less of red and blue,
//! leaves are green), never zero (zero is opaque). A hit is not shaded as a surface: rays pass the
//! sheet tinted, as they pass glass, so the volumes darken and tint what is under them but bounce no
//! light of their own.

use glam::DVec3;
use helio_core::TlasInstanceInput;
use helio_mesh_api::{
    CanopyVolume, RAY_INSTANCE_PROXY, RAY_INSTANCE_TWO_SIDED, RAY_INSTANCE_VOLUME, RayInstance,
};
use pulsar_scenedb::Entity;

use crate::ray_table::RayTable;

/// The unit box's corners (`-0.5..=0.5`) with a UV each, in the proxy pool's layout
/// (`helio_mesh_api::RAY_PROXY_VERTEX_BYTES`: a position, then a UV).
pub(crate) const BOX_VERTICES: [[f32; 5]; 8] = [
    [-0.5, -0.5, -0.5, 0.0, 0.0],
    [0.5, -0.5, -0.5, 1.0, 0.0],
    [0.5, 0.5, -0.5, 1.0, 1.0],
    [-0.5, 0.5, -0.5, 0.0, 1.0],
    [-0.5, -0.5, 0.5, 0.0, 0.0],
    [0.5, -0.5, 0.5, 1.0, 0.0],
    [0.5, 0.5, 0.5, 1.0, 1.0],
    [-0.5, 0.5, 0.5, 0.0, 1.0],
];

/// Twelve triangles, wound counter-clockwise seen from outside.
pub(crate) const BOX_INDICES: [u32; 36] = [
    0, 3, 2, 0, 2, 1, // -z
    4, 5, 6, 4, 6, 7, // +z
    0, 4, 7, 0, 7, 3, // -x
    1, 2, 6, 1, 6, 5, // +x
    0, 1, 5, 0, 5, 4, // -y
    3, 7, 6, 3, 6, 2, // +y
];

/// How much of each colour channel a leaf stops, against the density: leaves absorb red and blue
/// more than green.
const ABSORPTION: [f32; 3] = [1.0, 0.8, 1.0];
/// The least a face lets through: zero would make the sheet opaque. The sun enters one face (a fifth
/// of a dense canopy's light reaches its floor: 0.15 a face is the least it keeps), other rays two.
const LEAST_TRANSMISSION: f32 = 0.15;

/// What one face of a volume of `density` (times the setting's `scale`) lets through, linear RGB.
pub(crate) fn transmission_of(density: f32, scale: f32) -> [f32; 3] {
    let density = (density * scale).clamp(0.0, 1.0);
    ABSORPTION.map(|absorbs| {
        (1.0 - density * absorbs)
            .max(0.0)
            .sqrt()
            .max(LEAST_TRANSMISSION)
    })
}

/// The surface row of a volume: a proxy sheet, both faces its outside, no material of its own (row 0,
/// the table-driven program: the sheet is passed, not shaded).
pub(crate) fn volume_row(density: f32, scale: f32) -> RayInstance {
    RayInstance {
        first_index: 0,
        base_vertex: 0,
        flags: RAY_INSTANCE_PROXY | RAY_INSTANCE_TWO_SIDED | RAY_INSTANCE_VOLUME,
        material: 0,
        transmission: transmission_of(density, scale),
        instance: 0,
        skinned_vertex: 0,
        program: 0,
        emitter: 0,
        copy_error: 0.0,
    }
}

/// What the tail was last made from; the same again is a tail that needs nothing.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TailKey {
    pub(crate) volumes: Vec<CanopyVolume>,
    pub(crate) origin: DVec3,
    pub(crate) scale: f32,
}

/// The volumes at the end of the TLAS's slots.
#[derive(Default)]
pub(crate) struct CanopyTail {
    /// Slots held, from the end of `slots`; each one's first row in the surface table.
    rows: Vec<u32>,
    /// What they were made from.
    made_from: Option<TailKey>,
}

impl CanopyTail {
    /// Slots the tail holds.
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the tail is what `wanted` asks for.
    pub(crate) fn is(&self, wanted: &TailKey) -> bool {
        self.made_from.as_ref() == Some(wanted)
    }

    /// Takes the tail off the ends of `slots`, `instances` and `masks` and out of `table`. Nothing
    /// when there is none. The last slot goes first, so no other instance's slot changes.
    pub(crate) fn detach(
        &mut self,
        slots: &mut Vec<Entity>,
        instances: &mut Vec<TlasInstanceInput>,
        masks: &mut Vec<u8>,
        table: &mut RayTable,
        moved_slots: &mut Vec<usize>,
    ) -> bool {
        let held = self.rows.len();
        if held == 0 {
            self.made_from = None;
            return false;
        }
        let base = slots.len() - held;
        for (k, first) in self
            .rows
            .drain(..)
            .enumerate()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            table.remove(base + k, first, 1, 0);
        }
        slots.truncate(base);
        instances.truncate(base);
        masks.truncate(base);
        moved_slots.retain(|&slot| slot < base);
        self.made_from = None;
        true
    }

    /// Puts the volumes of `wanted` on the ends of the lists, each a slot of the box BLAS `geometry`
    /// (a mask of `mask`), their transforms relative to the frame's origin. The tail must be
    /// detached.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach(
        &mut self,
        wanted: TailKey,
        geometry: u64,
        mask: u8,
        slots: &mut Vec<Entity>,
        instances: &mut Vec<TlasInstanceInput>,
        masks: &mut Vec<u8>,
        table: &mut RayTable,
        moved_slots: &mut Vec<usize>,
    ) {
        debug_assert!(self.rows.is_empty(), "attach on an attached tail");
        let origin = [wanted.origin.x, wanted.origin.y, wanted.origin.z];
        for volume in &wanted.volumes {
            let slot = slots.len();
            let first = table.add(&[volume_row(volume.density, wanted.scale)], 0);
            self.rows.push(first);
            slots.push(Entity::DANGLING);
            instances.push(TlasInstanceInput {
                geometry_id: geometry,
                transform: volume.transform(origin),
                custom_data: first,
            });
            masks.push(mask);
            moved_slots.push(slot);
        }
        self.made_from = Some(wanted);
    }
}

/// The mask of a volume's slot: group 0 (the world's space is always group 0) and static.
pub(crate) const VOLUME_MASK: u8 = helio_mesh_api::ray_instance_mask(0, false);

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(x: f64, density: f32) -> CanopyVolume {
        CanopyVolume {
            center: [x, 10.0, 0.0],
            half_extents: [5.0, 4.0, 5.0],
            density,
            crowns: density,
        }
    }

    fn key(volumes: Vec<CanopyVolume>, origin: DVec3) -> TailKey {
        TailKey {
            volumes,
            origin,
            scale: 1.0,
        }
    }

    /// Three meshes' slots (their rows added as the scene does) and a tail after them.
    struct Lists {
        slots: Vec<Entity>,
        instances: Vec<TlasInstanceInput>,
        masks: Vec<u8>,
        table: RayTable,
        moved: Vec<usize>,
    }

    fn with_meshes(count: usize) -> Lists {
        let mut lists = Lists {
            slots: Vec::new(),
            instances: Vec::new(),
            masks: Vec::new(),
            table: RayTable::default(),
            moved: Vec::new(),
        };
        for n in 0..count {
            let first = lists
                .table
                .add(&[RayInstance::default(), RayInstance::default()], 0);
            lists.slots.push(Entity::DANGLING);
            lists.instances.push(TlasInstanceInput {
                geometry_id: n as u64,
                transform: [0.0; 12],
                custom_data: first,
            });
            lists.masks.push(1);
        }
        lists
    }

    fn attach(tail: &mut CanopyTail, lists: &mut Lists, wanted: TailKey) {
        tail.attach(
            wanted,
            99,
            VOLUME_MASK,
            &mut lists.slots,
            &mut lists.instances,
            &mut lists.masks,
            &mut lists.table,
            &mut lists.moved,
        );
    }

    fn detach(tail: &mut CanopyTail, lists: &mut Lists) -> bool {
        tail.detach(
            &mut lists.slots,
            &mut lists.instances,
            &mut lists.masks,
            &mut lists.table,
            &mut lists.moved,
        )
    }

    #[test]
    fn the_box_is_closed_and_wound_outward() {
        assert_eq!(BOX_INDICES.len(), 36);
        let position = |i: u32| {
            let v = BOX_VERTICES[i as usize];
            glam::Vec3::new(v[0], v[1], v[2])
        };
        let mut edges = std::collections::HashMap::new();
        for triangle in BOX_INDICES.chunks(3) {
            let (a, b, c) = (
                position(triangle[0]),
                position(triangle[1]),
                position(triangle[2]),
            );
            let normal = (b - a).cross(c - a);
            let centre = (a + b + c) / 3.0;
            assert!(
                normal.dot(centre) > 0.0,
                "a face points inward: {triangle:?}"
            );
            for (from, to) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                *edges.entry((from, to)).or_insert(0) += 1;
            }
        }
        for (&(from, to), &count) in &edges {
            assert_eq!(count, 1);
            assert_eq!(
                edges.get(&(to, from)),
                Some(&1),
                "edge {from}-{to} has no partner: the box is open"
            );
        }
    }

    #[test]
    fn a_ray_crossing_the_box_keeps_the_light_the_density_leaves() {
        for density in [0.1f32, 0.5, 0.9] {
            let t = transmission_of(density, 1.0);
            // Green absorbs least: two faces keep 1 - 0.8 density.
            assert!((t[1] * t[1] - (1.0 - 0.8 * density)).abs() < 1e-5, "{t:?}");
            assert!((t[0] * t[0] - (1.0 - density)).abs() < 1e-5);
            assert!(t[1] >= t[0] && t[1] >= t[2], "green passes most");
        }
        assert!(
            transmission_of(1.0, 1.0)
                .iter()
                .all(|&c| c >= LEAST_TRANSMISSION),
            "never opaque"
        );
        assert!(
            transmission_of(0.0, 1.0).iter().all(|&c| c == 1.0),
            "an empty volume is clear"
        );
        assert_eq!(
            transmission_of(0.4, 2.0),
            transmission_of(0.8, 1.0),
            "the scale multiplies the density"
        );
        assert!(
            transmission_of(0.9, 2.0)
                .iter()
                .all(|&c| c >= LEAST_TRANSMISSION),
            "past one is clamped"
        );
    }

    #[test]
    fn a_row_is_a_two_sided_proxy_sheet_with_a_transmission() {
        let row = volume_row(0.5, 1.0);
        assert_eq!(
            row.flags,
            RAY_INSTANCE_PROXY | RAY_INSTANCE_TWO_SIDED | RAY_INSTANCE_VOLUME
        );
        assert!(
            row.transmission.iter().any(|&c| c > 0.0),
            "zero would be opaque"
        );
        assert_eq!(
            (row.first_index, row.base_vertex),
            (0, 0),
            "the box is the proxy pool's first"
        );
    }

    #[test]
    fn the_tail_follows_the_meshes_slots_and_leaves_them_alone() {
        let mut lists = with_meshes(3);
        let mut tail = CanopyTail::default();
        let wanted = key(
            vec![volume(0.0, 0.5), volume(100.0, 0.25)],
            DVec3::new(10.0, 0.0, 0.0),
        );
        attach(&mut tail, &mut lists, wanted.clone());
        assert_eq!(tail.len(), 2);
        assert_eq!(
            (lists.slots.len(), lists.instances.len(), lists.masks.len()),
            (5, 5, 5)
        );
        assert_eq!(
            lists.table.tints().len(),
            5,
            "the table's tints are one a slot"
        );
        assert!(tail.is(&wanted));
        for (k, slot) in (3..5).enumerate() {
            let instance = lists.instances[slot];
            assert_eq!(instance.geometry_id, 99, "the shared box");
            let row = lists.table.rows()[instance.custom_data as usize];
            assert_eq!(row.instance as usize, slot, "the row names its TLAS slot");
            assert_ne!(row.transmission, [0.0; 3]);
            assert_eq!(lists.masks[slot], VOLUME_MASK);
            assert_eq!(lists.slots[slot], Entity::DANGLING);
            let _ = k;
        }
        // Frame-relative: the first volume at x 0 with the origin at 10 sits at -10.
        assert_eq!(lists.instances[3].transform[3], -10.0);
        assert_eq!(lists.instances[3].transform[0], 10.0, "its size on x");
        assert!(
            lists.moved.contains(&3) && lists.moved.contains(&4),
            "their transforms are written"
        );
        // The meshes' slots are as they were.
        assert_eq!(
            lists.instances[..3]
                .iter()
                .map(|i| i.geometry_id)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
    }

    #[test]
    fn detaching_restores_the_lists_and_a_mesh_can_join_after() {
        let mut lists = with_meshes(2);
        let rows_before = lists.table.live();
        let mut tail = CanopyTail::default();
        attach(
            &mut tail,
            &mut lists,
            key(
                vec![volume(0.0, 0.5), volume(50.0, 0.5), volume(90.0, 0.5)],
                DVec3::ZERO,
            ),
        );
        lists.moved.push(0);
        assert!(detach(&mut tail, &mut lists));
        assert_eq!(tail.len(), 0);
        assert_eq!(
            (lists.slots.len(), lists.instances.len(), lists.masks.len()),
            (2, 2, 2)
        );
        assert_eq!(lists.table.tints().len(), 2);
        assert_eq!(
            lists.table.live(),
            rows_before,
            "the volumes' rows are free again"
        );
        assert_eq!(lists.moved, [0], "no moved slot past the end");
        assert!(!detach(&mut tail, &mut lists), "nothing to take off");
        // A mesh joins as slot 2 (the table's next slot), then the tail again after it.
        let first = lists.table.add(&[RayInstance::default()], 0);
        lists.slots.push(Entity::DANGLING);
        lists.instances.push(TlasInstanceInput {
            geometry_id: 7,
            transform: [0.0; 12],
            custom_data: first,
        });
        lists.masks.push(1);
        attach(
            &mut tail,
            &mut lists,
            key(vec![volume(0.0, 0.5)], DVec3::ZERO),
        );
        assert_eq!(lists.instances[2].geometry_id, 7);
        assert_eq!(lists.instances[3].geometry_id, 99);
        assert_eq!(
            lists.table.rows()[lists.instances[3].custom_data as usize].instance,
            3
        );
    }

    #[test]
    fn a_tail_is_the_same_only_for_the_same_volumes_origin_and_scale() {
        let mut lists = with_meshes(0);
        let mut tail = CanopyTail::default();
        let base = key(vec![volume(0.0, 0.5)], DVec3::ZERO);
        attach(&mut tail, &mut lists, base.clone());
        assert!(tail.is(&base));
        assert!(
            !tail.is(&key(vec![volume(0.0, 0.5)], DVec3::new(1.0, 0.0, 0.0))),
            "the origin moved"
        );
        assert!(
            !tail.is(&key(vec![volume(0.0, 0.6)], DVec3::ZERO)),
            "a density changed"
        );
        assert!(
            !tail.is(&TailKey {
                scale: 0.5,
                ..base.clone()
            }),
            "the setting changed"
        );
        assert!(!tail.is(&key(vec![], DVec3::ZERO)));
    }
}
