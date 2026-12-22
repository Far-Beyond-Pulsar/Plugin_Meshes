//! What the Problems panel says about meshes with `impostor` on: why one has
//! no atlas, or that its bake failed. Without these the switch does nothing visible and says nothing.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};

use pulsar_findings::{Category, Finding, Severity};

use crate::components::StaticMeshComponent;

/// Something about a mesh's impostor a person can act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Issue {
    /// The mesh can deform; an atlas is of one shape.
    Deforming,
    /// A slot is blended.
    Translucent,
    /// The mesh can be cut away; an impostor cannot.
    CutAway,
}

impl Issue {
    fn finding(self, mesh: &Note) -> Finding {
        let (kind, title, detail) = match self {
            Self::Deforming => (
                "deforming",
                "No impostor: the mesh can deform",
                "An impostor atlas is baked from one shape. Turn Impostor off for this mesh, or \
                 make it static if it never deforms.",
            ),
            Self::Translucent => (
                "translucent",
                "No impostor: the mesh has a translucent slot",
                "Impostors are baked for opaque surfaces only. Turn Impostor off for this mesh, \
                 or make the slot opaque.",
            ),
            Self::CutAway => (
                "cut-away",
                "No impostor: the mesh can be cut away",
                "A cut-away mesh draws its triangles. Turn Impostor off for this mesh, or turn \
                 Cut Away off.",
            ),
        };
        Finding::new(
            format!("{kind}:{}", mesh.asset),
            Category::Project,
            Severity::Warning,
            title,
        )
        .detail(detail)
        .subject(mesh.name())
    }
}

/// An instance with `impostor` on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Note {
    pub asset: String,
    pub issues: Vec<Issue>,
}

impl Note {
    /// `None` while `mesh` does not ask for an impostor.
    pub(crate) fn of(mesh: &StaticMeshComponent) -> Option<Self> {
        if !mesh.impostor {
            return None;
        }
        let mut issues = Vec::new();
        if helio::Movability::from(mesh.movability).can_deform() {
            issues.push(Issue::Deforming);
        }
        if mesh.material_slots.slots.iter().any(|slot| {
            slot.surface_override
                .as_ref()
                .unwrap_or(&slot.imported_surface)
                .alpha
                < crate::impostor_host::OPAQUE_ALPHA
        }) {
            issues.push(Issue::Translucent);
        }
        if mesh.cut_away {
            issues.push(Issue::CutAway);
        }
        Some(Self {
            asset: mesh.mesh_asset.as_str().to_owned(),
            issues,
        })
    }

    pub(crate) fn name(&self) -> String {
        std::path::Path::new(&self.asset)
            .file_name()
            .map_or_else(|| "mesh".to_owned(), |n| n.to_string_lossy().into_owned())
    }
}

/// The findings of `notes`, one for each mesh and issue, and of the failed
/// bakes (the mesh's note and the reason).
/// A mesh whose atlas is held at a lower resolution than the view samples, to
/// fit the project's atlas memory budget (`impostors.atlas_budget_mb`).
pub(crate) fn softened(note: &Note, budget_mib: u64) -> Finding {
    Finding::new(
        format!("budget:{}", note.asset),
        Category::Project,
        Severity::Warning,
        "An impostor is softer than the view asks, to fit the atlas memory budget",
    )
    .detail(format!(
        "The impostor atlases the view samples take more than the {budget_mib} MiB of the \
         Atlas Memory Budget (Project Settings, Mesh Impostors, Memory), so this one is held \
         at a lower resolution. Raise the budget, or turn Impostor off for meshes that do not \
         need one."
    ))
    .subject(note.name())
}

pub(crate) fn findings<'a>(
    notes: impl Iterator<Item = &'a Note>,
    failed: impl Iterator<Item = (&'a Note, &'a str)>,
) -> Vec<Finding> {
    let mut found = BTreeMap::new();
    for note in notes {
        for &issue in &note.issues {
            found
                .entry((note.asset.clone(), issue as u8))
                .or_insert_with(|| issue.finding(note));
        }
    }
    for (note, reason) in failed {
        found
            .entry((note.asset.clone(), u8::MAX))
            .or_insert_with(|| {
                Finding::new(
                    format!("bake:{}", note.asset),
                    Category::Project,
                    Severity::Error,
                    "The impostor bake failed",
                )
                .detail(format!(
                "{reason}. The mesh keeps drawing its geometry. Turn Impostor off for it, or fix \
                 the mesh and reload it."
            ))
                .subject(note.name())
            });
    }
    found.into_values().collect()
}

/// One host's findings source, withdrawn when the host goes.
pub(crate) struct Source(String);

impl Default for Source {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self(format!(
            "Mesh impostors#{}",
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }
}

impl Source {
    pub(crate) fn publish(&self, findings: Vec<Finding>) {
        pulsar_findings::publish(&self.0, findings);
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.0, Vec::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::StaticMeshMaterialSlot;

    fn mesh() -> StaticMeshComponent {
        StaticMeshComponent {
            impostor: true,
            ..Default::default()
        }
    }

    #[test]
    fn only_what_asks_for_an_impostor_is_noted() {
        assert_eq!(Note::of(&StaticMeshComponent::default()), None);
        assert!(Note::of(&mesh()).unwrap().issues.is_empty());
    }

    #[test]
    fn a_translucent_slot_is_reported() {
        let mut translucent = mesh();
        let mut slot = StaticMeshMaterialSlot::default();
        slot.imported_surface.alpha = 0.5;
        translucent.material_slots.slots.push(slot);
        assert_eq!(Note::of(&translucent).unwrap().issues, [Issue::Translucent]);
    }

    #[test]
    fn instances_of_one_mesh_are_one_finding() {
        let note = Note {
            asset: "meshes/tree.mesh".into(),
            issues: vec![Issue::Translucent],
        };
        let found = findings(
            [&note, &note].into_iter(),
            [(&note, "no triangles"), (&note, "no triangles")].into_iter(),
        );
        assert_eq!(found.len(), 2);
    }
}
