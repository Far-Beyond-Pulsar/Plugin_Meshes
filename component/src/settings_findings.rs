//! What the Problems panel says about mesh settings that contradict each other: one that is off
//! while others, or the level, count on it.

use helio_pass_impostor::{IMPOSTORS, ImpostorSettings};
use pulsar_findings::{Action, Category, Finding, Location, SettingsWindow, Severity};

use crate::clade_settings::CLADE;
use crate::impostor_findings::Source;

/// One renderer's findings about the settings, published when they change.
#[derive(Default)]
pub(crate) struct SettingsFindings {
    source: Source,
    published: Vec<Finding>,
}

impl SettingsFindings {
    /// `plants_wanted`: whether a layer of the level draws its near trees as Clades. `cull_fell_back`:
    /// `clade.cull` asks for less than is tested.
    pub(crate) fn update(
        &mut self,
        impostors: &ImpostorSettings,
        clade: bool,
        plants_wanted: bool,
        cull_fell_back: bool,
    ) {
        // Off is the rare case: nothing is built while both are on.
        if impostors.enabled
            && (clade || !plants_wanted)
            && !cull_fell_back
            && self.published.is_empty()
        {
            return;
        }
        let mut found = findings(impostors, clade, plants_wanted);
        if cull_fell_back {
            found.push(cull_finding());
        }
        if found != self.published {
            self.source.publish(found.clone());
            self.published = found;
        }
    }
}

fn finding(group: &'static helio_settings::Group, title: &str, detail: &str) -> Finding {
    Finding::new(
        format!("settings:{}.enabled", group.key),
        Category::Project,
        Severity::Warning,
        title,
    )
    .detail(detail)
    .subject(group.title)
    .location(Location::Setting {
        window: SettingsWindow::Project,
        namespace: pulsar_settings::project::NS.into(),
        owner: group.key.into(),
        key: "enabled".into(),
    })
    .action(
        "Open Meshes settings",
        Action::OpenSettings {
            window: SettingsWindow::Project,
            page: Some("Meshes".into()),
        },
    )
}

fn cull_finding() -> Finding {
    Finding::new("settings:clade.cull", Category::Project, Severity::Warning, "Clade tests every piece although less was chosen")
        .detail(
            "Skipping less would draw a different picture here: too many pieces at once for the draw lists, or for the \
             overdraw limit. Every Twig and Leaf is used until another choice is made. Fewer near trees avoids it.",
        )
        .subject(CLADE.title)
        .location(Location::Setting {
            window: SettingsWindow::Project,
            namespace: pulsar_settings::project::NS.into(),
            owner: CLADE.key.into(),
            key: "cull".into(),
        })
        .action(
            "Open Meshes settings",
            Action::OpenSettings { window: SettingsWindow::Project, page: Some("Meshes".into()) },
        )
}

fn findings(impostors: &ImpostorSettings, clade: bool, plants_wanted: bool) -> Vec<Finding> {
    let mut found = Vec::new();
    let defaults = ImpostorSettings::default();
    let tuned = impostors.switch_size != defaults.switch_size
        || impostors.dissolve_band != defaults.dissolve_band;
    if !impostors.enabled && tuned {
        found.push(finding(
            &IMPOSTORS,
            "Where trees simplify is set, but Mesh Impostors is off",
            "With Mesh Impostors off no mesh is ever replaced by its stand-in: the distance and the hand-over chosen \
             for it do nothing, and every tree is drawn in full however far away it is. Turn Mesh Impostors on.",
        ));
    }
    if !clade && plants_wanted {
        found.push(finding(
            &CLADE,
            "A foliage layer asks for near trees leaf by leaf, but Clade is off",
            "The layer has Virtual Geometry on, which draws its near trees from their twigs and leaves through Clade. \
             With Clade off in the project they are drawn as whole meshes instead. Turn Clade on, or Virtual \
             Geometry off on the layer.",
        ));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_switch_that_something_counts_on_is_reported() {
        let on = ImpostorSettings::default();
        assert!(findings(&on, true, true).is_empty());
        assert!(
            findings(&on, false, false).is_empty(),
            "nothing asked for Clade"
        );
        assert_eq!(
            findings(&on, false, true)[0].subject.as_deref(),
            Some("Clade")
        );
        let off = ImpostorSettings {
            enabled: false,
            ..on
        };
        assert!(
            findings(&off, true, true).is_empty(),
            "off on purpose, nothing else set"
        );
        let tuned = ImpostorSettings {
            dissolve_band: 0.25,
            ..off
        };
        assert_eq!(findings(&tuned, true, false).len(), 1);
    }
}
