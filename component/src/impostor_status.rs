//! What the details panel says of a mesh's impostor: not baked, queued,
//! baking with progress, ready, stale or failed with the reason.
//!
//! Read from the atlas the hosts share ([`crate::impostor_host`]) and from the
//! preparation service by the job's key, so showing it asks the scene nothing.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use asset_preparation::JobState;
use pulsar_world_registry::ComponentStatus;

use crate::components::StaticMeshComponent;
use crate::impostor_findings::{Issue, Note};
use crate::impostor_host::{Atlas, Failure, atlases, impostor_key};

#[derive(Debug, PartialEq)]
enum State {
    NotBaked(Option<&'static str>),
    Loading,
    Queued { stale: bool },
    Baking { stale: bool, progress: Option<f32> },
    Ready { reduced: bool },
    Failed(String),
}

impl State {
    /// The state of `atlas`, with `job` where its preparation job stands.
    fn of(atlas: &Atlas, job: impl FnOnce(&str) -> Option<JobState>) -> Self {
        if let Some(reason) = atlas.failed.get() {
            return Self::Failed(reason.clone());
        }
        match atlas.result.get() {
            None => Self::Loading,
            Some(Ok(_)) => Self::Ready {
                reduced: atlas.reduced.load(Ordering::Relaxed),
            },
            Some(Err(Failure::Failed(reason))) => Self::Failed(reason.clone()),
            Some(Err(Failure::NotPrepared { stale, .. })) => {
                let stale = *stale;
                match atlas.job.get().and_then(|key| job(key)) {
                    Some(JobState::Running { progress }) => Self::Baking { stale, progress },
                    Some(JobState::Failed(reason)) => Self::Failed(reason),
                    Some(JobState::Queued) | None => Self::Queued { stale },
                }
            }
        }
    }

    fn line(&self) -> String {
        let stale = |stale: bool| {
            if stale {
                "stale (the mesh, its materials or the bake settings changed), "
            } else {
                ""
            }
        };
        let text = match self {
            Self::NotBaked(None) => "not baked yet".to_owned(),
            Self::NotBaked(Some(why)) => format!("not baked: {why}"),
            Self::Loading => "loading the stored atlas".to_owned(),
            Self::Queued { stale: old } => format!("{}queued to bake", stale(*old)),
            Self::Baking {
                stale: old,
                progress,
            } => match progress {
                Some(progress) => {
                    format!("{}baking, {}%", stale(*old), (progress * 100.0) as u32)
                }
                None => format!("{}baking", stale(*old)),
            },
            Self::Ready { reduced: false } => "ready".to_owned(),
            Self::Ready { reduced: true } => {
                "ready, at reduced resolution (atlas memory budget)".to_owned()
            }
            Self::Failed(reason) => format!("failed: {reason}"),
        };
        format!("Impostor: {text}")
    }
}

/// Why `mesh` gets no atlas at all, if it gets none.
fn refusal(mesh: &StaticMeshComponent) -> Option<&'static str> {
    match Note::of(mesh)?.issues.first() {
        Some(Issue::Deforming) => Some("the mesh can deform"),
        Some(Issue::Translucent) => Some("a material slot is translucent"),
        Some(Issue::CutAway) => Some("the mesh can be cut away"),
        None => None,
    }
}

/// What to watch for `mesh`'s status line; `None` while it asks for no
/// impostor.
pub fn watch(mesh: &StaticMeshComponent) -> Option<ComponentStatus> {
    if !mesh.impostor {
        return None;
    }
    let state: Box<dyn Fn() -> State + Send + Sync> = match impostor_key(mesh) {
        Some(key) => Box::new(move || {
            // The map's lock is let go before the job is asked about.
            let atlas = atlases().get(&key).and_then(Weak::upgrade);
            match atlas {
                Some(atlas) => State::of(&atlas, asset_preparation::job_state),
                None => State::NotBaked(None),
            }
        }),
        None => {
            let why = refusal(mesh).unwrap_or("the mesh has not loaded");
            Box::new(move || State::NotBaked(Some(why)))
        }
    };
    Some(Arc::new(move || Some(state().line())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn not_prepared(stale: bool) -> Atlas {
        let atlas = Atlas::new("tree.mesh".into(), 1);
        let _ = atlas.result.set(Err(Failure::NotPrepared {
            materials: 0,
            stale,
        }));
        atlas
    }

    #[test]
    fn the_state_follows_the_load_and_the_job() {
        let atlas = Atlas::new("tree.mesh".into(), 1);
        assert_eq!(State::of(&atlas, |_| None), State::Loading);

        let atlas = not_prepared(false);
        assert_eq!(State::of(&atlas, |_| None), State::Queued { stale: false });
        let _ = atlas.job.set("impostor:1".into());
        let running = |_: &str| {
            Some(JobState::Running {
                progress: Some(0.4),
            })
        };
        assert_eq!(State::of(&atlas, running).line(), "Impostor: baking, 40%");
        assert_eq!(
            State::of(&atlas, |_| Some(JobState::Queued)).line(),
            "Impostor: queued to bake"
        );
        let _ = atlas.failed.set("the mesh did not load".into());
        assert_eq!(
            State::of(&atlas, running).line(),
            "Impostor: failed: the mesh did not load"
        );

        assert!(
            State::of(&not_prepared(true), |_| None)
                .line()
                .starts_with("Impostor: stale")
        );

        let atlas = Atlas::new("tree.mesh".into(), 1);
        let _ = atlas.result.set(Err(Failure::Failed("no file".into())));
        assert_eq!(State::of(&atlas, |_| None), State::Failed("no file".into()));
    }

    #[test]
    fn a_mesh_without_impostor_has_no_line_and_a_refused_one_says_why() {
        assert!(watch(&StaticMeshComponent::default()).is_none());
        let mut mesh = StaticMeshComponent {
            impostor: true,
            ..Default::default()
        };
        let line = |mesh: &StaticMeshComponent| watch(mesh).and_then(|status| status());
        assert_eq!(
            line(&mesh).as_deref(),
            Some("Impostor: not baked: the mesh has not loaded")
        );
        let mut slot = crate::components::StaticMeshMaterialSlot::default();
        slot.imported_surface.alpha = 0.5;
        mesh.material_slots.slots.push(slot);
        assert_eq!(
            line(&mesh).as_deref(),
            Some("Impostor: not baked: a material slot is translucent")
        );
    }
}
