//! Where a plant's cook stands, for the Clade editor's toolbar (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`): one plain
//! snapshot of the preparation task `clade_prepare` runs, read from the task queue without blocking it.
//!
//! The data comes from two places. The queue's own task snapshot gives the state, the phase, the progress,
//! the times, the error and the order of the work waiting (the preparation thread is one FIFO shared with the
//! impostor bakes, so "ahead" names those too). The job adds what only it knows through
//! `TaskContext::set_details` ([`Details`]): the cook's key, its outputs, whether the report sidecar was
//! written, the layer it applied, the edits that found no placement, and whether the hierarchy above the
//! pieces passed its gate (each failure by its title; the Problems panel has them as findings). Nothing here is a static: the queue
//! is the one source, so there is no second copy to disagree with it (`docs/public/docs/engine-dev/building/build-lessons.md`, per-image
//! statics).
//!
//! The editor calls [`snapshot`] off the UI thread on its own tick; it takes the queue's lock for the time
//! of one copy.

use std::time::{Duration, SystemTime};

use editor_task_queue::{TaskSnapshot, TaskStatus};

/// The task category `asset_preparation` runs its jobs under.
pub const CATEGORY: &str = "asset.preparation";
/// A Clade cook job's title is this and then the plant's name (`clade_prepare`).
pub const TITLE_PREFIX: &str = "Prepare Clade: ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Waiting behind other preparation work.
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

/// The cook a stored plant carries: `Clade::peek`'s three numbers, equal to the report's stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub cook_revision: u32,
    pub source_hash: u64,
    pub options_hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// `clade`, `cladevg` or `cladereport`.
    pub kind: String,
    pub path: String,
    pub bytes: u64,
}

/// What the job says about itself (`TaskContext::set_details`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Details {
    pub key: Option<Key>,
    pub outputs: Vec<Output>,
    /// The report sidecar was written (`None`: not yet decided).
    pub report_written: Option<bool>,
    /// The layer the cook applied: how many placement edits and material overrides.
    pub layer: Option<(usize, usize)>,
    /// The edits that found no placement, one line each (`move 00ab..`), never dropped.
    pub orphans: Vec<String>,
    /// Material overrides that name no material.
    pub unknown_materials: Vec<u32>,
    /// Whether the hierarchy above the pieces passed its gate (`helio_clade_build::report::HierarchyReport`;
    /// `None`: not yet decided).
    pub gate: Option<bool>,
    /// Each way it fell short, one line each (the failure's title), never dropped.
    pub gate_failures: Vec<String>,
}

impl Details {
    pub fn to_pairs(&self) -> Vec<(String, String)> {
        let mut v = Vec::new();
        if let Some(k) = self.key {
            v.push((
                "key".into(),
                format!(
                    "{}/{:016x}/{:016x}",
                    k.cook_revision, k.source_hash, k.options_hash
                ),
            ));
        }
        for o in &self.outputs {
            v.push((format!("out.{}", o.kind), format!("{}|{}", o.bytes, o.path)));
        }
        if let Some(w) = self.report_written {
            v.push((
                "report".into(),
                if w { "written" } else { "not written" }.into(),
            ));
        }
        if let Some((e, m)) = self.layer {
            v.push(("layer".into(), format!("{e} edits, {m} materials")));
        }
        for (i, o) in self.orphans.iter().enumerate() {
            v.push((format!("orphan.{i}"), o.clone()));
        }
        if !self.unknown_materials.is_empty() {
            v.push((
                "unknown_materials".into(),
                self.unknown_materials
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ));
        }
        if let Some(passed) = self.gate {
            v.push((
                "gate".into(),
                if passed { "passed" } else { "failed" }.into(),
            ));
        }
        for (i, failure) in self.gate_failures.iter().enumerate() {
            v.push((format!("gate_failure.{i}"), failure.clone()));
        }
        v
    }

    pub fn from_pairs(pairs: &[(String, String)]) -> Self {
        let mut d = Self::default();
        for (name, value) in pairs {
            if name == "key" {
                let mut it = value.split('/');
                let (rev, src, opt) = (
                    it.next().and_then(|s| s.parse().ok()),
                    it.next().and_then(|s| u64::from_str_radix(s, 16).ok()),
                    it.next().and_then(|s| u64::from_str_radix(s, 16).ok()),
                );
                if let (Some(cook_revision), Some(source_hash), Some(options_hash)) =
                    (rev, src, opt)
                {
                    d.key = Some(Key {
                        cook_revision,
                        source_hash,
                        options_hash,
                    });
                }
            } else if let Some(kind) = name.strip_prefix("out.") {
                if let Some((bytes, path)) = value.split_once('|') {
                    d.outputs.push(Output {
                        kind: kind.into(),
                        path: path.into(),
                        bytes: bytes.parse().unwrap_or(0),
                    });
                }
            } else if name == "report" {
                d.report_written = Some(value == "written");
            } else if name == "layer" {
                let mut n = value
                    .split(|c: char| !c.is_ascii_digit())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().unwrap_or(0));
                d.layer = Some((n.next().unwrap_or(0), n.next().unwrap_or(0)));
            } else if name.starts_with("orphan.") {
                d.orphans.push(value.clone());
            } else if name == "unknown_materials" {
                d.unknown_materials = value.split(',').filter_map(|s| s.parse().ok()).collect();
            } else if name == "gate" {
                d.gate = Some(value == "passed");
            } else if name.starts_with("gate_failure.") {
                d.gate_failures.push(value.clone());
            }
        }
        d
    }
}

/// The part of a task snapshot the panel reads (a plain copy, so the logic is testable without a queue).
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub title: String,
    pub category: String,
    pub status: TaskStatus,
    pub submitted_at: SystemTime,
    pub started_at: Option<SystemTime>,
    pub finished_at: Option<SystemTime>,
    pub phase: Option<String>,
    pub progress: Option<f32>,
    pub error: Option<String>,
    pub details: Vec<(String, String)>,
}

impl Seen {
    pub fn of(t: &TaskSnapshot) -> Self {
        Self {
            title: t.title.clone(),
            category: t.category.clone(),
            status: t.status,
            submitted_at: t.submitted_at,
            started_at: t.started_at,
            finished_at: t.finished_at,
            phase: t.phase.clone(),
            progress: t.progress,
            error: t.error.clone(),
            details: t.details.clone(),
        }
    }
}

/// One plant's cook as the panel shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct CookJob {
    pub plant: String,
    pub title: String,
    pub state: State,
    pub phase: Option<String>,
    /// 0..1, when the job reports one.
    pub progress: Option<f32>,
    /// Since it started; for a finished one, how long it ran.
    pub elapsed: Option<Duration>,
    /// Queued: how many preparation jobs run or wait before it (0: next), else `None`.
    pub queue_position: Option<usize>,
    /// Preparation jobs waiting in all (this one included when queued).
    pub waiting: usize,
    /// What is ahead of it, oldest first: running work first, then the queue (impostor bakes show here).
    pub ahead: Vec<String>,
    pub error: Option<String>,
    pub details: Details,
}

/// The newest Clade cook job of the plant named `plant` among `seen`, with its place in the queue.
pub fn from_seen(plant: &str, seen: &[Seen], now: SystemTime) -> Option<CookJob> {
    let title = format!("{TITLE_PREFIX}{plant}");
    let mine = |s: &&Seen| {
        s.category == CATEGORY && (s.title == title || s.title.starts_with(&format!("{title} (")))
    };
    let job = seen.iter().filter(mine).max_by_key(|s| s.submitted_at)?;
    let state = match job.status {
        TaskStatus::Queued => State::Queued,
        TaskStatus::Running => State::Running,
        TaskStatus::Succeeded => State::Done,
        TaskStatus::Failed => State::Failed,
        TaskStatus::Cancelled => State::Cancelled,
    };
    let mut line: Vec<&Seen> = seen
        .iter()
        .filter(|s| {
            s.category == CATEGORY && matches!(s.status, TaskStatus::Queued | TaskStatus::Running)
        })
        .collect();
    line.sort_by_key(|s| (s.status != TaskStatus::Running, s.submitted_at));
    let at = line.iter().position(|s| std::ptr::eq(*s, job));
    let ahead: Vec<String> = at.map_or_else(Vec::new, |i| {
        line[..i].iter().map(|s| s.title.clone()).collect()
    });
    let elapsed = job.started_at.map(|s| {
        job.finished_at
            .unwrap_or(now)
            .duration_since(s)
            .unwrap_or_default()
    });
    Some(CookJob {
        plant: plant.into(),
        title: job.title.clone(),
        state,
        phase: job.phase.clone(),
        progress: job.progress,
        elapsed,
        queue_position: (state == State::Queued).then(|| at.unwrap_or(0)),
        waiting: line
            .iter()
            .filter(|s| s.status == TaskStatus::Queued)
            .count(),
        ahead,
        error: job.error.clone(),
        details: Details::from_pairs(&job.details),
    })
}

/// [`from_seen`] over the live queue.
pub fn snapshot(plant: &str) -> Option<CookJob> {
    let seen: Vec<Seen> = editor_task_queue::global()
        .snapshots()
        .iter()
        .map(Seen::of)
        .collect();
    from_seen(plant, &seen, SystemTime::now())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(s)
    }

    fn seen(title: &str, status: TaskStatus, submitted: u64) -> Seen {
        Seen {
            title: title.into(),
            category: CATEGORY.into(),
            status,
            submitted_at: at(submitted),
            started_at: (status != TaskStatus::Queued).then(|| at(submitted + 1)),
            finished_at: None,
            phase: None,
            progress: None,
            error: None,
            details: Vec::new(),
        }
    }

    #[test]
    fn a_queued_cook_names_what_is_ahead_of_it() {
        let all = [
            seen("Prepare impostor: aspen_B.mesh", TaskStatus::Running, 1),
            seen("Prepare impostor: beech_A.mesh", TaskStatus::Queued, 2),
            seen("Prepare Clade: beech_B (edited)", TaskStatus::Queued, 3),
            seen("Prepare Clade: hazel_B", TaskStatus::Queued, 4),
        ];
        let job = from_seen("beech_B", &all, at(10)).unwrap();
        assert_eq!(
            (job.state, job.queue_position, job.waiting),
            (State::Queued, Some(2), 3)
        );
        assert_eq!(
            job.ahead,
            [
                "Prepare impostor: aspen_B.mesh",
                "Prepare impostor: beech_A.mesh"
            ]
        );
        assert!(from_seen("alder_C", &all, at(10)).is_none());
    }

    #[test]
    fn a_running_cook_reports_phase_progress_and_elapsed_and_the_newest_run_wins() {
        let mut old = seen("Prepare Clade: beech_B", TaskStatus::Succeeded, 1);
        old.finished_at = Some(at(50));
        let mut run = seen("Prepare Clade: beech_B (edited)", TaskStatus::Running, 100);
        run.phase = Some("Cooking levels".into());
        run.progress = Some(0.4);
        let job = from_seen("beech_B", &[old, run], at(130)).unwrap();
        assert_eq!(
            (job.state, job.phase.as_deref(), job.progress, job.elapsed),
            (
                State::Running,
                Some("Cooking levels"),
                Some(0.4),
                Some(Duration::from_secs(29))
            )
        );
        assert_eq!(job.queue_position, None);
    }

    #[test]
    fn the_jobs_details_round_trip_through_the_tasks_own_pairs() {
        let d = Details {
            key: Some(Key {
                cook_revision: 4,
                source_hash: 0xdb29_f272_4e03_ebf1,
                options_hash: 0x0123,
            }),
            outputs: vec![
                Output {
                    kind: "clade".into(),
                    path: "C:/p/beech_B.clade".into(),
                    bytes: 1_234_567,
                },
                Output {
                    kind: "cladevg".into(),
                    path: "C:/p/beech_B.cladevg".into(),
                    bytes: 99,
                },
            ],
            report_written: Some(true),
            layer: Some((3, 1)),
            orphans: vec!["move 00ab".into(), "delete 0001".into()],
            unknown_materials: vec![7, 9],
            gate: Some(false),
            gate_failures: vec![
                "Prototype 3 ends in 138 root clusters (at most 8)".into(),
                "The plant has no proxy".into(),
            ],
        };
        assert_eq!(Details::from_pairs(&d.to_pairs()), d);
        assert_eq!(Details::from_pairs(&[]), Details::default());
        let mut run = seen("Prepare Clade: beech_B", TaskStatus::Failed, 1);
        run.error = Some("no source".into());
        run.details = d.to_pairs();
        let job = from_seen("beech_B", &[run], at(5)).unwrap();
        assert_eq!(
            (job.state, job.error.as_deref(), job.details),
            (State::Failed, Some("no source"), d)
        );
    }
}
