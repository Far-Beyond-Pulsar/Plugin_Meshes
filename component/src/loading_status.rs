//! The editor task that says how many meshes are still loading: until it ends,
//! some meshes are drawn by their simple copies only, so the picture is not the
//! finished one.

use std::time::{Duration, Instant};

use editor_task_queue::{TaskDescription, TaskDuration};
use futures::StreamExt as _;
use futures::channel::mpsc::{self, UnboundedSender};

/// A wait shorter than this is not worth a task in the list.
const SHORT: Duration = Duration::from_secs(1);

/// One renderer's say in the task list. Dropping it ends its task.
#[derive(Default)]
pub(crate) struct LoadingStatus {
    since: Option<Instant>,
    said: usize,
    task: Option<UnboundedSender<usize>>,
}

impl LoadingStatus {
    /// `waiting`: the meshes not loaded yet, this frame.
    pub(crate) fn follow(&mut self, waiting: usize, now: Instant) {
        if waiting == 0 {
            *self = Self::default();
            return;
        }
        let since = *self.since.get_or_insert(now);
        if now.duration_since(since) < SHORT || waiting == self.said {
            return;
        }
        self.said = waiting;
        let counts = self.task.get_or_insert_with(start);
        // Fails only when the task was stopped: nothing to tell then.
        let _ = counts.unbounded_send(waiting);
    }
}

fn start() -> UnboundedSender<usize> {
    let (counts, mut next) = mpsc::unbounded::<usize>();
    editor_task_queue::global().submit_async(
        TaskDescription::new("Loading mesh detail", "Meshes", TaskDuration::Long),
        move |task| async move {
            while let Some(waiting) = next.next().await {
                task.set_phase(phase(waiting));
            }
            Ok(())
        },
    );
    counts
}

fn phase(waiting: usize) -> String {
    let meshes = if waiting == 1 { "mesh" } else { "meshes" };
    format!("{waiting} {meshes} still waiting")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_worth_saying_starts_a_task_and_the_last_mesh_ends_it() {
        let mut status = LoadingStatus::default();
        let start = Instant::now();
        status.follow(3, start);
        assert!(status.task.is_none(), "a short wait says nothing");
        status.follow(3, start + SHORT);
        assert_eq!((status.task.is_some(), status.said), (true, 3));
        status.follow(1, start + SHORT * 2);
        assert_eq!(status.said, 1);
        status.follow(0, start + SHORT * 3);
        assert!(status.task.is_none() && status.since.is_none());
        assert_eq!(phase(1), "1 mesh still waiting");
    }
}
