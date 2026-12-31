//! Virtual geometry's loaded detail beside its limit ("Detail Memory"): what
//! the statistics and the Problems panel say of the page pool
//! (`helio_vg_stream`), and the card's memory the automatic limit follows.

use std::time::{Duration, Instant};

use crate::copy_budget;
use engine_backend::services::card_memory;
use helio_vg_format::PAGE_BYTES;
use helio_vg_stream::{VgPoolStats, VgRuntime};
use pulsar_findings::{Action, Category, Finding, Location, SettingsWindow, Severity};

use crate::impostor_findings::Source;
use crate::vg_settings::VIRTUAL_GEOMETRY;

/// How often the card's memory is read.
const READ_EVERY: Duration = Duration::from_secs(1);
/// The pool is short for this long before anyone is told: a cut or a fast move
/// is over by then.
const SHORT_FOR: Duration = Duration::from_secs(4);
/// And no longer short for this long before the finding goes.
const ENOUGH_FOR: Duration = Duration::from_secs(10);
/// An error on screen this many times the asked-for one is worth a finding.
const NOTABLE: f32 = 2.0;

/// What a pool too small for the view lacks, in the units the settings have.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Short {
    limit_mib: u32,
    wanted_mib: u32,
    /// The largest error waiting, in display pixels, and the one asked for.
    error: f32,
    asked: f32,
    /// Coarser When Memory Is Full made everything coarser: `wanted_mib` is what that needs.
    raised: bool,
    automatic: bool,
    /// Automatic, but the card's free memory cannot be read: the limit stays at its smallest.
    unread: bool,
    /// The limit is the largest one buffer of the device holds.
    at_most: bool,
}

/// The size of `pages`, in the unit of the setting.
fn mib(pages: u32) -> u32 {
    (u64::from(pages) * u64::from(PAGE_BYTES)).div_ceil(1 << 20) as u32
}

/// `stats` as a shortage: something visible waits for a full pool, or everything was made visibly
/// coarser so that it fits (`drawn`, the error in force, is well over the `asked` one).
fn short(
    stats: &VgPoolStats,
    asked: f32,
    drawn: f32,
    automatic: bool,
    unread: bool,
) -> Option<Short> {
    let waits = stats.resident_pages >= stats.slot_limit && stats.waiting_error >= NOTABLE;
    let raised = drawn >= asked * NOTABLE;
    if !waits && !raised {
        return None;
    }
    Some(Short {
        limit_mib: mib(stats.slot_limit),
        wanted_mib: mib(stats.wanted_pages),
        error: if waits {
            stats.waiting_error * drawn
        } else {
            drawn
        },
        asked,
        raised,
        automatic,
        unread: automatic && unread,
        at_most: stats.slot_limit >= stats.slot_ceiling,
    })
}

fn finding(short: &Short) -> Finding {
    let setting = setting_label();
    let what = match (short.at_most, short.automatic) {
        (true, _) => {
            "more than one buffer on this card can hold; raise Shape Error, which asks for less"
                .to_owned()
        }
        (_, true) if short.unread => format!(
            "the least it takes on automatic, because this card does not say how much memory is free. Set {setting} yourself, or raise Shape Error, which asks for less"
        ),
        (_, true) => format!(
            "all the card has free (it is on automatic). Free video memory elsewhere, set {setting} yourself, or raise Shape Error, which asks for less"
        ),
        _ => format!(
            "what {setting} is set to. Raise it, set it to 0 so that it follows the card's free memory, or raise Shape Error, which asks for less"
        ),
    };
    memory_setting(Finding::new(
        "vg-detail-memory-short",
        Category::Performance,
        Severity::Warning,
        "Meshes are coarser than they should be: Detail Memory is full",
    )
    .detail(format!(
        "{} {} MiB, {what}. Shapes are off by up to {:.0} pixels where {:.2} is asked for.",
        if short.raised {
            "This view needs more loaded detail than fits, so all meshes were made coarser (Coarser When Memory Is Full). There are".to_owned()
        } else {
            format!("This view needs {} MiB of loaded detail and has", short.wanted_mib)
        },
        short.limit_mib, short.error, short.asked,
    ))
)
}

/// The finding for the meshes (`names`) of which not even the coarsest detail
/// fits `limit_mib`; `None` when all of them fit.
fn left_out(names: &[String], limit_mib: u32) -> Option<Finding> {
    const NAMED: usize = 3;
    let mut names: Vec<&str> = names.iter().map(String::as_str).collect();
    names.sort_unstable();
    let first = names.first()?;
    let title = match names.len() {
        1 => format!("{first} is not drawn as virtual geometry: Detail Memory is too small"),
        n => format!("{n} meshes are not drawn as virtual geometry: Detail Memory is too small"),
    };
    let more = match names.len().saturating_sub(NAMED) {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    Some(memory_setting(
        Finding::new(
            "vg-detail-memory-left-out",
            Category::Performance,
            Severity::Warning,
            title,
        )
        .detail(format!(
            "Not even the coarsest detail of {}{more} fits the {limit_mib} MiB there are, so their simple copies are drawn at every distance. Raise {}, or set it to 0 so that it follows the card's free memory.",
            names[..names.len().min(NAMED)].join(", "),
            setting_label(),
        )),
    ))
}

/// What the setting that limits the loaded detail is called.
fn setting_label() -> &'static str {
    VIRTUAL_GEOMETRY
        .setting("page_budget_mb")
        .map_or("Detail Memory", |setting| setting.label)
}

/// `finding` at the setting that limits the loaded detail.
fn memory_setting(finding: Finding) -> Finding {
    finding
        .subject(VIRTUAL_GEOMETRY.title)
        .location(Location::Setting {
            window: SettingsWindow::Project,
            namespace: pulsar_settings::project::NS.into(),
            owner: VIRTUAL_GEOMETRY.key.into(),
            key: "page_budget_mb".into(),
        })
        .action(
            "Open Meshes settings",
            Action::OpenSettings {
                window: SettingsWindow::Project,
                page: Some("Meshes".into()),
            },
        )
}

/// When to say it: a shortage that lasts, until it has been gone for a while.
#[derive(Default)]
struct Watch {
    /// Since when the pool is short, or, while a finding is out, no longer short.
    since: Option<Instant>,
    said: Option<Short>,
}

impl Watch {
    /// Whether what is said changed.
    fn step(&mut self, short: Option<Short>, now: Instant) -> bool {
        // The other state than the one being shown has to last.
        let (differs, lasts) = match self.said {
            None => (short.is_some(), SHORT_FOR),
            Some(_) => (short.is_none(), ENOUGH_FOR),
        };
        if differs {
            if now.duration_since(*self.since.get_or_insert(now)) < lasts {
                return false;
            }
        } else {
            self.since = None;
            // The text follows a new limit or a clearly larger need, not every page.
            let (Some(said), Some(short)) = (self.said, short) else {
                return false;
            };
            if said.limit_mib == short.limit_mib
                && said.automatic == short.automatic
                && said.unread == short.unread
                && said.raised == short.raised
                && short.wanted_mib <= said.wanted_mib + said.wanted_mib / 4
            {
                return false;
            }
        }
        self.since = None;
        self.said = short;
        true
    }
}

/// One renderer's detail memory, and its readings of the card.
pub(crate) struct DetailMemory {
    read: Option<Instant>,
    /// What the simple copies may take over their floors by themselves
    /// ([`copy_budget::automatic_extra`]).
    copy_extra: u64,
    /// The last reading failed.
    unread: bool,
    watch: Watch,
    /// The meshes the pool cannot take at all, as last looked at.
    left_out: Option<Finding>,
    source: Source,
}

impl Default for DetailMemory {
    fn default() -> Self {
        Self {
            read: None,
            copy_extra: copy_budget::AUTOMATIC_EXTRA,
            unread: false,
            watch: Watch::default(),
            left_out: None,
            source: Source::default(),
        }
    }
}

impl DetailMemory {
    /// What the simple copies may take over their floors on this card.
    pub(crate) fn copy_extra(&self) -> u64 {
        self.copy_extra
    }

    /// Once a frame: read the card when it is time, count the statistics, say
    /// what is short.
    pub(crate) fn update(
        &mut self,
        runtime: &VgRuntime,
        device: &wgpu::Device,
        frame: &helio_core::FrameStats,
    ) {
        use helio_mesh_api::stats;
        let now = Instant::now();
        let settings = runtime.settings();
        let automatic = settings.page_budget_mb == 0;
        let pool = runtime
            .with_store(|store| store.stats())
            .unwrap_or_default();
        let mut changed = false;
        if self
            .read
            .is_none_or(|at| now.duration_since(at) >= READ_EVERY)
        {
            self.read = Some(now);
            changed = self.look_for_left_out(runtime, mib(pool.slot_limit));
            let card = card_memory::read(device);
            self.unread = card.is_none();
            self.copy_extra =
                copy_budget::automatic_extra(self.copy_extra, card.map(|card| card.budget));
            if automatic {
                runtime.set_card_memory(card.map(|card| helio_vg_stream::CardMemory {
                    budget: card.budget,
                    used: card.used,
                }));
            }
        }
        let drawn = runtime.drawn_tau_px();
        let bytes = |pages: u32| u64::from(pages) * u64::from(PAGE_BYTES);
        frame.add_named(stats::VG_DETAIL_BYTES, pool.resident_bytes);
        frame.add_named(stats::VG_DETAIL_LIMIT_BYTES, bytes(pool.slot_limit));
        frame.add_named(stats::VG_DETAIL_WANTED_BYTES, bytes(pool.wanted_pages));
        frame.add_named(stats::VG_DETAIL_PAGES_ASKED, u64::from(pool.asked_pages));
        frame.add_named(
            stats::VG_DETAIL_PAGES_LEFT_OUT,
            u64::from(pool.left_out_pages),
        );
        frame.add_named(
            stats::VG_DETAIL_WAITING_ERROR,
            (pool.waiting_error * drawn * 100.0) as u64,
        );
        frame.add_named(stats::VG_DETAIL_SHAPE_ERROR, (drawn * 100.0) as u64);
        changed |= self.watch.step(
            short(&pool, settings.tau_px, drawn, automatic, self.unread),
            now,
        );
        if changed {
            let short = self.watch.said.iter().map(finding);
            self.source
                .publish(short.chain(self.left_out.clone()).collect());
        }
    }

    /// Whether what is said of the meshes the pool cannot take changed.
    fn look_for_left_out(&mut self, runtime: &VgRuntime, limit_mib: u32) -> bool {
        let names: Vec<String> = runtime
            .assets_over_budget()
            .into_iter()
            .map(|report| report.name)
            .collect();
        let now = left_out(&names, limit_mib);
        let text = |finding: &Option<Finding>| {
            finding
                .as_ref()
                .map(|finding| (finding.title.clone(), finding.detail.clone()))
        };
        let changed = text(&now) != text(&self.left_out);
        self.left_out = now;
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> VgPoolStats {
        VgPoolStats {
            resident_pages: 4096,
            slot_limit: 4096,
            slot_ceiling: 16_383,
            wanted_pages: 16_384,
            waiting_pages: 9,
            waiting_error: 8.0,
            ..Default::default()
        }
    }

    #[test]
    fn only_a_full_pool_with_a_visible_error_is_short() {
        assert!(short(&VgPoolStats::default(), 1.33, 1.33, true, false).is_none());
        assert!(
            short(
                &VgPoolStats {
                    resident_pages: 10,
                    ..full()
                },
                1.33,
                1.33,
                true,
                false
            )
            .is_none(),
            "still loading"
        );
        assert!(
            short(
                &VgPoolStats {
                    waiting_error: 1.4,
                    ..full()
                },
                1.33,
                1.33,
                true,
                false
            )
            .is_none(),
            "nobody sees it"
        );
        let short = short(&full(), 1.5, 1.5, false, false).unwrap();
        assert_eq!(
            (short.limit_mib, short.wanted_mib, short.error),
            (512, 2048, 12.0)
        );
    }

    #[test]
    fn the_finding_names_the_setting_its_value_and_what_helps() {
        let fixed = short(&full(), 1.5, 1.5, false, false).unwrap();
        let said = finding(&fixed);
        for part in [
            "2048 MiB",
            "512 MiB",
            "Detail Memory (MiB)",
            "12 pixels",
            "set it to 0",
        ] {
            assert!(said.detail.contains(part), "{part}: {}", said.detail);
        }
        assert!(matches!(&said.location, Location::Setting { key, .. } if key == "page_budget_mb"));
        let automatic = finding(&Short {
            automatic: true,
            ..fixed
        });
        assert!(
            automatic.detail.contains("automatic") && !automatic.detail.contains("set it to 0")
        );
        let unread = finding(&Short {
            automatic: true,
            unread: true,
            ..fixed
        });
        assert!(
            unread.detail.contains("does not say")
                && !unread.detail.contains("all the card has free")
        );
        let raised = finding(
            &short(
                &VgPoolStats {
                    waiting_error: 0.0,
                    ..full()
                },
                1.5,
                6.0,
                false,
                false,
            )
            .unwrap(),
        );
        assert!(
            raised.detail.contains("made coarser") && raised.detail.contains("6 pixels"),
            "{}",
            raised.detail
        );
        let most = finding(&Short {
            at_most: true,
            ..fixed
        });
        assert!(most.detail.contains("one buffer") && most.detail.contains("Shape Error"));
    }

    #[test]
    fn meshes_that_do_not_fit_at_all_are_named_with_what_is_drawn_and_what_helps() {
        assert!(left_out(&[], 64).is_none());
        let one = left_out(&["meshes/cathedral.mesh".into()], 64).expect("one is left out");
        assert!(one.title.starts_with("meshes/cathedral.mesh"));
        for part in [
            "64 MiB",
            "simple copies",
            "Detail Memory (MiB)",
            "set it to 0",
        ] {
            assert!(one.detail.contains(part), "{part}: {}", one.detail);
        }
        assert!(matches!(&one.location, Location::Setting { key, .. } if key == "page_budget_mb"));
        let names: Vec<String> = ["e", "d", "c", "b", "a"].map(String::from).to_vec();
        let many = left_out(&names, 64).expect("five are left out");
        assert!(many.title.starts_with("5 meshes"), "{}", many.title);
        assert!(
            many.detail.contains("a, b, c and 2 more"),
            "{}",
            many.detail
        );
    }

    #[test]
    fn a_shortage_is_said_once_when_it_lasts_and_taken_back_when_it_is_over() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let lack = short(&full(), 1.5, 1.5, false, false);
        let mut watch = Watch::default();
        assert!(
            !watch.step(lack, at(0)) && !watch.step(None, at(2)),
            "a cut"
        );
        assert!(!watch.step(lack, at(3)) && !watch.step(lack, at(6)));
        assert!(watch.step(lack, at(7)));
        assert!(!watch.step(lack, at(8)), "said once");
        let larger = short(
            &VgPoolStats {
                wanted_pages: 40_000,
                ..full()
            },
            1.5,
            1.5,
            false,
            false,
        );
        assert!(
            watch.step(larger, at(9)),
            "the need grew by more than a quarter"
        );
        assert!(
            !watch.step(None, at(10)) && !watch.step(larger, at(15)) && !watch.step(None, at(16))
        );
        assert!(watch.step(None, at(26)) && watch.said.is_none());
    }
}
