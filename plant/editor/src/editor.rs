//! The Clade editor's tab (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`): the plant read and measured in editor tasks, the one
//! [`Look`] every part of the window draws from, and the frame: toolbar, parts, viewport or atlas, inspector.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use editor_task_queue::{TaskDescription, TaskDuration};
use gpui::prelude::FluentBuilder as _;
use gpui::*;
use meshes_component::clade_job::{self, CookJob, State};
use ui::button::{Button, ButtonGroup, ButtonVariants as _};
use ui::dock::{Panel, PanelEvent};
use ui::dropdown::{DropdownEvent, DropdownItem, DropdownState};
use ui::input::{InputEvent, InputState};
use ui::notification::Notification;
use ui::resizable::{ResizablePanelEvent, ResizableState, h_resizable, resizable_panel};
use ui::scroll::ScrollbarState;
use ui::slider::{SliderEvent, SliderState};
use ui::spinner::Spinner;
use ui::{
    ActiveTheme as _, ContextModal as _, Disableable as _, Icon, IconName, IndexPath,
    Selectable as _, Sizable as _, StyledExt as _, VirtualListScrollHandle, h_flex, v_flex,
};
use ui_common::in_task::InTask as _;

use crate::document::Document;
use crate::look::{Compare, Look, Sort, TILE, Tab};
use crate::model::{Model, Pictures, build, measure};
use crate::preview::{Plant, Shown, Turned, Viewport};
use crate::region::Region;
use crate::saved::{LEFT, RIGHT, Saved};
use crate::words::Build;
use crate::{atlas, parts};

/// How long the window must stay as it is before its layout is written.
const SAVE_DELAY: Duration = Duration::from_millis(600);
/// How often the tab in front asks how the plant's build stands.
const JOB_TICK: Duration = Duration::from_secs(1);
/// The narrowest the middle gets before the sides give way.
const CENTRE_MIN: f32 = 500.0;
const TASKS: &str = "meshes.clade_editor";

/// A list's scroll position and its scrollbar.
pub(crate) type Scroll<H> = (H, ScrollbarState);

pub struct CladeEditor {
    focus: FocusHandle,
    pub(crate) path: PathBuf,
    project: Option<PathBuf>,
    /// The plugin that owns the viewport's renderers.
    origin: &'static str,
    /// The plant as read; `None` until then.
    pub(crate) doc: Option<Arc<Document>>,
    /// `None` when neither of the plant's files reads.
    pub(crate) model: Option<Arc<Model>>,
    pub(crate) pictures: Option<Pictures>,
    pub(crate) look: Look,
    loading: Option<Task<()>>,
    pub(crate) measuring: Option<Task<()>>,
    /// Redraws when a picture has arrived.
    _arrivals: Option<Task<()>>,
    /// The plant's newest build, as last asked.
    pub(crate) job: Option<CookJob>,
    asking: Option<Task<()>>,
    rebuilding: Option<Task<()>>,
    // The frame.
    pub(crate) columns: Entity<ResizableState>,
    pub(crate) saved: Option<Saved>,
    saved_file: PathBuf,
    saving: Option<Task<()>>,
    active: bool,
    pub(crate) viewport: Option<Entity<Viewport>>,
    // The controls.
    pub(crate) find: Entity<InputState>,
    pub(crate) sort: Entity<DropdownState<Vec<Sort>>>,
    pub(crate) tile_size: Entity<SliderState>,
    // The lists: their rows (made again only when what they are made from changes) and where they are scrolled to.
    pub(crate) parts: parts::Laid,
    pub(crate) atlas: atlas::Laid,
    pub(crate) levels_scroll: Scroll<ScrollHandle>,
    pub(crate) inspector_scroll: Scroll<ScrollHandle>,
    pub(crate) details_open: bool,
    pub(crate) regions: Regions,
    /// The pictures each view drew last: on screen, though a replayed view asks for nothing.
    /// The language the window's kept text was written in.
    locale: String,
    pub(crate) held: RefCell<HashMap<EntityId, Vec<Arc<RenderImage>>>>,
    _subs: Vec<Subscription>,
}

/// The parts of the window that scroll, each drawn by itself.
pub(crate) struct Regions {
    pub parts: Entity<Region>,
    pub atlas: Entity<Region>,
    pub inspector: Entity<Region>,
}

impl DropdownItem for Sort {
    type Value = Self;

    fn title(&self) -> SharedString {
        self.label().into()
    }

    fn value(&self) -> &Self {
        self
    }
}

impl CladeEditor {
    pub fn new(
        path: PathBuf,
        project: Option<PathBuf>,
        origin: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let find = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(rust_i18n::t!("Clade.Editor.FindPart").to_string())
        });
        let sort = cx
            .new(|cx| DropdownState::new(Sort::ALL.to_vec(), Some(IndexPath::new(0)), window, cx));
        let tile_size = cx.new(|_| {
            SliderState::new()
                .min(TILE.start)
                .max(TILE.end)
                .step(2.0)
                .default_value(Look::default().tile)
        });
        let columns = ResizableState::new(cx);
        let subs = vec![
            cx.subscribe(&find, |this, input, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    this.look.query = input.read(cx).text().to_string();
                    this.parts.scroll.0.scroll_to_item(0, ScrollStrategy::Top);
                    cx.notify();
                }
            }),
            cx.subscribe(&sort, |this, _, event: &DropdownEvent<Vec<Sort>>, cx| {
                let DropdownEvent::Confirm(Some(sort)) = event else {
                    return;
                };
                this.look.sort = *sort;
                this.remember(cx);
                cx.notify();
            }),
            cx.subscribe(&tile_size, |this, _, event: &SliderEvent, cx| {
                let SliderEvent::Change(value) = event;
                this.look.tile = value.end();
                this.remember(cx);
                cx.notify();
            }),
            cx.subscribe(&columns, |this, _, _: &ResizablePanelEvent, cx| {
                this.remember(cx)
            }),
            // The rows are laid out for the columns' widths.
            cx.observe(&columns, |_, _, cx| cx.notify()),
            cx.on_release(|this: &mut Self, cx| this.drop_pictures(cx)),
            cx.observe_global_in::<ui::Theme>(window, Self::language_changed),
        ];
        let regions = Regions {
            parts: Region::new(Self::parts_list, cx),
            atlas: Region::new(
                |this, model, window, cx| this.atlas_page(model, window, cx).into_any_element(),
                cx,
            ),
            inspector: Region::new(
                |this, model, window, cx| this.inspector(model, window, cx).into_any_element(),
                cx,
            ),
        };
        let mut this = Self {
            focus: cx.focus_handle(),
            path,
            saved_file: crate::saved::file(project.as_deref()),
            project,
            origin,
            doc: None,
            model: None,
            pictures: None,
            look: Look::default(),
            loading: None,
            measuring: None,
            _arrivals: None,
            job: None,
            asking: None,
            rebuilding: None,
            columns,
            saved: None,
            saving: None,
            active: true,
            viewport: None,
            find,
            sort,
            tile_size,
            parts: parts::Laid::default(),
            atlas: atlas::Laid::default(),
            levels_scroll: Default::default(),
            inspector_scroll: Default::default(),
            details_open: false,
            regions,
            locale: ui::locale().to_string(),
            held: RefCell::default(),
            _subs: subs,
        };
        this.read(window, cx);
        this.watch_build(window, cx);
        this
    }

    /// The plant's names and concerns are written when it is read, and the search field's hint when the window is
    /// made: a language switch writes them again.
    fn language_changed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if *ui::locale() == *self.locale {
            return;
        }
        self.locale = ui::locale().to_string();
        let hint = rust_i18n::t!("Clade.Editor.FindPart").to_string();
        self.find
            .update(cx, |input, cx| input.set_placeholder(hint, window, cx));
        self.read(window, cx);
        cx.notify();
    }

    // ── The plant ──

    /// Reads the plant's files again and describes them, in an editor task; the window keeps what it shows until
    /// then. What takes seconds (measuring it against the original) follows in a task of its own.
    pub(crate) fn read(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (path, project) = (self.path.clone(), self.project.clone());
        let remembered = self.saved.is_none().then(|| self.saved_file.clone());
        let handle = window.window_handle();
        self.loading = Some(cx.in_task(
            TaskDescription::new(
                rust_i18n::t!("Clade.Task.Open", name = self.name()).to_string(),
                TASKS,
                TaskDuration::Short,
            ),
            move |ctx| {
                ctx.set_phase(rust_i18n::t!("Clade.Phase.ReadFiles").to_string());
                let doc = Arc::new(Document::open(&path, project.as_deref()));
                for problem in &doc.problems {
                    tracing::warn!("clade editor: {problem}");
                }
                ctx.set_phase(rust_i18n::t!("Clade.Phase.Describe").to_string());
                let model = build(&doc).map(Arc::new);
                (doc, model, remembered.as_deref().map(Saved::read))
            },
            move |this, (doc, model, saved), cx| {
                this.loading = None;
                if let Some(saved) = saved {
                    saved.apply(&mut this.look);
                    this.saved = Some(saved);
                    // The controls stand where they were left (they need the window).
                    let (sort, size, look) =
                        (this.sort.clone(), this.tile_size.clone(), this.look.clone());
                    cx.defer(move |cx| {
                        _ = handle.update(cx, |_, window, cx| {
                            sort.update(cx, |s, cx| s.set_selected_value(&look.sort, window, cx));
                            size.update(cx, |s, cx| s.set_value(look.tile, window, cx));
                        });
                    });
                }
                this.take(doc, model, cx);
            },
        ));
    }

    /// Shows a plant as it was just read.
    fn take(&mut self, doc: Arc<Document>, model: Option<Arc<Model>>, cx: &mut Context<Self>) {
        self.drop_pictures(cx);
        let (arrived, arrivals) = smol::channel::bounded(1);
        self.pictures = model.is_some().then(|| {
            Pictures::new(doc.clone(), move || {
                // One waiting is enough: a redraw shows everything that has arrived.
                _ = arrived.try_send(());
            })
        });
        self._arrivals = Some(cx.spawn(async move |this, cx| {
            while arrivals.recv().await.is_ok() {
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    break;
                }
            }
        }));
        if let Some(model) = &model {
            self.look.fit(model);
        }
        (self.doc, self.model) = (Some(doc), model);
        self.atlas.lanes.clear();
        self.measure(cx);
        match (self.viewport.clone(), self.plant()) {
            (Some(viewport), Some(plant)) => viewport.update(cx, |v, cx| v.rebuilt(plant, cx)),
            _ => self.viewport = None,
        }
        self.changed(cx);
    }

    fn measure(&mut self, cx: &mut Context<Self>) {
        self.measuring = None;
        let (Some(doc), Some(model)) = (self.doc.clone(), self.model.clone()) else {
            return;
        };
        if model.original.is_none() || model.matches.iter().all(Option::is_some) {
            return;
        }
        let of = model.clone();
        self.measuring = Some(cx.in_task(
            TaskDescription::new(
                rust_i18n::t!("Clade.Task.Compare", name = self.name()).to_string(),
                TASKS,
                TaskDuration::Long,
            ),
            move |ctx| {
                ctx.set_phase(rust_i18n::t!("Clade.Phase.Compare").to_string());
                measure(&model, &doc)
            },
            move |this, measured, cx| {
                this.measuring = None;
                // Of the plant still shown (a reload starts its own).
                if this.model.as_ref().is_some_and(|now| Arc::ptr_eq(now, &of)) {
                    this.model = Some(Arc::new(measured));
                    cx.notify();
                }
            },
        ));
    }

    /// Frees the pictures' textures: they are the window's, not the pictures'.
    fn drop_pictures(&mut self, cx: &mut App) {
        self.held.borrow_mut().clear();
        for image in self.pictures.take().map(|p| p.close()).unwrap_or_default() {
            cx.drop_image(image, None);
        }
    }

    pub(crate) fn name(&self) -> String {
        self.path
            .file_stem()
            .map_or_else(|| "Clade".into(), |n| n.to_string_lossy().into_owned())
    }

    /// What the viewport draws; `None` outside a project or for a plant with no geometry.
    fn plant(&self) -> Option<Plant> {
        let doc = self.doc.as_ref()?;
        let bounds = doc.bounds?;
        Some(Plant {
            project: doc.root.clone()?,
            mesh: crate::preview::mesh_beside(&relative(doc.root.as_deref()?, &doc.path)?),
            radius: bounds.crown_radius(),
            height: bounds.height(),
        })
    }

    // ── Its build ──

    pub(crate) fn build_state(&self) -> Build {
        Build::of(self.doc.as_deref(), self.job.as_ref())
    }

    /// Asks once a second, while the tab is in front, how the plant's build stands, and reads the plant again when
    /// one ends. The answer is copied off the UI thread.
    fn watch_build(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.asking = Some(cx.spawn_in(window, async move |this, cx| {
            loop {
                let Ok(plant) = this.read_with(cx, |this, _| this.active.then(|| this.name()))
                else {
                    break;
                };
                if let Some(plant) = plant {
                    let job = cx
                        .background_executor()
                        .spawn(async move { clade_job::snapshot(&plant) })
                        .await;
                    if this
                        .update_in(cx, |this, window, cx| this.take_job(job, window, cx))
                        .is_err()
                    {
                        break;
                    }
                }
                cx.background_executor().timer(JOB_TICK).await;
            }
        }));
    }

    pub(crate) fn take_job(
        &mut self,
        job: Option<CookJob>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let working = |job: &Option<CookJob>| {
            job.as_ref()
                .is_some_and(|j| matches!(j.state, State::Queued | State::Running))
        };
        let ended = working(&self.job) && job.as_ref().is_some_and(|j| j.state == State::Done);
        let before = self.build_state();
        self.job = job;
        if ended {
            self.read(window, cx);
        }
        if before != self.build_state() {
            cx.notify();
        }
    }

    pub(crate) fn can_rebuild(&self) -> bool {
        self.doc
            .as_ref()
            .is_some_and(|d| d.source.is_some() && d.root.is_some())
            && !self.build_state().working()
            && self.rebuilding.is_none()
    }

    fn rebuild(&mut self, cx: &mut Context<Self>) {
        let Some((project, source)) = self
            .doc
            .as_ref()
            .and_then(|d| Some((d.root.clone()?, d.source.as_ref()?.info.path.clone())))
        else {
            return;
        };
        self.rebuilding = Some(cx.in_task(
            TaskDescription::new(
                rust_i18n::t!("Clade.Task.Rebuild", name = self.name()).to_string(),
                TASKS,
                TaskDuration::Short,
            ),
            move |ctx| {
                ctx.set_phase(rust_i18n::t!("Clade.Phase.Queue").to_string());
                meshes_component::clade_prepare::rebuild(&project, &source).map(drop)
            },
            |this, queued, cx| {
                this.rebuilding = None;
                if let Err(why) = queued {
                    tracing::error!("clade editor: the rebuild did not start: {why}");
                }
                cx.notify();
            },
        ));
        cx.notify();
    }

    // ── What is shown ──

    /// Changes what is shown: every part of the window follows from here.
    pub(crate) fn act(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut Look, &Model)) {
        let Some(model) = self.model.clone() else {
            return;
        };
        let before = self.look.clone();
        change(&mut self.look, &model);
        if before.selection != self.look.selection {
            self.reveal(cx);
        }
        if (before.tab, before.compare) != (self.look.tab, self.look.compare) {
            self.remember(cx);
        }
        self.changed(cx);
    }

    /// Scrolls the lists to what was just selected in one of them.
    fn reveal(&mut self, _cx: &mut Context<Self>) {
        self.parts.reveal = true;
        self.atlas.reveal = self.look.tab == Tab::Atlas;
        if let crate::look::Selection::Block { level, .. } = self.look.selection {
            self.levels_scroll.0.scroll_to_item(level);
        }
        self.inspector_scroll.0.set_offset(Point::default());
    }

    /// Hands the viewport what it should show.
    fn changed(&mut self, cx: &mut Context<Self>) {
        if let (Some(viewport), Some(shown)) = (self.viewport.clone(), self.shown()) {
            let visible = self.active && self.look.tab == Tab::Viewport;
            viewport.update(cx, |v, cx| {
                v.set_visible(visible, cx);
                v.show(shown, cx);
            });
        }
        cx.notify();
    }

    fn shown(&self) -> Option<Shown> {
        let model = self.model.as_ref()?;
        let part = self.look.block(model).map(|b| model.blocks[b].prototype);
        Some(Shown {
            compare: self.look.compared(model),
            only: part.filter(|_| self.look.only),
            highlight: part.filter(|_| self.look.highlight),
            from: self.look.metres(),
        })
    }

    /// The viewport, made when it is first looked at. Not under test: it needs a GPU.
    pub(crate) fn viewport(&mut self, cx: &mut Context<Self>) -> Option<Entity<Viewport>> {
        if self.viewport.is_none() && !cfg!(test) {
            let (plant, shown, origin) = (self.plant()?, self.shown()?, self.origin);
            let viewport = cx.new(|cx| Viewport::new(plant, shown, origin, cx));
            self._subs
                .push(cx.subscribe(&viewport, |this, _, _: &Turned, cx| {
                    // Only the difference picture is of a side.
                    if this.look.compare == Compare::Difference {
                        cx.notify();
                    }
                }));
            self.viewport = Some(viewport);
        }
        self.viewport.clone()
    }

    // ── What is remembered ──

    /// The left and right columns' widths and the middle's, pixels.
    pub(crate) fn widths(&self, cx: &App) -> (f32, f32, f32) {
        let saved = self.saved.clone().unwrap_or_default();
        match self.columns.read(cx).sizes()[..] {
            [left, centre, right] if f32::from(left) >= LEFT.1.start => {
                (left.into(), centre.into(), right.into())
            }
            _ => (saved.left, CENTRE_MIN, saved.right),
        }
    }

    /// Writes the layout once it has stopped changing, in an editor task.
    pub(crate) fn remember(&mut self, cx: &mut Context<Self>) {
        self.saving = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(SAVE_DELAY).await;
            _ = this.update(cx, |this, cx| {
                this.saving = None;
                let (left, _, right) = this.widths(cx);
                let now = Saved::of(&this.look, left, right);
                if this.saved.as_ref() == Some(&now) {
                    return;
                }
                this.saved = Some(now.clone());
                let file = this.saved_file.clone();
                let write = TaskDescription::new(
                    rust_i18n::t!("Clade.Task.SaveLayout").to_string(),
                    TASKS,
                    TaskDuration::Short,
                );
                cx.in_task(
                    write,
                    move |_| now.write(&file),
                    |_, written, _| {
                        if let Err(why) = written {
                            tracing::warn!("clade editor: the layout was not saved: {why}");
                        }
                    },
                )
                .detach();
            });
        }));
    }

    // ── The frame ──

    fn toolbar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let state = self.build_state();
        let failed = matches!(state, Build::Failed(_));
        let has_original = self.model.as_ref().is_some_and(|m| m.original.is_some());
        let compare = self
            .model
            .as_ref()
            .map_or(self.look.compare, |m| self.look.compared(m));
        let comparing = self.model.is_some() && self.look.tab == Tab::Viewport;
        let modes = ButtonGroup::new("clade-compare")
            .outline()
            .small()
            .children(Compare::ALL.map(|mode| {
                let button = Button::new(mode.key())
                    .label(mode.label())
                    .selected(mode == compare);
                if has_original || mode == Compare::Clade {
                    button
                } else {
                    button
                        .disabled(true)
                        .tooltip(rust_i18n::t!("Clade.Editor.NoOriginal").to_string())
                }
            }));
        h_flex()
            .flex_none()
            .w_full()
            .min_h(px(44.0))
            .px_3()
            .py_1p5()
            .gap_3()
            .items_center()
            .border_b_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex_none()
                    .max_w(px(220.0))
                    .truncate()
                    .font_semibold()
                    .child(self.name()),
            )
            .when(comparing, |bar| {
                bar.child(div().flex_none().child(modes.on_click(cx.listener(
                    |this, picked: &Vec<usize>, _, cx| {
                        if let Some(mode) = picked.first().and_then(|&i| Compare::ALL.get(i)) {
                            this.act(cx, |look, _| look.compare_by(*mode));
                        }
                    },
                ))))
                .child(
                    div()
                        .flex_none()
                        .debug_selector(|| "highlight".into())
                        .child(
                            toggle(
                                "clade-highlight",
                                rust_i18n::t!("Clade.Editor.Highlight").to_string(),
                                self.look.highlight && !self.look.only,
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| {
                                    this.press(window, cx, Look::toggle_highlight)
                                },
                            )),
                        ),
                )
                .child(
                    div().flex_none().debug_selector(|| "only".into()).child(
                        toggle(
                            "clade-only",
                            rust_i18n::t!("Clade.Editor.OnlyThis").to_string(),
                            self.look.only,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.press(window, cx, Look::toggle_only)
                        })),
                    ),
                )
            })
            .child(div().flex_1())
            .child(
                h_flex()
                    .id("clade-build")
                    .min_w_0()
                    .gap_1p5()
                    .items_center()
                    .text_sm()
                    .text_color(if failed {
                        theme.danger
                    } else {
                        theme.muted_foreground
                    })
                    .when(state.working(), |line| line.child(Spinner::new().xsmall()))
                    .child(div().min_w_0().truncate().child(state.text()))
                    .when(failed, |line| {
                        line.tooltip(|window, cx| {
                            ui::tooltip::Tooltip::new(
                                rust_i18n::t!("Clade.Editor.SeeProblems").to_string(),
                            )
                            .build(window, cx)
                        })
                    }),
            )
            .child(
                div().flex_none().child(
                    Button::new("clade-rebuild")
                        .label(rust_i18n::t!("Clade.Editor.Rebuild").to_string())
                        .small()
                        .primary()
                        .disabled(!self.can_rebuild())
                        .tooltip(rust_i18n::t!("Clade.Editor.RebuildTip").to_string())
                        .on_click(cx.listener(|this, _, _, cx| this.rebuild(cx))),
                ),
            )
    }

    /// Presses a toggle that needs a selected part, or says so.
    fn press(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        toggle: fn(&mut Look) -> bool,
    ) {
        let mut took = true;
        self.act(cx, |look, _| took = toggle(look));
        if !took {
            window.push_notification(
                Notification::info(rust_i18n::t!("Clade.Editor.PickFirst").to_string()),
                cx,
            );
        }
    }

    /// What stands in the window while there is no plant to show.
    fn nothing(&self, cx: &App) -> AnyElement {
        let theme = cx.theme();
        let page = v_flex()
            .flex_1()
            .size_full()
            .items_center()
            .justify_center()
            .gap_2()
            .px_6()
            .text_center()
            .text_color(theme.muted_foreground);
        let Some(doc) = &self.doc else {
            return page
                .child(Spinner::new())
                .child(rust_i18n::t!("Clade.Words.Reading").to_string())
                .into_any_element();
        };
        let unread: Vec<String> = doc
            .problems
            .iter()
            .filter_map(|p| {
                Path::new(p.split_once(": ")?.0)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
            })
            .collect();
        page.child(
            Icon::new(IconName::TriangleAlert)
                .large()
                .text_color(theme.warning),
        )
        .child(
            div()
                .text_color(theme.foreground)
                .font_semibold()
                .child(rust_i18n::t!("Clade.Editor.CantShow").to_string()),
        )
        .child(if unread.is_empty() {
            rust_i18n::t!("Clade.Editor.NothingToShow").to_string()
        } else {
            rust_i18n::t!("Clade.Editor.Damaged", files = unread.join(", ")).to_string()
        })
        .into_any_element()
    }
}

/// A toolbar toggle.
fn toggle(id: &'static str, label: String, on: bool) -> Button {
    Button::new(id).label(label).small().outline().selected(on)
}

/// `path` within the project, as a level names a file.
fn relative(project: &Path, path: &Path) -> Option<String> {
    Some(
        path.strip_prefix(project)
            .ok()?
            .to_string_lossy()
            .replace('\\', "/"),
    )
}

impl Panel for CladeEditor {
    fn panel_name(&self) -> &'static str {
        "clade_editor"
    }

    fn tab_name(&self, _cx: &App) -> Option<SharedString> {
        Some(self.name().into())
    }

    fn tab_icon(&self, _cx: &App) -> Option<IconName> {
        Some(IconName::Tree)
    }

    fn panel_file_path(&self, _cx: &App) -> Option<PathBuf> {
        Some(self.path.clone())
    }

    fn title(&self, _window: &Window, _cx: &App) -> AnyElement {
        self.name().into_any_element()
    }

    /// The tab came to the front or went behind another: a hidden one draws nothing and asks nothing.
    fn set_active(&mut self, active: bool, _window: &mut Window, cx: &mut App) {
        self.active = active;
        if let Some(viewport) = self.viewport.clone() {
            let visible = active && self.look.tab == Tab::Viewport;
            viewport.update(cx, |v, cx| v.set_visible(visible, cx));
        }
    }
}

impl EventEmitter<PanelEvent> for CladeEditor {}

impl Focusable for CladeEditor {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for CladeEditor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.let_go(cx.entity_id());
        if self.look.tab != Tab::Atlas {
            self.let_go(self.regions.atlas.entity_id());
        }
        for image in self
            .pictures
            .as_ref()
            .map(Pictures::retired)
            .unwrap_or_default()
        {
            cx.drop_image(image, Some(window));
        }
        let body = match self.model.clone() {
            None => self.nothing(cx),
            Some(model) => {
                let saved = self.saved.clone().unwrap_or_default();
                let border = cx.theme().border;
                let column = |width: f32, range: &std::ops::Range<f32>| {
                    resizable_panel()
                        .size(px(width))
                        .size_range(px(range.start)..px(range.end))
                };
                h_resizable("clade-columns")
                    .state(self.columns.clone())
                    .child(column(saved.left, &LEFT.1).child(self.parts_column(&model, cx)))
                    .child(
                        resizable_panel()
                            .size_range(px(CENTRE_MIN)..Pixels::MAX)
                            .child(self.centre(&model, window, cx)),
                    )
                    .child(
                        column(saved.right, &RIGHT.1).child(
                            div()
                                .size_full()
                                .border_l_1()
                                .border_color(border)
                                .child(Region::view(&self.regions.inspector)),
                        ),
                    )
                    .into_any_element()
            }
        };
        v_flex()
            .size_full()
            .track_focus(&self.focus)
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .text_sm()
            .child(self.toolbar(cx))
            .child(div().flex_1().min_h_0().w_full().child(body))
    }
}

/// A model as part of a list's key: the same one, not an equal one.
pub(crate) struct Same(pub Arc<Model>);

impl PartialEq for Same {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Rows of different heights and their list's state, made again only when `key` changes.
pub(crate) struct Rows<K, L> {
    key: Option<K>,
    pub list: Rc<L>,
    pub sizes: Rc<Vec<Size<Pixels>>>,
    pub scroll: Scroll<VirtualListScrollHandle>,
    /// Scroll to the selection at the next draw.
    pub reveal: bool,
}

impl<K, L: Default> Default for Rows<K, L> {
    fn default() -> Self {
        Self {
            key: None,
            list: Rc::default(),
            sizes: Rc::default(),
            scroll: (VirtualListScrollHandle::new(), ScrollbarState::default()),
            reveal: false,
        }
    }
}

impl<K: PartialEq, L> Rows<K, L> {
    /// Lays the list out for `key` unless it already is: the rows, and each one's height.
    pub fn lay(&mut self, key: K, rows: impl FnOnce() -> (L, Vec<f32>)) {
        if self.key.as_ref() != Some(&key) {
            let (list, heights) = rows();
            self.list = Rc::new(list);
            self.sizes = Rc::new(heights.into_iter().map(|h| size(px(0.0), px(h))).collect());
            self.key = Some(key);
        }
    }
}
