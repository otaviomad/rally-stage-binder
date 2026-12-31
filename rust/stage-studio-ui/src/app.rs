use crate::jobs::{JobEvent, JobOutcome, JobRequest, RunningJob, spawn_job};
use crate::queue::{Direction, Phase, Queue, Row};
use crate::settings_modal::Preferences;
use crate::state::{StageItem, StudioCatalog, now_hms};
use crate::theme::{self, Palette};
use StageStatus::{BuiltLocally, IncompleteInstall, Installed, NotExportedHere, NotSupported};
use acr_builder::MaintenanceReport;
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::{Theme, ThemeMode, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Context, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement,
    KeyDownEvent, ParentElement, Render, Styled, Subscription, Window, div, px,
};
use stage_core::config::StageStatus;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::TryRecvError;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveModal {
    None,
    AlphaNotice,
    Settings,
    Maintenance,
    SettingsMaintenance,
    Export,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatusTone {
    Normal,
    Ok,
    Warn,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Filter {
    All,
    Installed,
    Built,
    Ready,
}

impl Filter {
    pub(crate) const ALL: [Self; 4] = [Self::All, Self::Installed, Self::Built, Self::Ready];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::All => "All states",
            Self::Installed => "In ACR",
            Self::Built => "Built",
            Self::Ready => "Ready",
        }
    }

    fn includes(self, status: StageStatus) -> bool {
        match self {
            Self::All => true,
            Self::Installed => status == Installed,
            Self::Built => status == BuiltLocally,
            Self::Ready => status == NotExportedHere,
        }
    }
}

pub(crate) struct StageStudioApp {
    pub(crate) catalog: StudioCatalog,
    pub(crate) selected_location: Option<String>,
    pub(crate) selected_slug: Option<String>,
    pub(crate) search_input: Entity<InputState>,
    pub(crate) search_query: String,
    pub(crate) filter: Filter,
    pub(crate) queue: Queue,
    directions: HashMap<String, Direction>,
    pub(crate) details_open: bool,
    pub(crate) expanded_metrics: Option<String>,
    pub(crate) active_modal: ActiveModal,
    system_mode: ThemeMode,
    pub(crate) prefs: Preferences,
    pub(crate) draft: Preferences,
    pub(crate) wrcg_input: Entity<InputState>,
    pub(crate) acr_input: Entity<InputState>,
    pub(crate) profile_input: Entity<InputState>,
    pub(crate) workers_draft: usize,
    pub(crate) advanced_open: bool,
    pub(crate) settings_error: Option<String>,
    pub(crate) settings_scan: Option<&'static str>,
    pub(crate) maintenance_notice: Option<(StatusTone, String)>,
    pub(crate) latest_report: Option<MaintenanceReport>,
    pub(crate) active_job: Option<RunningJob>,
    job_started: Option<Instant>,
    last_poll_at: Option<Instant>,
    pub(crate) job_elapsed: Duration,
    pub(crate) status_text: String,
    pub(crate) status_tone: StatusTone,
    pub(crate) log_open: bool,
    pub(crate) logs: Vec<String>,
    pub(crate) last_log_file: Option<PathBuf>,
    focus: FocusHandle,
    dialog_focus: FocusHandle,
    previous_modal: ActiveModal,
    previous_focus: Option<FocusHandle>,
    _subscriptions: Vec<Subscription>,
}

impl StageStudioApp {
    pub(crate) fn new(root: PathBuf, window: &mut Window, cx: &mut Context<'_, Self>) -> Self {
        let catalog = StudioCatalog::load(root);
        let prefs = Preferences::load(&catalog);
        let selected_slug = catalog
            .stages
            .iter()
            .find(|s| !s.reverse)
            .map(|s| s.base_key.clone());
        let search_input = cx.new(|cx| InputState::new(window, cx).placeholder("Search stages"));
        let wrcg_input = cx.new(|cx| InputState::new(window, cx));
        let acr_input = cx.new(|cx| InputState::new(window, cx));
        let profile_input = cx.new(|cx| InputState::new(window, cx));
        let mut subscriptions = vec![
            cx.observe_window_appearance(window, |this, window, cx| {
                this.system_mode = window.appearance().into();
                cx.notify();
            }),
            cx.subscribe(&search_input, |this, input, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    this.search_query = input.read(cx).value().trim().to_lowercase();
                    this.ensure_valid_selection();
                    cx.notify();
                }
            }),
        ];
        for input in [&wrcg_input, &acr_input, &profile_input] {
            subscriptions.push(cx.subscribe(input, |this, _, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    this.settings_error = None;
                    this.settings_scan = None;
                    cx.notify();
                }
            }));
        }
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let view = cx.weak_entity();
        window.on_window_should_close(cx, move |_, cx| {
            view.update(cx, |this, cx| {
                if this.is_busy() {
                    this.active_modal = if this.queue.phase == Phase::Running {
                        ActiveModal::Export
                    } else {
                        ActiveModal::Maintenance
                    };
                    cx.notify();
                    return false;
                }
                true
            })
            .unwrap_or(true)
        });
        Self {
            workers_draft: prefs.workers(&catalog),
            catalog,
            selected_location: None,
            selected_slug,
            search_input,
            search_query: String::new(),
            filter: Filter::All,
            queue: Queue::default(),
            directions: HashMap::new(),
            details_open: false,
            expanded_metrics: None,
            active_modal: ActiveModal::AlphaNotice,
            system_mode: window.appearance().into(),
            draft: prefs.clone(),
            prefs,
            wrcg_input,
            acr_input,
            profile_input,
            advanced_open: false,
            settings_error: None,
            settings_scan: None,
            maintenance_notice: None,
            latest_report: None,
            active_job: None,
            job_started: None,
            last_poll_at: None,
            job_elapsed: Duration::ZERO,
            status_text: String::new(),
            status_tone: StatusTone::Normal,
            log_open: false,
            logs: Vec::new(),
            last_log_file: None,
            focus,
            dialog_focus: cx.focus_handle(),
            previous_modal: ActiveModal::None,
            previous_focus: None,
            _subscriptions: subscriptions,
        }
    }

    fn theme_mode(&self) -> ThemeMode {
        let prefs = match self.active_modal {
            ActiveModal::Settings | ActiveModal::SettingsMaintenance => &self.draft,
            _ => &self.prefs,
        };
        prefs.theme.resolve(self.system_mode)
    }

    pub(crate) fn colors(&self) -> Palette {
        theme::palette(self.theme_mode())
    }
    pub(crate) fn is_busy(&self) -> bool {
        self.active_job.is_some()
    }

    pub(crate) fn aggregate_status(&self, stage: &StageItem) -> StageStatus {
        let Some(other) = stage
            .partner_slug
            .as_deref()
            .and_then(|s| self.catalog.stage(s))
        else {
            return stage.status;
        };
        match (stage.status, other.status) {
            (IncompleteInstall, _) | (_, IncompleteInstall) => IncompleteInstall,
            (Installed, _) | (_, Installed) => Installed,
            (BuiltLocally, _) | (_, BuiltLocally) => BuiltLocally,
            (NotSupported, NotSupported) => NotSupported,
            _ => NotExportedHere,
        }
    }

    fn visible(&self, stage: &StageItem) -> bool {
        !stage.reverse
            && self
                .selected_location
                .as_ref()
                .is_none_or(|loc| *loc == stage.rally_code)
            && (self.filter == Filter::All || self.filter.includes(self.aggregate_status(stage)))
            && (self.search_query.is_empty()
                || [
                    stage.display_name.as_str(),
                    &stage.slug,
                    &stage.rally_name,
                    &stage.rally_code,
                    &stage.ss_code,
                    &stage.surface,
                    stage.partner_slug.as_deref().unwrap_or_default(),
                ]
                .iter()
                .any(|field| field.to_lowercase().contains(&self.search_query)))
    }

    pub(crate) fn filtered_stages(&self) -> Vec<&StageItem> {
        self.catalog
            .stages
            .iter()
            .filter(|s| self.visible(s))
            .collect()
    }

    pub(crate) fn ensure_valid_selection(&mut self) {
        if !self.selected_stage().is_some_and(|s| self.visible(s)) {
            self.selected_slug = self
                .catalog
                .stages
                .iter()
                .find(|s| self.visible(s))
                .map(|s| s.base_key.clone());
        }
    }

    pub(crate) fn selected_stage(&self) -> Option<&StageItem> {
        self.catalog.stage(self.selected_slug.as_deref()?)
    }

    pub(crate) fn direction(&self, stage: &StageItem) -> Direction {
        if stage.partner_slug.is_none() {
            return Direction::Forward;
        }
        self.queue
            .direction(&stage.base_key)
            .or_else(|| self.directions.get(&stage.base_key).copied())
            .unwrap_or(Direction::Both)
    }

    pub(crate) fn set_direction(
        &mut self,
        key: &str,
        direction: Direction,
        cx: &mut Context<'_, Self>,
    ) {
        if self.is_busy() {
            return;
        }
        let Some(stage) = self.catalog.stage(key) else {
            return;
        };
        if stage.partner_slug.is_none() {
            return;
        }
        self.directions.insert(key.to_owned(), direction);
        self.queue.set_direction(stage, direction);
        cx.notify();
    }

    pub(crate) fn refresh_status(&mut self, cx: &mut Context<'_, Self>) {
        if self.is_busy() {
            return;
        }
        self.catalog = StudioCatalog::load(self.catalog.root.clone());
        self.ensure_valid_selection();
        cx.notify();
    }

    pub(crate) fn convert_reason(&self) -> Option<&'static str> {
        if self.is_busy() {
            Some("Wait for the current job to finish.")
        } else if self.queue.len() > 0 {
            Some("A queue is active. Add stages to it, or clear the queue to convert individually.")
        } else if !self.catalog.installs_valid {
            Some("Set up both game folders in Settings to convert a stage.")
        } else {
            None
        }
    }

    pub(crate) fn toggle_queue(&mut self, key: &str, cx: &mut Context<'_, Self>) {
        if self.is_busy() {
            return;
        }
        if let Some(stage) = self.catalog.stage(key) {
            self.queue.toggle(stage, self.direction(stage));
            cx.notify();
        }
    }

    pub(crate) fn clear_queue(&mut self, cx: &mut Context<'_, Self>) {
        if self.is_busy() {
            return;
        }
        self.queue = Queue::default();
        cx.notify();
    }

    pub(crate) fn review_single(&mut self, cx: &mut Context<'_, Self>) {
        if self.convert_reason().is_some() {
            return;
        }
        if let Some(stage) = self.selected_stage() {
            let row = Row::new(stage, self.direction(stage));
            self.queue.single(row);
            self.active_modal = ActiveModal::Export;
            cx.notify();
        }
    }

    pub(crate) fn review_queue(&mut self, cx: &mut Context<'_, Self>) {
        self.queue.review();
        self.active_modal = ActiveModal::Export;
        cx.notify();
    }

    pub(crate) fn close_modal(&mut self, cx: &mut Context<'_, Self>) {
        match self.active_modal {
            ActiveModal::Export => self.queue.dismiss(),
            ActiveModal::Maintenance | ActiveModal::SettingsMaintenance => {
                return self.close_maintenance_modal(cx);
            }
            _ => {}
        }
        self.active_modal = ActiveModal::None;
        cx.notify();
    }

    pub(crate) fn start_export(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) {
        if self.is_busy()
            || self.queue.rows().is_empty()
            || (self.queue.phase == Phase::Results && self.queue.failed() == 0)
        {
            return;
        }
        if !self.catalog.installs_valid {
            self.open_settings_modal(window, cx);
            return;
        }
        let lengths: Vec<(String, Option<f64>)> = self
            .queue
            .variants()
            .map(|v| {
                let km = self
                    .catalog
                    .stage(&v.slug)
                    .and_then(|s| s.route.length_km());
                (v.slug.clone(), km)
            })
            .collect();
        for (slug, km) in lengths {
            self.queue.set_variant_length(&slug, km);
        }
        self.queue.begin();
        self.expanded_metrics = None;
        let items = self
            .queue
            .rows()
            .iter()
            .flat_map(|row| {
                row.variants.iter().map(|variant| {
                    let direction = if variant.reverse {
                        "Reverse"
                    } else {
                        "Forward"
                    };
                    (variant.slug.clone(), format!("{} ({direction})", row.title))
                })
            })
            .collect();
        let request = JobRequest::Export {
            items,
            workers: self.prefs.workers(&self.catalog),
            install: self.queue.install,
            keep_wrcg: self.prefs.keep_wrcg,
        };
        self.start_background_job(request, window, cx);
    }

    pub(crate) fn start_background_job(
        &mut self,
        req: JobRequest,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        if self.is_busy() {
            return;
        }
        self.status_text = req.initial_phase();
        self.maintenance_notice = None;
        self.status_tone = StatusTone::Normal;
        let now = Instant::now();
        self.job_started = Some(now);
        self.last_poll_at = Some(now);
        self.job_elapsed = Duration::ZERO;
        self.logs.clear();
        self.log_open = false;
        let job = spawn_job(self.catalog.root.clone(), req);
        self.last_log_file.clone_from(&job.log_file);
        self.active_job = Some(job);
        cx.notify();
        cx.spawn_in(window, async move |view, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(40))
                    .await;
                if !matches!(
                    view.update_in(cx, |this, _, cx| this.poll_job(cx)),
                    Ok(true)
                ) {
                    break;
                }
            }
        })
        .detach();
    }

    pub(crate) fn push_log(&mut self, msg: &str) {
        self.logs.push(format!("[{}] {msg}", now_hms()));
    }

    fn poll_job(&mut self, cx: &mut Context<'_, Self>) -> bool {
        let Some(job) = &self.active_job else {
            return false;
        };
        let now = Instant::now();
        let dt_secs = self
            .last_poll_at
            .replace(now)
            .map_or(0.0, |prev| now.duration_since(prev).as_secs_f64());
        let reduce_motion = cx.reduce_motion();
        let before = self.job_elapsed.as_secs();
        if let Some(started) = self.job_started {
            self.job_elapsed = started.elapsed();
        }
        let mut changed = self.job_elapsed.as_secs() != before;
        let (outcome, message) = loop {
            match job.rx.try_recv() {
                Ok(JobEvent::Log(line)) => self.logs.push(line),
                Ok(JobEvent::Phase(phase)) => self.status_text = phase,
                Ok(JobEvent::Progress { slug, event }) => {
                    self.queue.apply_progress(&slug, event, now);
                }
                Ok(JobEvent::Report(report)) => self.latest_report = Some(report),
                Ok(JobEvent::Variant { slug, outcome }) => self.queue.update(&slug, outcome),
                Ok(JobEvent::Finished { outcome, message }) => break (outcome, message),
                Err(TryRecvError::Disconnected) => {
                    break (JobOutcome::Failed, "Worker stopped unexpectedly.".into());
                }
                Err(TryRecvError::Empty) => {
                    if self.queue.phase == Phase::Running {
                        changed |= self.queue.tick_progress(now, dt_secs, reduce_motion);
                    }
                    if changed {
                        cx.notify();
                    }
                    return true;
                }
            }
            changed = true;
        };
        self.active_job = None;
        self.job_started = None;
        self.last_poll_at = None;
        let exporting = self.queue.phase == Phase::Running;
        if exporting {
            self.queue.finish(&message);
        }
        self.status_text = message;
        self.status_tone = match outcome {
            JobOutcome::Succeeded => StatusTone::Ok,
            JobOutcome::NeedsAttention => StatusTone::Warn,
            JobOutcome::Failed => StatusTone::Error,
        };
        if !exporting {
            self.maintenance_notice = Some((self.status_tone, self.status_text.clone()));
        }
        self.refresh_status(cx);
        false
    }

    fn handle_key(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        let stroke = &event.keystroke;
        match stroke.key.as_str() {
            "escape" if self.active_modal != ActiveModal::None => self.close_modal(cx),
            "f" if stroke.modifiers.control && self.active_modal == ActiveModal::None => {
                window.focus(&self.search_input.focus_handle(cx), cx);
            }
            "tab" if self.active_modal != ActiveModal::None => {
                if stroke.modifiers.shift {
                    window.focus_prev(cx);
                } else {
                    window.focus_next(cx);
                }
                if !self.dialog_focus.contains_focused(window, cx) {
                    window.focus(&self.dialog_focus, cx);
                }
            }
            _ => return,
        }
        cx.stop_propagation();
        window.prevent_default();
    }

    fn sync_modal_focus(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) {
        if self.previous_modal == self.active_modal {
            return;
        }
        if self.active_modal == ActiveModal::None {
            let target = self
                .previous_focus
                .take()
                .unwrap_or_else(|| self.focus.clone());
            window.focus(&target, cx);
        } else {
            if self.previous_modal == ActiveModal::None {
                self.previous_focus = window.focused(cx);
            }
            window.focus(&self.dialog_focus, cx);
        }
        self.previous_modal = self.active_modal;
    }
}

impl Render for StageStudioApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
        self.sync_modal_focus(window, cx);
        let mode = self.theme_mode();
        if Theme::global(cx).mode != mode {
            Theme::change(mode, Some(window), cx);
        }
        let current = Theme::global(cx);
        if current.font_family.as_str() != theme::UI
            || current.radius != px(0.)
            || current.radius_lg != px(0.)
        {
            Theme::update(cx, |t| {
                t.font_family = theme::UI.into();
                t.mono_font_family = theme::MONO.into();
                t.radius = px(0.);
                t.radius_lg = px(0.);
            });
        }
        let p = self.colors();
        let root = v_flex()
            .relative()
            .size_full()
            .track_focus(&self.focus)
            .capture_key_down(cx.listener(Self::handle_key))
            .bg(p.floor)
            .text_color(p.ink)
            .font_family(theme::UI)
            .text_size(px(14.))
            .line_height(px(18.))
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_none()
                    .border_b_2()
                    .border_color(p.border)
                    .child(theme::tape(p, 8.)),
            )
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .items_stretch()
                    .child(self.render_left_pane(cx))
                    .child(Self::render_center_pane(cx))
                    .child(self.render_right_pane(window, cx)),
            );
        let dialog = match self.active_modal {
            ActiveModal::None => return root,
            ActiveModal::AlphaNotice => self.render_alpha_notice(cx).into_any_element(),
            ActiveModal::Settings => self.render_settings_modal(cx).into_any_element(),
            ActiveModal::Maintenance | ActiveModal::SettingsMaintenance => {
                self.render_maintenance_modal(cx).into_any_element()
            }
            ActiveModal::Export => self.render_export_modal(cx).into_any_element(),
        };
        root.child(
            div()
                .absolute()
                .inset_0()
                .occlude()
                .tab_group()
                .track_focus(&self.dialog_focus)
                .child(dialog),
        )
    }
}
