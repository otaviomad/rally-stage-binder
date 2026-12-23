use crate::jobs::{JobEvent, JobRequest, RunningJob, spawn_job};
use crate::state::{
    SortColumn, SortDir, StageItem, StudioCatalog, default_acr_profile, format_elapsed, now_hms,
    open_logs_folder, scan_repair_journals,
};
use crate::theme;
use acr_builder::MaintenanceReport;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::progress::Progress;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Disableable as _, Sizable as _, Size, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use stage_core::config::StageStatus;
use stage_core::{InstallsConfig, WorkerBudget, find_game_installs};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MAX_LOG_LINES: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveModal {
    None,
    Settings,
    Maintenance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusTone {
    Normal,
    Ok,
    Warn,
    Error,
}

pub struct StageStudioApp {
    catalog: StudioCatalog,
    selected_location: Option<String>, // None = All Rallies
    selected_slug: Option<String>,
    search_input: Entity<InputState>,
    search_query: String,
    sort_col: SortColumn,
    sort_dir: SortDir,

    // Modals & settings form state
    active_modal: ActiveModal,
    wrcg_input: Entity<InputState>,
    acr_input: Entity<InputState>,
    profile_input: Entity<InputState>,
    workers_draft: usize,
    install_after_export_draft: bool,
    settings_error: Option<String>,

    // Maintenance state
    latest_report: Option<MaintenanceReport>,
    selected_repair_id: Option<String>,

    // Background job & footer log state
    active_job: Option<RunningJob>,
    job_started: Option<Instant>,
    job_elapsed: Duration,
    progress_value: f32,
    status_text: String,
    status_tone: StatusTone,
    log_open: bool,
    logs: Vec<String>,
    last_log_file: Option<PathBuf>,
    _subscriptions: Vec<Subscription>,
}

impl StageStudioApp {
    pub fn new(root: PathBuf, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let catalog = StudioCatalog::load(root);
        let selected_slug = catalog.stages.first().map(|s| s.slug().to_string());
        let selected_repair_id = catalog
            .repair_journals
            .first()
            .map(|j| j.repair_id.clone());

        let search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Filter stages, surface, status…"));
        let wrcg_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Path to WRC Generations installation")
                .default_value(catalog.installs.wrcg.display().to_string())
        });
        let acr_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Path to Assetto Corsa Rally installation")
                .default_value(catalog.installs.acr.display().to_string())
        });
        let profile_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Path to ACR Saved/Paks folder")
                .default_value(catalog.installs.resolved_profile().display().to_string())
        });

        let search_sub = cx.subscribe(&search_input, |this, input, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                this.search_query = input.read(cx).value().to_string();
                this.ensure_valid_selection();
                cx.notify();
            }
        });

        let initial_status = if catalog.installs_valid {
            format!(
                "Ready · {} stage(s) configured · {} installed in ACR",
                catalog.stages.len(),
                catalog.total_installed()
            )
        } else {
            "Configure WRC Generations and Assetto Corsa Rally paths in Settings.".into()
        };
        let initial_tone = if catalog.installs_valid {
            StatusTone::Normal
        } else {
            StatusTone::Warn
        };
        let initial_modal = if catalog.installs_valid {
            ActiveModal::None
        } else {
            ActiveModal::Settings
        };

        let workers_draft = catalog.installs.workers.clamp(1, 64);
        let install_after_export_draft = catalog.installs.install_after_export;

        let mut app = Self {
            catalog,
            selected_location: None,
            selected_slug,
            search_input,
            search_query: String::new(),
            sort_col: SortColumn::Name,
            sort_dir: SortDir::Asc,
            active_modal: initial_modal,
            wrcg_input,
            acr_input,
            profile_input,
            workers_draft,
            install_after_export_draft,
            settings_error: None,
            latest_report: None,
            selected_repair_id,
            active_job: None,
            job_started: None,
            job_elapsed: Duration::ZERO,
            progress_value: 0.0,
            status_text: initial_status,
            status_tone: initial_tone,
            log_open: false,
            logs: Vec::new(),
            last_log_file: None,
            _subscriptions: vec![search_sub],
        };
        app.push_log(&format!(
            "Stage Studio (Pure-Rust GPUI) loaded root: {}",
            app.catalog.root.display()
        ));
        app
    }

    fn is_busy(&self) -> bool {
        self.active_job.is_some()
    }

    fn push_log(&mut self, msg: &str) {
        self.logs.push(format!("[{}] {msg}", now_hms()));
        if self.logs.len() > MAX_LOG_LINES {
            let drain = self.logs.len() - MAX_LOG_LINES;
            self.logs.drain(0..drain);
        }
    }

    fn push_raw_log(&mut self, line: String) {
        self.logs.push(line);
        if self.logs.len() > MAX_LOG_LINES {
            let drain = self.logs.len() - MAX_LOG_LINES;
            self.logs.drain(0..drain);
        }
    }

    fn filtered_stages(&self) -> Vec<&StageItem> {
        let query = self.search_query.trim().to_ascii_lowercase();
        let mut rows: Vec<&StageItem> = self
            .catalog
            .stages
            .iter()
            .filter(|st| {
                if let Some(ref loc) = self.selected_location
                    && &st.location_key != loc
                {
                    return false;
                }
                if query.is_empty() {
                    return true;
                }
                let hay = format!(
                    "{} {} {} {} {} {}",
                    st.display_name,
                    st.slug(),
                    st.location_label,
                    st.surface,
                    st.status.label(),
                    st.config.wrcg_level
                )
                .to_ascii_lowercase();
                hay.contains(&query)
            })
            .collect();

        rows.sort_by(|a, b| {
            let ord = match self.sort_col {
                SortColumn::Name => a
                    .display_name
                    .to_ascii_lowercase()
                    .cmp(&b.display_name.to_ascii_lowercase()),
                SortColumn::Surface => a
                    .surface
                    .to_ascii_lowercase()
                    .cmp(&b.surface.to_ascii_lowercase())
                    .then_with(|| a.display_name.cmp(&b.display_name)),
                SortColumn::Status => a
                    .status_rank()
                    .cmp(&b.status_rank())
                    .then_with(|| a.display_name.cmp(&b.display_name)),
                SortColumn::Pack => b
                    .in_pack
                    .cmp(&a.in_pack)
                    .then_with(|| a.display_name.cmp(&b.display_name)),
            };
            match self.sort_dir {
                SortDir::Asc => ord,
                SortDir::Desc => ord.reverse(),
            }
        });
        rows
    }

    fn ensure_valid_selection(&mut self) {
        let visible_slugs: Vec<String> = self
            .filtered_stages()
            .into_iter()
            .map(|s| s.slug().to_string())
            .collect();
        let still_visible = self
            .selected_slug
            .as_ref()
            .is_some_and(|slug| visible_slugs.contains(slug));
        if !still_visible {
            self.selected_slug = visible_slugs.into_iter().next();
        }
    }

    fn selected_stage(&self) -> Option<&StageItem> {
        let slug = self.selected_slug.as_deref()?;
        self.catalog.stages.iter().find(|s| s.slug() == slug)
    }

    fn toggle_sort(&mut self, col: SortColumn, cx: &mut Context<Self>) {
        if self.sort_col == col {
            self.sort_dir = self.sort_dir.flip();
        } else {
            self.sort_col = col;
            self.sort_dir = SortDir::Asc;
        }
        cx.notify();
    }

    fn refresh_status(&mut self, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let root = self.catalog.root.clone();
        self.catalog = StudioCatalog::load(root);
        self.ensure_valid_selection();
        if self
            .selected_repair_id
            .as_ref()
            .is_none_or(|id| !self.catalog.repair_journals.iter().any(|j| &j.repair_id == id))
        {
            self.selected_repair_id = self
                .catalog
                .repair_journals
                .first()
                .map(|j| j.repair_id.clone());
        }
        self.status_text = format!(
            "Refreshed · {} stage(s) · {} installed in ACR",
            self.catalog.stages.len(),
            self.catalog.total_installed()
        );
        self.status_tone = StatusTone::Normal;
        self.push_log(&self.status_text.clone());
        cx.notify();
    }

    fn toggle_pack_for_slug(&mut self, slug: String, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        match self.catalog.save_pack_toggle(&slug) {
            Ok(in_pack) => {
                let msg = if in_pack {
                    format!("Added '{slug}' to custom/pack.json.")
                } else {
                    format!("Removed '{slug}' from custom/pack.json.")
                };
                self.status_text = msg.clone();
                self.status_tone = StatusTone::Ok;
                self.push_log(&msg);
            }
            Err(e) => {
                let msg = format!("Failed to update custom/pack.json: {e}");
                self.status_text = msg.clone();
                self.status_tone = StatusTone::Error;
                self.push_log(&msg);
            }
        }
        cx.notify();
    }

    fn remove_selected_from_pack(&mut self, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let Some(slug) = self.selected_slug.clone() else {
            return;
        };
        match self.catalog.remove_from_pack(&slug) {
            Ok(true) => {
                let msg = format!("Removed '{slug}' from pack (custom/pack.json updated).");
                self.status_text = msg.clone();
                self.status_tone = StatusTone::Ok;
                self.push_log(&msg);
            }
            Ok(false) => {
                self.status_text = format!("'{slug}' is not currently in the pack.");
                self.status_tone = StatusTone::Normal;
            }
            Err(e) => {
                let msg = format!("Failed to remove '{slug}' from pack: {e}");
                self.status_text = msg.clone();
                self.status_tone = StatusTone::Error;
                self.push_log(&msg);
            }
        }
        cx.notify();
    }

    fn start_background_job(
        &mut self,
        req: JobRequest,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.is_busy() {
            return;
        }
        self.status_text = req.initial_phase();
        self.status_tone = StatusTone::Normal;
        self.progress_value = 0.0;
        self.job_started = Some(Instant::now());
        self.job_elapsed = Duration::ZERO;

        let job = spawn_job(self.catalog.root.clone(), req);
        self.last_log_file = job.log_file.clone();
        self.active_job = Some(job);
        cx.notify();

        cx.spawn_in(window, async move |view, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;
                let keep_polling = view.update_in(cx, |this, _window, cx| this.poll_job(cx));
                match keep_polling {
                    Ok(true) => {}
                    _ => break,
                }
            }
        })
        .detach();
    }

    fn poll_job(&mut self, cx: &mut Context<Self>) -> bool {
        let mut events = Vec::new();
        if let Some(ref job) = self.active_job {
            while let Ok(ev) = job.rx.try_recv() {
                events.push(ev);
            }
        } else {
            return false;
        }

        let mut finished = false;
        for ev in events {
            match ev {
                JobEvent::Log(line) => self.push_raw_log(line),
                JobEvent::Phase(phase) => self.status_text = phase,
                JobEvent::Report(report) => self.latest_report = Some(report),
                JobEvent::Finished {
                    ok,
                    attention,
                    message,
                } => {
                    finished = true;
                    self.status_text = message;
                    self.status_tone = if !ok {
                        StatusTone::Error
                    } else if attention {
                        StatusTone::Warn
                    } else {
                        StatusTone::Ok
                    };
                    self.progress_value = if ok { 100.0 } else { 0.0 };
                }
            }
        }

        if let Some(started) = self.job_started {
            self.job_elapsed = started.elapsed();
        }

        if finished {
            self.active_job = None;
            let root = self.catalog.root.clone();
            self.catalog = StudioCatalog::load(root);
            self.ensure_valid_selection();
            self.selected_repair_id = self
                .catalog
                .repair_journals
                .first()
                .map(|j| j.repair_id.clone());
            cx.notify();
            return false;
        }

        cx.notify();
        true
    }

    fn export_selected(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        if !self.catalog.installs_valid {
            self.open_settings_modal(window, cx);
            return;
        }
        let Some(stage) = self.selected_stage() else {
            return;
        };
        if !stage.supported {
            self.status_text = format!("{} is not supported by this exporter.", stage.display_name);
            self.status_tone = StatusTone::Warn;
            cx.notify();
            return;
        }
        let req = JobRequest::ExportStage {
            slug: stage.slug().to_string(),
            display_name: stage.display_name.clone(),
            workers: self.catalog.installs.workers.clamp(1, 64),
            install: self.catalog.installs.install_after_export,
        };
        self.start_background_job(req, window, cx);
    }

    fn open_settings_modal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let wrcg = self.catalog.installs.wrcg.display().to_string();
        let acr = self.catalog.installs.acr.display().to_string();
        let profile = self
            .catalog
            .installs
            .resolved_profile()
            .display()
            .to_string();
        self.wrcg_input
            .update(cx, |s, cx| s.set_value(wrcg, window, cx));
        self.acr_input
            .update(cx, |s, cx| s.set_value(acr, window, cx));
        self.profile_input
            .update(cx, |s, cx| s.set_value(profile, window, cx));
        self.workers_draft = self.catalog.installs.workers.clamp(1, 64);
        self.install_after_export_draft = self.catalog.installs.install_after_export;
        self.settings_error = self.catalog.installs_error.clone();
        self.active_modal = ActiveModal::Settings;
        cx.notify();
    }

    fn autodetect_steam(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (wrcg, acr) = find_game_installs();
        let mut found = Vec::new();
        if let Some(p) = wrcg {
            let s = p.display().to_string();
            self.wrcg_input
                .update(cx, |st, cx| st.set_value(s, window, cx));
            found.push("WRCG");
        }
        if let Some(p) = acr {
            let s = p.display().to_string();
            self.acr_input
                .update(cx, |st, cx| st.set_value(s, window, cx));
            found.push("ACR");
        }
        if self.profile_input.read(cx).value().trim().is_empty() {
            let def = default_acr_profile().display().to_string();
            self.profile_input
                .update(cx, |st, cx| st.set_value(def, window, cx));
        }
        if found.is_empty() {
            self.settings_error =
                Some("No Steam installations found automatically. Enter paths manually.".into());
        } else {
            self.settings_error = None;
            self.push_log(&format!("Steam auto-detect found: {}", found.join(", ")));
        }
        cx.notify();
    }

    fn save_settings(&mut self, cx: &mut Context<Self>) {
        let wrcg_str = self
            .wrcg_input
            .read(cx)
            .value()
            .trim()
            .trim_matches('"')
            .to_string();
        let acr_str = self
            .acr_input
            .read(cx)
            .value()
            .trim()
            .trim_matches('"')
            .to_string();
        let prof_str = self
            .profile_input
            .read(cx)
            .value()
            .trim()
            .trim_matches('"')
            .to_string();

        let profile = if prof_str.is_empty() {
            default_acr_profile()
        } else {
            PathBuf::from(prof_str)
        };
        let cfg = InstallsConfig {
            wrcg: PathBuf::from(wrcg_str),
            acr: PathBuf::from(acr_str),
            acr_profile: Some(profile),
            workers: self.workers_draft.clamp(1, 64),
            install_after_export: self.install_after_export_draft,
        };
        if let Err(e) = cfg.validate() {
            self.settings_error = Some(e.to_string());
            cx.notify();
            return;
        }
        if let Err(e) = cfg.save(&self.catalog.root) {
            self.settings_error = Some(format!("Failed to save custom/installs.json: {e}"));
            cx.notify();
            return;
        }
        self.settings_error = None;
        self.active_modal = ActiveModal::None;
        let root = self.catalog.root.clone();
        self.catalog = StudioCatalog::load(root);
        self.ensure_valid_selection();
        self.status_text = "Settings saved to custom/installs.json.".into();
        self.status_tone = StatusTone::Ok;
        self.push_log("Saved settings to custom/installs.json.");
        cx.notify();
    }

    fn open_maintenance_modal(&mut self, cx: &mut Context<Self>) {
        let profile = self.catalog.installs.resolved_profile();
        self.catalog.repair_journals = scan_repair_journals(&profile);
        if self.selected_repair_id.is_none() {
            self.selected_repair_id = self
                .catalog
                .repair_journals
                .first()
                .map(|j| j.repair_id.clone());
        }
        self.active_modal = ActiveModal::Maintenance;
        cx.notify();
    }

    fn run_maintenance_job(
        &mut self,
        req: JobRequest,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.catalog.installs_valid {
            self.status_text = "Configure valid ACR paths in Settings first.".into();
            self.status_tone = StatusTone::Warn;
            cx.notify();
            return;
        }
        self.start_background_job(req, window, cx);
    }

    fn open_logs(&mut self, cx: &mut Context<Self>) {
        match open_logs_folder(&self.catalog.root) {
            Ok(folder) => {
                self.push_log(&format!("Opened logs folder: {}", folder.display()));
            }
            Err(e) => {
                self.status_text = format!("Could not open logs folder: {e}");
                self.status_tone = StatusTone::Error;
            }
        }
        cx.notify();
    }

    fn copy_logs(&mut self, cx: &mut Context<Self>) {
        let joined = self.logs.join("\n");
        cx.write_to_clipboard(ClipboardItem::new_string(joined));
        self.status_text = format!("Copied {} log line(s) to clipboard.", self.logs.len());
        self.status_tone = StatusTone::Ok;
        cx.notify();
    }

    // ------------------------------------------------------------------------
    // Rendering sections
    // ------------------------------------------------------------------------

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let mem_gb = self.catalog.memory.avail_phys_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let budget = self.catalog.worker_budget;

        h_flex()
            .w_full()
            .px_5()
            .py_3()
            .justify_between()
            .items_center()
            .bg(theme::bg())
            .border_b_1()
            .border_color(theme::border())
            .child(
                h_flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .w(px(36.))
                            .h(px(36.))
                            .rounded(px(8.))
                            .bg(theme::accent())
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(rgb(0xffffff))
                            .font_weight(FontWeight::BOLD)
                            .text_sm()
                            .child("SS"),
                    )
                    .child(
                        v_flex()
                            .child(
                                h_flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::text())
                                            .child("Stage Studio"),
                                    )
                                    .child(
                                        div()
                                            .px_2()
                                            .py(px(1.))
                                            .rounded(px(4.))
                                            .bg(theme::panel2())
                                            .border_1()
                                            .border_color(theme::border())
                                            .text_xs()
                                            .text_color(theme::accent())
                                            .child("Pure Rust · GPUI"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme::muted())
                                    .child(format!(
                                        "WRC Generations  →  Assetto Corsa Rally  ·  {:.1} GiB free  ·  {}w / {} terrain",
                                        mem_gb, budget.general_workers, budget.terrain_workers
                                    )),
                            ),
                    ),
            )
            .child(
                h_flex()
                    .items_center()
                    .gap_2()
                    .child(
                        Button::new("hdr-refresh")
                            .secondary()
                            .with_size(Size::Small)
                            .label("Refresh status")
                            .disabled(busy)
                            .on_click(cx.listener(|this, _, _, cx| this.refresh_status(cx))),
                    )
                    .child(
                        Button::new("hdr-maintenance")
                            .secondary()
                            .with_size(Size::Small)
                            .label("Maintenance")
                            .on_click(cx.listener(|this, _, _, cx| this.open_maintenance_modal(cx))),
                    )
                    .child(
                        Button::new("hdr-logs")
                            .ghost()
                            .with_size(Size::Small)
                            .label("Open logs")
                            .on_click(cx.listener(|this, _, _, cx| this.open_logs(cx))),
                    )
                    .child(
                        Button::new("hdr-settings")
                            .primary()
                            .with_size(Size::Small)
                            .label("Settings")
                            .disabled(busy)
                            .on_click(
                                cx.listener(|this, _, window, cx| this.open_settings_modal(window, cx)),
                            ),
                    ),
            )
    }

    fn render_left_pane(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let total_stages = self.catalog.stages.len();
        let total_installed = self.catalog.total_installed();
        let all_selected = self.selected_location.is_none();

        let all_row = h_flex()
            .id("loc-all")
            .w_full()
            .px_3()
            .py_2()
            .rounded(px(6.))
            .justify_between()
            .items_center()
            .cursor_pointer()
            .bg(if all_selected {
                theme::row_selected()
            } else {
                gpui_kit::transparent_black()
            })
            .hover(|s| s.bg(theme::panel_hover()))
            .on_click(cx.listener(|this, _, _, cx| {
                this.selected_location = None;
                this.ensure_valid_selection();
                cx.notify();
            }))
            .child(
                div()
                    .text_sm()
                    .font_weight(if all_selected {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(theme::text())
                    .child("All Rallies"),
            )
            .child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(if total_installed > 0 {
                        theme::ok()
                    } else {
                        theme::muted()
                    })
                    .child(format!("{total_installed}/{total_stages}")),
            );

        let location_rows: Vec<AnyElement> = self
            .catalog
            .locations
            .iter()
            .enumerate()
            .map(|(idx, loc)| {
                let selected = self.selected_location.as_deref() == Some(loc.key.as_str());
                let key = loc.key.clone();
                let count_text = if loc.installed_count > 0 {
                    format!("{}/{}", loc.installed_count, loc.total_count)
                } else {
                    format!("0/{}", loc.total_count)
                };
                let label_color = if loc.installed_count > 0 {
                    theme::ok()
                } else if loc.is_sss {
                    theme::muted()
                } else {
                    theme::text()
                };

                h_flex()
                    .id(("loc-row", idx))
                    .w_full()
                    .px_3()
                    .py_2()
                    .rounded(px(6.))
                    .justify_between()
                    .items_center()
                    .cursor_pointer()
                    .bg(if selected {
                        theme::row_selected()
                    } else {
                        gpui_kit::transparent_black()
                    })
                    .hover(|s| s.bg(theme::panel_hover()))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected_location = Some(key.clone());
                        this.ensure_valid_selection();
                        cx.notify();
                    }))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(if selected {
                                FontWeight::SEMIBOLD
                            } else {
                                FontWeight::NORMAL
                            })
                            .text_color(label_color)
                            .truncate()
                            .child(loc.label.clone()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if loc.installed_count > 0 {
                                theme::ok()
                            } else {
                                theme::dim()
                            })
                            .child(count_text),
                    )
                    .into_any_element()
            })
            .collect();

        v_flex()
            .w(px(268.))
            .h_full()
            .bg(theme::panel())
            .border_1()
            .border_color(theme::border())
            .rounded(px(8.))
            .overflow_hidden()
            .child(
                h_flex()
                    .px_4()
                    .py_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme::border())
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(theme::muted())
                            .child("RALLIES / LOCATIONS"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::dim())
                            .child(format!("{} loc", self.catalog.locations.len())),
                    ),
            )
            .child(
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .p_2()
                    .gap_1()
                    .overflow_y_scrollbar()
                    .child(all_row)
                    .children(location_rows),
            )
            .child(
                h_flex()
                    .px_4()
                    .py_2()
                    .border_t_1()
                    .border_color(theme::border())
                    .justify_between()
                    .text_xs()
                    .text_color(theme::muted())
                    .child(format!("Pack: {} selected", self.catalog.pack.stages.len()))
                    .child(format!("Installed: {total_installed}")),
            )
    }

    fn render_center_pane(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let stages = self.filtered_stages();
        let busy = self.is_busy();
        let heading = match self.selected_location.as_deref() {
            None => "All Stages".to_string(),
            Some(key) => self
                .catalog
                .locations
                .iter()
                .find(|l| l.key == key)
                .map(|l| l.label.clone())
                .unwrap_or_else(|| key.to_string()),
        };

        let sort_label = |label: &str, col: SortColumn| -> String {
            if self.sort_col == col {
                format!("{label}{}", self.sort_dir.arrow())
            } else {
                label.to_string()
            }
        };

        let rows: Vec<AnyElement> = stages
            .iter()
            .enumerate()
            .map(|(idx, st)| {
                let slug = st.slug().to_string();
                let slug_for_toggle = slug.clone();
                let selected = self.selected_slug.as_deref() == Some(st.slug());
                let (badge_bg, badge_fg) = theme::status_colors(st.status);
                let surf_fg = theme::surface_color(&st.surface);
                let mut surf_bg = surf_fg;
                surf_bg.a = 0.14;

                h_flex()
                    .id(("stage-row", idx))
                    .w_full()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .items_center()
                    .border_b_1()
                    .border_color(theme::border())
                    .bg(if selected {
                        theme::row_selected()
                    } else {
                        gpui_kit::transparent_black()
                    })
                    .hover(|s| s.bg(theme::panel_hover()))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected_slug = Some(slug.clone());
                        cx.notify();
                    }))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if st.status == StageStatus::Installed {
                                        theme::ok()
                                    } else {
                                        theme::text()
                                    })
                                    .truncate()
                                    .child(st.display_name.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme::dim())
                                    .truncate()
                                    .child(format!("{} · {}", st.location_label, st.slug())),
                            ),
                    )
                    .child(
                        div().w(px(82.)).child(
                            div()
                                .px_2()
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(surf_bg)
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(surf_fg)
                                .child(st.surface.clone()),
                        ),
                    )
                    .child(
                        div().w(px(148.)).child(
                            div()
                                .px_2()
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(badge_bg)
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(badge_fg)
                                .child(st.status.label()),
                        ),
                    )
                    .child(
                        div()
                            .w(px(64.))
                            .flex()
                            .justify_center()
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .child(
                                Checkbox::new(("pack-toggle", idx))
                                    .checked(st.in_pack)
                                    .disabled(busy)
                                    .on_change(cx.listener(move |this, _, _, cx| {
                                        this.toggle_pack_for_slug(slug_for_toggle.clone(), cx);
                                    })),
                            ),
                    )
                    .into_any_element()
            })
            .collect();

        v_flex()
            .flex_1()
            .min_w_0()
            .h_full()
            .bg(theme::panel())
            .border_1()
            .border_color(theme::border())
            .rounded(px(8.))
            .overflow_hidden()
            .child(
                h_flex()
                    .px_4()
                    .py_3()
                    .gap_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme::border())
                    .child(
                        v_flex()
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(theme::text())
                                    .child(heading),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme::muted())
                                    .child(format!("{} stage(s) shown", rows.len())),
                            ),
                    )
                    .child(
                        div()
                            .w(px(260.))
                            .child(Input::new(&self.search_input).with_size(Size::Small)),
                    ),
            )
            // Sortable column header row
            .child(
                h_flex()
                    .w_full()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .bg(theme::panel2())
                    .border_b_1()
                    .border_color(theme::border())
                    .text_xs()
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme::muted())
                    .child(
                        div()
                            .id("sort-name")
                            .flex_1()
                            .cursor_pointer()
                            .hover(|s| s.text_color(theme::text()))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_sort(SortColumn::Name, cx);
                            }))
                            .child(sort_label("STAGE", SortColumn::Name)),
                    )
                    .child(
                        div()
                            .id("sort-surface")
                            .w(px(82.))
                            .cursor_pointer()
                            .hover(|s| s.text_color(theme::text()))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_sort(SortColumn::Surface, cx);
                            }))
                            .child(sort_label("SURFACE", SortColumn::Surface)),
                    )
                    .child(
                        div()
                            .id("sort-status")
                            .w(px(148.))
                            .cursor_pointer()
                            .hover(|s| s.text_color(theme::text()))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_sort(SortColumn::Status, cx);
                            }))
                            .child(sort_label("STATUS", SortColumn::Status)),
                    )
                    .child(
                        div()
                            .id("sort-pack")
                            .w(px(64.))
                            .flex()
                            .justify_center()
                            .cursor_pointer()
                            .hover(|s| s.text_color(theme::text()))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_sort(SortColumn::Pack, cx);
                            }))
                            .child(sort_label("PACK", SortColumn::Pack)),
                    ),
            )
            .child(
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scrollbar()
                    .when(rows.is_empty(), |el| {
                        el.p_6().items_center().justify_center().child(
                            div()
                                .text_sm()
                                .text_color(theme::muted())
                                .child("No stages match the current filter."),
                        )
                    })
                    .children(rows),
            )
    }

    fn render_right_pane(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();

        let body = if let Some(st) = self.selected_stage() {
            let (badge_bg, badge_fg) = theme::status_colors(st.status);
            let surf_fg = theme::surface_color(&st.surface);
            let export_label = if st.status == StageStatus::Installed || st.built_locally {
                "Export again"
            } else {
                "Export stage"
            };
            let road_width = st
                .config
                .road_width_m
                .map(|w| format!("{w:.1} m"))
                .unwrap_or_else(|| "Default".into());
            let cache_info = match &st.last_built_label {
                Some(ts) => format!("Available ({ts})"),
                None if st.built_locally => "Available".into(),
                None => "Not built locally".into(),
            };
            let installed_note = match st.status {
                StageStatus::Installed => "Installed IoStore triplet found in ACR Saved/Paks.",
                StageStatus::IncompleteInstall => {
                    "Incomplete install — missing .pak/.ucas/.utoc sibling. Run Maintenance → Check installed."
                }
                StageStatus::BuiltLocally => {
                    "Local build cache present; not installed in the configured ACR profile."
                }
                StageStatus::NotSupported => "This stage is not supported by the current exporter.",
                StageStatus::NotExportedHere => {
                    "Not exported in this copy of the tool and not installed in ACR."
                }
            };

            v_flex()
                .flex_1()
                .min_h_0()
                .justify_between()
                .child(
                    v_flex()
                        .gap_3()
                        .p_4()
                        .overflow_y_scrollbar()
                        // Banner card
                        .child(
                            v_flex()
                                .w_full()
                                .h(px(108.))
                                .rounded(px(8.))
                                .bg(theme::panel2())
                                .border_1()
                                .border_color(theme::border())
                                .overflow_hidden()
                                .justify_between()
                                .child(
                                    v_flex()
                                        .p_3()
                                        .gap_1()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme::muted())
                                                .child(st.location_label.clone()),
                                        )
                                        .child(
                                            div()
                                                .text_lg()
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(theme::text())
                                                .truncate()
                                                .child(st.display_name.clone()),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme::dim())
                                                .truncate()
                                                .child(format!(
                                                    "{} · {}",
                                                    st.config.wrcg_level,
                                                    st.slug()
                                                )),
                                        ),
                                )
                                .child(div().w_full().h(px(4.)).bg(theme::accent())),
                        )
                        // Badges
                        .child(
                            h_flex()
                                .gap_2()
                                .flex_wrap()
                                .child(
                                    div()
                                        .px_2()
                                        .py(px(3.))
                                        .rounded(px(4.))
                                        .bg(badge_bg)
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(badge_fg)
                                        .child(st.status.label()),
                                )
                                .child(
                                    div()
                                        .px_2()
                                        .py(px(3.))
                                        .rounded(px(4.))
                                        .bg(theme::panel2())
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(surf_fg)
                                        .child(st.surface.clone()),
                                )
                                .child(
                                    div()
                                        .px_2()
                                        .py(px(3.))
                                        .rounded(px(4.))
                                        .bg(theme::panel2())
                                        .text_xs()
                                        .text_color(if st.in_pack {
                                            theme::accent()
                                        } else {
                                            theme::muted()
                                        })
                                        .child(if st.in_pack {
                                            "In pack"
                                        } else {
                                            "Not in pack"
                                        }),
                                ),
                        )
                        // Status summary
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::muted())
                                .child(installed_note),
                        )
                        // Metadata rows
                        .child(
                            v_flex()
                                .p_3()
                                .gap_2()
                                .rounded(px(6.))
                                .bg(theme::panel2())
                                .border_1()
                                .border_color(theme::border())
                                .child(meta_row("Rally", &st.rally_name))
                                .child(meta_row("Slug", st.slug()))
                                .child(meta_row("Weather", &st.weather))
                                .child(meta_row("Road width", &road_width))
                                .child(meta_row("Local cache", &cache_info))
                                .child(meta_row(
                                    "Workers",
                                    &format!(
                                        "{} configured ({} terrain)",
                                        self.catalog.installs.workers,
                                        self.catalog.worker_budget.terrain_workers
                                    ),
                                ))
                                .child(meta_row(
                                    "After export",
                                    if self.catalog.installs.install_after_export {
                                        "Install in ACR"
                                    } else {
                                        "Build only (no install)"
                                    },
                                )),
                        ),
                )
                // Action buttons
                .child(
                    v_flex()
                        .p_4()
                        .gap_2()
                        .border_t_1()
                        .border_color(theme::border())
                        .child(
                            Button::new("act-export")
                                .primary()
                                .w_full()
                                .label(export_label)
                                .disabled(busy || !st.supported)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.export_selected(window, cx);
                                })),
                        )
                        .child(
                            Button::new("act-remove-pack")
                                .danger()
                                .w_full()
                                .label("Remove from pack")
                                .disabled(busy || !st.in_pack)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.remove_selected_from_pack(cx);
                                })),
                        )
                        .child(
                            h_flex()
                                .gap_2()
                                .child(
                                    Button::new("act-refresh")
                                        .secondary()
                                        .flex_1()
                                        .with_size(Size::Small)
                                        .label("Refresh status")
                                        .disabled(busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.refresh_status(cx);
                                        })),
                                )
                                .child(
                                    Button::new("act-maint")
                                        .secondary()
                                        .flex_1()
                                        .with_size(Size::Small)
                                        .label("Maintenance")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.open_maintenance_modal(cx);
                                        })),
                                ),
                        )
                        .child(
                            h_flex()
                                .gap_2()
                                .child(
                                    Button::new("act-settings")
                                        .ghost()
                                        .flex_1()
                                        .with_size(Size::Small)
                                        .label("Settings")
                                        .disabled(busy)
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.open_settings_modal(window, cx);
                                        })),
                                )
                                .child(
                                    Button::new("act-logs")
                                        .ghost()
                                        .flex_1()
                                        .with_size(Size::Small)
                                        .label("Open logs")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.open_logs(cx);
                                        })),
                                ),
                        ),
                )
        } else {
            v_flex()
                .flex_1()
                .p_6()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .text_sm()
                        .text_color(theme::muted())
                        .child("Select a stage to inspect details and actions."),
                )
        };

        v_flex()
            .w(px(344.))
            .h_full()
            .bg(theme::panel())
            .border_1()
            .border_color(theme::border())
            .rounded(px(8.))
            .overflow_hidden()
            .child(body)
    }

    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let status_color = match self.status_tone {
            StatusTone::Normal => theme::text(),
            StatusTone::Ok => theme::ok(),
            StatusTone::Warn => theme::warn(),
            StatusTone::Error => theme::danger(),
        };
        let elapsed_label = if busy || !self.job_elapsed.is_zero() {
            format_elapsed(self.job_elapsed)
        } else {
            String::new()
        };
        let details_label = if self.log_open {
            "Details ▴"
        } else {
            "Details ▾"
        };

        v_flex()
            .w_full()
            .bg(theme::panel())
            .border_1()
            .border_color(theme::border())
            .rounded(px(8.))
            .p_3()
            .gap_2()
            .child(
                h_flex()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(status_color)
                            .truncate()
                            .child(self.status_text.clone()),
                    )
                    .child(
                        h_flex()
                            .items_center()
                            .gap_3()
                            .when(!elapsed_label.is_empty(), |el| {
                                el.child(
                                    div()
                                        .text_xs()
                                        .text_color(theme::muted())
                                        .child(elapsed_label),
                                )
                            })
                            .child(
                                Button::new("toggle-log")
                                    .ghost()
                                    .with_size(Size::XSmall)
                                    .label(details_label)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.log_open = !this.log_open;
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
            .child(
                Progress::new("task-progress")
                    .color(if self.status_tone == StatusTone::Error {
                        theme::danger()
                    } else if self.status_tone == StatusTone::Ok && !busy {
                        theme::ok()
                    } else {
                        theme::accent()
                    })
                    .loading(busy)
                    .value(self.progress_value),
            )
            .when(self.log_open, |el| {
                let log_file_text = self
                    .last_log_file
                    .as_ref()
                    .map(|p| format!("Saved to {}", p.display()))
                    .unwrap_or_else(|| "Logs are also saved under work/logs/".into());

                el.child(
                    v_flex()
                        .mt_1()
                        .gap_2()
                        .child(
                            h_flex()
                                .justify_between()
                                .items_center()
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .child(
                                            Button::new("btn-copy-log")
                                                .secondary()
                                                .with_size(Size::XSmall)
                                                .label("Copy log")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.copy_logs(cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("btn-clear-log")
                                                .ghost()
                                                .with_size(Size::XSmall)
                                                .label("Clear")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.logs.clear();
                                                    cx.notify();
                                                })),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme::dim())
                                        .child(log_file_text),
                                ),
                        )
                        .child(
                            v_flex()
                                .w_full()
                                .h(px(190.))
                                .p_2()
                                .rounded(px(6.))
                                .bg(theme::bg())
                                .border_1()
                                .border_color(theme::border())
                                .overflow_y_scrollbar()
                                .font_family("Consolas")
                                .text_xs()
                                .text_color(theme::muted())
                                .children(self.logs.iter().enumerate().map(|(i, line)| {
                                    div()
                                        .id(("log-line", i))
                                        .w_full()
                                        .child(line.clone())
                                })),
                        ),
                )
            })
    }

    fn render_settings_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let preview_budget = WorkerBudget::compute(self.workers_draft, false, self.catalog.memory);

        div()
            .id("settings-backdrop")
            .absolute()
            .inset_0()
            .bg(theme::overlay_backdrop())
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                v_flex()
                    .w(px(640.))
                    .max_w(px(680.))
                    .bg(theme::panel())
                    .border_1()
                    .border_color(theme::border())
                    .rounded(px(10.))
                    .p_5()
                    .gap_4()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .child(
                                v_flex()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::text())
                                            .child("Settings — Game Installations & Workers"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme::muted())
                                            .child("Saved atomically to custom/installs.json"),
                                    ),
                            )
                            .child(
                                Button::new("settings-steam-detect")
                                    .secondary()
                                    .with_size(Size::Small)
                                    .label("Auto-detect Steam")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.autodetect_steam(window, cx);
                                    })),
                            ),
                    )
                    .child(
                        v_flex()
                            .gap_3()
                            .child(field_group(
                                "WRC Generations folder",
                                Input::new(&self.wrcg_input),
                            ))
                            .child(field_group(
                                "Assetto Corsa Rally folder (must contain acr/Content/Paks/global.utoc)",
                                Input::new(&self.acr_input),
                            ))
                            .child(field_group(
                                "Installed mods folder (ACR Saved/Paks)",
                                Input::new(&self.profile_input),
                            )),
                    )
                    // Workers stepper 1..64
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .p_3()
                            .rounded(px(6.))
                            .bg(theme::panel2())
                            .border_1()
                            .border_color(theme::border())
                            .child(
                                v_flex()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme::text())
                                            .child("Maximum worker threads (1–64)"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme::muted())
                                            .child(format!(
                                                "Effective budget: {} general, {} terrain (RAM-aware)",
                                                preview_budget.general_workers,
                                                preview_budget.terrain_workers
                                            )),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        Button::new("workers-dec")
                                            .secondary()
                                            .with_size(Size::Small)
                                            .label("−")
                                            .disabled(self.workers_draft <= 1)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.workers_draft =
                                                    this.workers_draft.saturating_sub(1).max(1);
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        div()
                                            .w(px(40.))
                                            .flex()
                                            .justify_center()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::text())
                                            .child(self.workers_draft.to_string()),
                                    )
                                    .child(
                                        Button::new("workers-inc")
                                            .secondary()
                                            .with_size(Size::Small)
                                            .label("+")
                                            .disabled(self.workers_draft >= 64)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.workers_draft =
                                                    (this.workers_draft + 1).min(64);
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    )
                    .child(
                        Checkbox::new("settings-install-after")
                            .checked(self.install_after_export_draft)
                            .label("Install the stage in Assetto Corsa Rally when export finishes")
                            .on_change(cx.listener(|this, checked, _, cx| {
                                this.install_after_export_draft = *checked;
                                cx.notify();
                            })),
                    )
                    .when_some(self.settings_error.clone(), |el, err| {
                        let mut bg = theme::danger();
                        bg.a = 0.14;
                        el.child(
                            div()
                                .p_3()
                                .rounded(px(6.))
                                .bg(bg)
                                .border_1()
                                .border_color(theme::danger())
                                .text_xs()
                                .text_color(theme::danger())
                                .child(err),
                        )
                    })
                    .child(
                        h_flex()
                            .justify_end()
                            .gap_2()
                            .child(
                                Button::new("settings-cancel")
                                    .ghost()
                                    .label("Cancel")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_modal = ActiveModal::None;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("settings-save")
                                    .primary()
                                    .label("Save settings")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.save_settings(cx);
                                    })),
                            ),
                    ),
            )
    }

    fn render_maintenance_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let acr = self.catalog.installs.acr.clone();
        let profile = self.catalog.installs.resolved_profile();

        let report_text = self.latest_report.as_ref().map(|rep| {
            serde_json::to_string_pretty(rep).unwrap_or_else(|_| format!("{rep:?}"))
        });

        let journal_rows: Vec<AnyElement> = self
            .catalog
            .repair_journals
            .iter()
            .enumerate()
            .map(|(idx, j)| {
                let selected = self.selected_repair_id.as_deref() == Some(j.repair_id.as_str());
                let rid = j.repair_id.clone();
                h_flex()
                    .id(("journal-row", idx))
                    .w_full()
                    .px_3()
                    .py_2()
                    .rounded(px(6.))
                    .justify_between()
                    .items_center()
                    .cursor_pointer()
                    .bg(if selected {
                        theme::row_selected()
                    } else {
                        theme::panel2()
                    })
                    .hover(|s| s.bg(theme::panel_hover()))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected_repair_id = Some(rid.clone());
                        cx.notify();
                    }))
                    .child(
                        div()
                            .text_xs()
                            .font_family("Consolas")
                            .text_color(theme::text())
                            .child(j.repair_id.clone()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::muted())
                            .child(format!("{} · {} file(s)", j.status, j.file_count)),
                    )
                    .into_any_element()
            })
            .collect();

        let acr_check = acr.clone();
        let prof_check = profile.clone();
        let acr_preview = acr.clone();
        let prof_preview = profile.clone();
        let acr_repair = acr;
        let prof_repair = profile.clone();
        let prof_rollback = profile;
        let selected_rid = self.selected_repair_id.clone();

        div()
            .id("maintenance-backdrop")
            .absolute()
            .inset_0()
            .bg(theme::overlay_backdrop())
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                v_flex()
                    .w(px(740.))
                    .max_w(px(780.))
                    .bg(theme::panel())
                    .border_1()
                    .border_color(theme::border())
                    .rounded(px(10.))
                    .p_5()
                    .gap_4()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .child(
                                v_flex()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::text())
                                            .child("Maintenance — Audit, Repair & Rollback"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme::muted())
                                            .child("Pure-Rust IoStore container verification and SHA-256 journaled repairs"),
                                    ),
                            )
                            .child(
                                Button::new("maint-close")
                                    .ghost()
                                    .with_size(Size::Small)
                                    .label("Close")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_modal = ActiveModal::None;
                                        cx.notify();
                                    })),
                            ),
                    )
                    // Action buttons
                    .child(
                        h_flex()
                            .gap_2()
                            .flex_wrap()
                            .child(
                                Button::new("maint-check")
                                    .secondary()
                                    .label("Check installed")
                                    .disabled(busy)
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.run_maintenance_job(
                                            JobRequest::CheckInstalled {
                                                acr: acr_check.clone(),
                                                profile: prof_check.clone(),
                                            },
                                            window,
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new("maint-preview")
                                    .secondary()
                                    .label("Preview repairs")
                                    .disabled(busy)
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.run_maintenance_job(
                                            JobRequest::PreviewRepairs {
                                                acr: acr_preview.clone(),
                                                profile: prof_preview.clone(),
                                            },
                                            window,
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new("maint-apply")
                                    .primary()
                                    .label("Repair installed")
                                    .disabled(busy)
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.run_maintenance_job(
                                            JobRequest::RepairInstalled {
                                                acr: acr_repair.clone(),
                                                profile: prof_repair.clone(),
                                            },
                                            window,
                                            cx,
                                        );
                                    })),
                            ),
                    )
                    // Rollback journals
                    .child(
                        v_flex()
                            .gap_2()
                            .child(
                                h_flex()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::muted())
                                            .child("UNDO REPAIR (APPLIED JOURNALS)"),
                                    )
                                    .child(
                                        Button::new("maint-undo")
                                            .danger()
                                            .with_size(Size::Small)
                                            .label("Undo repair")
                                            .disabled(busy || selected_rid.is_none())
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                if let Some(ref rid) = selected_rid {
                                                    this.run_maintenance_job(
                                                        JobRequest::RollbackRepair {
                                                            profile: prof_rollback.clone(),
                                                            repair_id: rid.clone(),
                                                        },
                                                        window,
                                                        cx,
                                                    );
                                                }
                                            })),
                                    ),
                            )
                            .child(
                                v_flex()
                                    .max_h(px(120.))
                                    .gap_1()
                                    .overflow_y_scrollbar()
                                    .when(journal_rows.is_empty(), |el| {
                                        el.p_3()
                                            .rounded(px(6.))
                                            .bg(theme::panel2())
                                            .text_xs()
                                            .text_color(theme::dim())
                                            .child("No applied repair journals found in previous-stage-maintenance.")
                                    })
                                    .children(journal_rows),
                            ),
                    )
                    // Report preview
                    .child(
                        v_flex()
                            .gap_2()
                            .child(
                                h_flex()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::muted())
                                            .child("LATEST REPORT"),
                                    )
                                    .when(report_text.is_some(), |el| {
                                        el.child(
                                            Button::new("maint-copy-report")
                                                .ghost()
                                                .with_size(Size::XSmall)
                                                .label("Copy report")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    if let Some(ref rep) = this.latest_report
                                                        && let Ok(json) =
                                                            serde_json::to_string_pretty(rep)
                                                    {
                                                        cx.write_to_clipboard(
                                                            ClipboardItem::new_string(json),
                                                        );
                                                        this.status_text =
                                                            "Copied maintenance report to clipboard."
                                                                .into();
                                                        this.status_tone = StatusTone::Ok;
                                                        cx.notify();
                                                    }
                                                })),
                                        )
                                    }),
                            )
                            .child(
                                v_flex()
                                    .w_full()
                                    .h(px(180.))
                                    .p_3()
                                    .rounded(px(6.))
                                    .bg(theme::bg())
                                    .border_1()
                                    .border_color(theme::border())
                                    .overflow_y_scrollbar()
                                    .font_family("Consolas")
                                    .text_xs()
                                    .text_color(theme::muted())
                                    .child(report_text.unwrap_or_else(|| {
                                        "Run Check installed or Preview repairs to inspect installed containers."
                                            .into()
                                    })),
                            ),
                    ),
            )
    }
}

impl Render for StageStudioApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        v_flex()
            .relative()
            .size_full()
            .bg(theme::bg())
            .text_color(theme::text())
            .child(self.render_header(cx))
            .child(
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .p_4()
                    .gap_3()
                    .child(
                        h_flex()
                            .flex_1()
                            .min_h_0()
                            .gap_3()
                            .child(self.render_left_pane(cx))
                            .child(self.render_center_pane(cx))
                            .child(self.render_right_pane(cx)),
                    )
                    .child(self.render_footer(cx)),
            )
            .when(self.active_modal == ActiveModal::Settings, |el| {
                el.child(self.render_settings_modal(cx))
            })
            .when(self.active_modal == ActiveModal::Maintenance, |el| {
                el.child(self.render_maintenance_modal(cx))
            })
    }
}

fn meta_row(label: &str, value: &str) -> impl IntoElement {
    h_flex()
        .w_full()
        .justify_between()
        .items_center()
        .gap_2()
        .child(div().text_xs().text_color(theme::dim()).child(label.to_string()))
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme::text())
                .truncate()
                .child(value.to_string()),
        )
}

fn field_group(label: &str, control: impl IntoElement) -> impl IntoElement {
    v_flex()
        .gap_1()
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme::muted())
                .child(label.to_string()),
        )
        .child(control)
}
