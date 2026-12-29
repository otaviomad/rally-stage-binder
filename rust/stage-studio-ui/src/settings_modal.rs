use crate::app::{ActiveModal, StageStudioApp, StatusTone};
use crate::state::{StudioCatalog, default_acr_profile, open_logs_folder};
use crate::theme::{self, Appearance, Palette};
use anyhow::{Context as _, Result};
use gpui_kit::base::SelectableText;
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Sizable as _, Size, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Context, Div, ElementId, Entity, FontWeight, InteractiveElement, IntoElement,
    ParentElement, PathPromptOptions, Role, SharedString, Stateful, StatefulInteractiveElement,
    Styled, Toggled, Window, div, px,
};
use serde::{Deserialize, Serialize};
use stage_core::{InstallsConfig, WorkerBudget, find_game_installs, fs_ops::atomic_write_json};
use std::path::{Path, PathBuf};

const PREFERENCES: &str = "custom/preferences.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Preferences {
    #[serde(default, alias = "chassis")]
    pub(crate) theme: Appearance,
    #[serde(default)]
    pub(crate) stage_view: crate::stage_table::StageView,
    pub(crate) workers_auto: bool,
    pub(crate) keep_wrcg: bool,
    // An external edit to installs.json must override a previous automatic limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    automatic_limit: Option<usize>,
}

impl Preferences {
    pub(crate) fn load(catalog: &StudioCatalog) -> Self {
        let file = std::fs::read(catalog.root.join(PREFERENCES));
        let mut prefs = file
            .as_ref()
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Self>(bytes).ok())
            .unwrap_or_else(|| Self {
                theme: Appearance::System,
                stage_view: crate::stage_table::StageView::default(),
                workers_auto: catalog.installs_auto,
                keep_wrcg: false,
                automatic_limit: None,
            });
        if catalog.installs_auto {
            prefs.workers_auto = true;
            prefs.automatic_limit = Some(catalog.installs.workers);
            // Discovery writes a numeric installs.json; remember its origin across launches.
            if catalog.installs_valid
                && file.is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                && let Err(error) = prefs.save(&catalog.root)
            {
                eprintln!("{error:#}");
            }
        } else if prefs
            .automatic_limit
            .is_some_and(|n| n != catalog.installs.workers)
        {
            prefs.workers_auto = false;
            prefs.automatic_limit = None;
        }
        prefs
    }

    pub(crate) fn save(&self, root: &Path) -> Result<()> {
        atomic_write_json(&root.join(PREFERENCES), self)
            .with_context(|| format!("Could not save {PREFERENCES}"))
    }

    pub(crate) fn workers(&self, catalog: &StudioCatalog) -> usize {
        if self.workers_auto {
            std::thread::available_parallelism()
                .map_or(4, std::num::NonZeroUsize::get)
                .min(64)
        } else {
            catalog.installs.workers.clamp(1, 64)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Folder {
    Wrcg,
    Acr,
    Profile,
}

impl Folder {
    fn label(self) -> &'static str {
        match self {
            Self::Wrcg => "WRC Generations",
            Self::Acr => "Assetto Corsa Rally",
            Self::Profile => "ACR mods (Saved/Paks)",
        }
    }

    fn input(self, app: &StageStudioApp) -> &Entity<InputState> {
        match self {
            Self::Wrcg => &app.wrcg_input,
            Self::Acr => &app.acr_input,
            Self::Profile => &app.profile_input,
        }
    }

    fn set(self, app: &StageStudioApp, path: &Path, window: &mut Window, cx: &mut App) {
        self.input(app).update(cx, |input, cx| {
            input.set_value(path.display().to_string(), window, cx);
        });
    }
}

impl StageStudioApp {
    pub(crate) fn open_settings_modal(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) {
        let cfg = &self.catalog.installs;
        Folder::Wrcg.set(self, &cfg.wrcg, window, cx);
        Folder::Acr.set(self, &cfg.acr, window, cx);
        Folder::Profile.set(self, &cfg.resolved_profile(), window, cx);
        self.draft.clone_from(&self.prefs);
        self.workers_draft = self.prefs.workers(&self.catalog);
        self.advanced_open = false;
        self.settings_scan = None;
        self.settings_error.clone_from(&self.catalog.installs_error);
        self.active_modal = ActiveModal::Settings;
        cx.notify();
    }

    fn browse_folder(folder: Folder, window: &Window, cx: &Context<'_, Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some(format!("Select {} folder", folder.label()).into()),
        });
        cx.spawn_in(window, async move |app, cx| {
            let result = paths.await;
            let _ = app.update_in(cx, |this, window, cx| {
                if this.active_modal != ActiveModal::Settings {
                    return;
                }
                match result {
                    Ok(Ok(Some(paths))) => {
                        if let Some(path) = paths.first() {
                            folder.set(this, path, window, cx);
                            this.settings_error = None;
                            this.settings_scan = None;
                        }
                    }
                    Ok(Ok(None)) => return,
                    Ok(Err(err)) => this.settings_error = Some(format!("Folder picker: {err:#}")),
                    Err(err) => this.settings_error = Some(format!("Folder picker: {err}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn autodetect_steam(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) {
        let (wrcg, acr) = find_game_installs();
        self.settings_scan = Some(match (wrcg.is_some(), acr.is_some()) {
            (true, true) => "Found both games.",
            (true, false) => "Found WRC Generations only.",
            (false, true) => "Found Assetto Corsa Rally only.",
            (false, false) => "No games found. Choose folders manually.",
        });
        if let Some(path) = wrcg {
            Folder::Wrcg.set(self, &path, window, cx);
        }
        if let Some(path) = acr {
            Folder::Acr.set(self, &path, window, cx);
        }
        if self.profile_input.read(cx).value().trim().is_empty() {
            Folder::Profile.set(self, &default_acr_profile(), window, cx);
        }
        self.settings_error = None;
        cx.notify();
    }

    fn folders_changed(&self, default: &Path, cx: &App) -> bool {
        let cfg = &self.catalog.installs;
        let profile = cfg
            .acr_profile
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty());
        Path::new(self.wrcg_input.read(cx).value().as_str()) != cfg.wrcg
            || Path::new(self.acr_input.read(cx).value().as_str()) != cfg.acr
            || Path::new(self.profile_input.read(cx).value().as_str()) != profile.unwrap_or(default)
    }

    fn save_settings(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> Result<()> {
        let default = default_acr_profile();
        let workers = if self.draft.workers_auto {
            self.draft.workers(&self.catalog)
        } else {
            self.workers_draft.clamp(1, 64)
        };
        let update_installs =
            self.folders_changed(&default, cx) || workers != self.catalog.installs.workers;
        if update_installs {
            let path = |folder: Folder| {
                PathBuf::from(folder.input(self).read(cx).value().trim().trim_matches('"'))
            };
            let profile = path(Folder::Profile);
            let cfg = InstallsConfig {
                wrcg: path(Folder::Wrcg),
                acr: path(Folder::Acr),
                acr_profile: (!profile.as_os_str().is_empty() && profile != default)
                    .then_some(profile),
                workers,
                install_after_export: self.catalog.installs.install_after_export,
            };
            if let Err(error) = cfg.validate() {
                let invalid = if cfg.wrcg.is_dir() {
                    Folder::Acr
                } else {
                    Folder::Wrcg
                };
                invalid
                    .input(self)
                    .update(cx, |field, cx| field.focus(window, cx));
                return Err(error);
            }
            cfg.save(&self.catalog.root)
                .context("Could not save custom/installs.json")?;
            self.catalog = StudioCatalog::load(self.catalog.root.clone());
            self.ensure_valid_selection();
            if let Some(message) = &self.catalog.installs_error {
                anyhow::bail!("{message}");
            }
        }
        self.draft.automatic_limit = self.draft.workers_auto.then_some(workers);
        self.draft.save(&self.catalog.root)?;
        self.prefs.clone_from(&self.draft);
        self.active_modal = ActiveModal::None;
        self.status_text = "Settings saved.".into();
        self.status_tone = StatusTone::Ok;
        self.push_log("Settings saved.");
        Ok(())
    }

    pub(crate) fn render_settings_modal(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        let default = default_acr_profile();
        let changed = self.folders_changed(&default, cx);
        let body = v_flex()
            .child(
                row()
                    .child(heading("GAME FOLDERS"))
                    .child(div().flex_1())
                    .when_some(self.settings_scan, |el, msg| {
                        el.child(div().text_size(px(12.)).text_color(p.muted).child(msg))
                    })
                    .child(
                        theme::button("settings-scan", "Rescan Steam", p, false, false).on_click(
                            cx.listener(|this, _, win, cx| this.autodetect_steam(win, cx)),
                        ),
                    ),
            )
            .children(
                [Folder::Wrcg, Folder::Acr, Folder::Profile]
                    .map(|folder| self.folder_field(folder, &default, cx)),
            )
            .when_some(self.settings_error.as_ref(), |el, error| {
                el.child(issue("settings-error", p, error.clone()))
            })
            .child(self.theme_selector(cx))
            .child(self.advanced_settings(cx));
        let footer = row()
            .child(
                link("settings-maintenance", "Maintenance", p)
                    .when(changed, |el| {
                        el.opacity(0.6).cursor_default().tab_stop(false)
                    })
                    .when(!changed, |el| {
                        el.on_click(cx.listener(|this, _, _, cx| {
                            this.open_maintenance_modal(cx);
                        }))
                    }),
            )
            .when(changed, |el| {
                el.child(
                    div()
                        .text_color(p.muted)
                        .text_size(px(12.))
                        .child("Save folders first."),
                )
            })
            .child(div().flex_1())
            .child(
                theme::button("settings-cancel", "Cancel", p, false, false)
                    .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
            )
            .child(
                theme::button("settings-save", "Save settings", p, true, false).on_click(
                    cx.listener(|this, _, window, cx| {
                        this.settings_scan = None;
                        this.settings_error = this
                            .save_settings(window, cx)
                            .err()
                            .map(|e| format!("{e:#}"));
                        cx.notify();
                    }),
                ),
            );
        dialog("SETTINGS", body, footer, p, cx)
    }

    fn folder_field(&self, folder: Folder, default: &Path, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        let input = folder.input(self);
        let custom =
            folder == Folder::Profile && Path::new(input.read(cx).value().as_str()) != default;
        v_flex()
            .mt(px(8.))
            .gap(px(4.))
            .child(
                row()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(folder.label()),
                    )
                    .when(custom, |el| {
                        el.child(
                            link("settings-default", "Use default", p).on_click(cx.listener(
                                |this, _, window, cx| {
                                    Folder::Profile.set(this, &default_acr_profile(), window, cx);
                                    this.settings_error = None;
                                    this.settings_scan = None;
                                    cx.notify();
                                },
                            )),
                        )
                    }),
            )
            .child(
                row()
                    .child(
                        h_flex()
                            .flex_1()
                            .min_w_0()
                            .h(px(theme::CONTROL))
                            .bg(p.well)
                            .border_2()
                            .border_color(p.border)
                            .child(
                                Input::new(input)
                                    .aria_label(folder.label())
                                    .appearance(false)
                                    .with_size(Size::Small)
                                    .font_family(theme::UI)
                                    .text_size(px(14.))
                                    .text_color(p.ink),
                            ),
                    )
                    .child(
                        theme::button(
                            ("settings-browse", folder as usize),
                            "Browse",
                            p,
                            false,
                            false,
                        )
                        .aria_label(format!("Browse for {} folder", folder.label()))
                        .on_click(cx.listener(move |_, _, window, cx| {
                            Self::browse_folder(folder, window, cx);
                        })),
                    ),
            )
    }

    fn theme_selector(&self, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        section(p).child(
            row().child(heading("THEME")).child(
                h_flex()
                    .h(px(theme::CONTROL))
                    .border_2()
                    .border_color(p.border)
                    .children(
                        Appearance::ALL
                            .into_iter()
                            .enumerate()
                            .map(|(i, appearance)| {
                                let active = self.draft.theme == appearance;
                                div()
                                    .id(("settings-theme", i))
                                    .tab_index(0)
                                    .role(Role::RadioButton)
                                    .aria_label(appearance.label())
                                    .aria_toggled(if active {
                                        Toggled::True
                                    } else {
                                        Toggled::False
                                    })
                                    .min_w(px(88.))
                                    .px(px(12.))
                                    .h_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .when(i != 0, |el| el.border_l_2().border_color(p.soft))
                                    .when(active, |el| el.bg(p.ink).text_color(p.card))
                                    .when(!active, |el| el.hover(|s| s.bg(p.hover)))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.draft.theme = appearance;
                                        cx.notify();
                                    }))
                                    .child(appearance.label())
                            }),
                    ),
            ),
        )
    }

    fn advanced_settings(&self, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        section(p)
            .child(
                disclosure("settings-advanced", "ADVANCED", self.advanced_open).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.advanced_open = !this.advanced_open;
                        cx.notify();
                    }),
                ),
            )
            .when(self.advanced_open, |el| {
                let auto = self.draft.workers_auto;
                let limit = if auto {
                    self.draft.workers(&self.catalog)
                } else {
                    self.workers_draft
                };
                let budget = WorkerBudget::compute(limit, false, self.catalog.memory);
                let label: SharedString = if auto {
                    format!("Automatic workers ({limit})").into()
                } else {
                    "Automatic workers".into()
                };
                el.child(
                    row()
                        .mt(px(6.))
                        .min_h(px(32.))
                        .flex_wrap()
                        .child(check("workers-auto", label, auto, p).on_click(cx.listener(
                            |this, _, _, cx| {
                                this.draft.workers_auto = !this.draft.workers_auto;
                                cx.notify();
                            },
                        )))
                        .when(!auto, |el| el.child(self.worker_stepper(cx))),
                )
                .child(div().text_color(p.muted).text_size(px(12.)).child(format!(
                    "Effective budget: {} general, {} terrain (RAM-aware)",
                    budget.general_workers, budget.terrain_workers
                )))
                .child(
                    row()
                        .mt(px(6.))
                        .min_h(px(32.))
                        .flex_wrap()
                        .child(
                            check(
                                "settings-cache",
                                "Keep WRC Generations cache",
                                self.draft.keep_wrcg,
                                p,
                            )
                            .aria_description(
                                "Keep extracted game files on disk for reuse in later exports.",
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.draft.keep_wrcg = !this.draft.keep_wrcg;
                                cx.notify();
                            })),
                        )
                        .child(
                            link("settings-logs", "Open logs folder", p).on_click(cx.listener(
                                |this, _, _, cx| {
                                    if let Err(err) = open_logs_folder(&this.catalog.root) {
                                        this.settings_error =
                                            Some(format!("Could not open logs: {err:#}"));
                                        cx.notify();
                                    }
                                },
                            )),
                        ),
                )
            })
    }

    fn worker_stepper(&self, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        let limit = self.workers_draft;
        row()
            .child("Worker limit")
            .child(
                theme::button("workers-dec", "", p, false, limit <= 1)
                    .px_0()
                    .w(px(theme::CONTROL))
                    .child(theme::icon("icons/minus.svg", 17.))
                    .aria_label("Decrease worker limit")
                    .when(limit > 1, |el| {
                        el.on_click(cx.listener(|this, _, _, cx| {
                            this.workers_draft = this.workers_draft.saturating_sub(1).max(1);
                            cx.notify();
                        }))
                    }),
            )
            .child(
                div()
                    .w(px(24.))
                    .text_center()
                    .font_family(theme::MONO)
                    .child(limit.to_string()),
            )
            .child(
                theme::button("workers-inc", "", p, false, limit >= 64)
                    .px_0()
                    .w(px(theme::CONTROL))
                    .child(theme::icon("icons/plus.svg", 17.))
                    .aria_label("Increase worker limit")
                    .when(limit < 64, |el| {
                        el.on_click(cx.listener(|this, _, _, cx| {
                            this.workers_draft = (this.workers_draft + 1).min(64);
                            cx.notify();
                        }))
                    }),
            )
    }
}

pub(crate) fn check(
    id: &'static str,
    label: impl Into<SharedString>,
    checked: bool,
    p: Palette,
) -> Stateful<Div> {
    let label = label.into();
    h_flex()
        .id(id)
        .tab_index(0)
        .gap(px(8.))
        .role(Role::CheckBox)
        .aria_label(label.clone())
        .aria_toggled(if checked {
            Toggled::True
        } else {
            Toggled::False
        })
        .font_weight(FontWeight::SEMIBOLD)
        .child(
            div()
                .flex()
                .flex_none()
                .items_center()
                .justify_center()
                .size(px(15.))
                .border_2()
                .border_color(p.border)
                .bg(if checked { p.yellow } else { p.card })
                .text_color(p.on_yellow)
                .font_weight(FontWeight::BOLD)
                .when(checked, |el| el.child(theme::icon("icons/check.svg", 12.))),
        )
        .child(label)
}

pub(crate) fn link(id: &'static str, label: &'static str, p: Palette) -> Stateful<Div> {
    div()
        .id(id)
        .tab_index(0)
        .role(Role::Button)
        .underline()
        .hover(|s| s.bg(p.hover))
        .child(label)
}

pub(crate) fn row() -> Div {
    h_flex().items_center().justify_between().gap(px(10.))
}

pub(crate) fn section(p: Palette) -> Div {
    v_flex()
        .mt(px(14.))
        .pt(px(12.))
        .border_t_2()
        .border_color(p.soft)
}

pub(crate) fn heading(text: impl Into<SharedString>) -> Div {
    div()
        .font_family(theme::DISPLAY)
        .font_weight(FontWeight::EXTRA_BOLD)
        .text_size(px(17.))
        .line_height(px(21.))
        .child(text.into())
}

pub(crate) fn disclosure(id: &'static str, title: &'static str, open: bool) -> Stateful<Div> {
    h_flex()
        .id(id)
        .tab_index(0)
        .role(Role::Button)
        .aria_expanded(open)
        .gap(px(6.))
        .child(theme::chevron(open))
        .child(heading(title))
}

pub(crate) fn issue(id: impl Into<ElementId>, p: Palette, message: String) -> Div {
    div()
        .mt(px(8.))
        .px(px(10.))
        .py(px(6.))
        .bg(p.well)
        .border_l_2()
        .border_color(p.red)
        .child(SelectableText::new(id, message))
}

pub(crate) fn dialog(
    title: &'static str,
    body: Div,
    footer: Div,
    p: Palette,
    cx: &Context<'_, StageStudioApp>,
) -> Div {
    dialog_frame(
        title,
        div().flex_1(),
        div()
            .min_h_0()
            .overflow_y_scrollbar()
            .id((title, 0usize))
            .child(body.px(px(20.)).py(px(14.))),
        footer,
        p,
        cx,
    )
}

pub(crate) fn dialog_frame(
    title: &'static str,
    context: Div,
    body: impl IntoElement,
    footer: Div,
    p: Palette,
    cx: &Context<'_, StageStudioApp>,
) -> Div {
    let header = row()
        .flex_none()
        .bg(p.plate_head)
        .text_color(p.plate_label)
        .pl(px(20.))
        .pr(px(14.))
        .h(px(48.))
        .child(heading(title).text_size(px(24.)).line_height(px(29.)))
        .child(context)
        .child(
            div()
                .id("modal-close")
                .tab_index(0)
                .role(Role::Button)
                .aria_label("Close")
                .flex()
                .size(px(32.))
                .items_center()
                .justify_center()
                .hover(|s| s.text_color(p.yellow))
                .child(theme::icon("icons/close.svg", 20.))
                .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
        );
    div()
        .absolute()
        .inset_0()
        .bg(p.scrim)
        .p(px(16.))
        .flex()
        .items_center()
        .justify_center()
        .child(
            v_flex()
                .id(title)
                .tab_group()
                .role(Role::Dialog)
                .aria_label(title)
                .w(px(660.))
                .max_w_full()
                .max_h(gpui_kit::relative(1.))
                .border_2()
                .border_color(p.border)
                .bg(p.card)
                .text_color(p.ink)
                .font_family(theme::UI)
                .text_size(px(14.))
                .line_height(px(18.))
                .shadow(vec![theme::shadow(p, 5.)])
                .child(header)
                .child(theme::tape(p, 6.))
                .child(body)
                .child(
                    footer
                        .flex_none()
                        .px(px(20.))
                        .pt(px(12.))
                        .pb(px(14.))
                        .bg(p.well)
                        .border_t_2()
                        .border_color(p.border),
                ),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui_kit::component::ThemeMode;

    #[test]
    fn legacy_preferences_keep_appearance_and_cache_but_drop_export_defaults() {
        let mut settings = serde_json::json!({
            "default_direction": "Forward", "keep_wrcg": true,
            "workers_auto": false, "install_after_export": false
        });
        let follow: Preferences = serde_json::from_value(settings.clone()).unwrap();
        assert_eq!(follow.theme.resolve(ThemeMode::Light), ThemeMode::Light);
        assert_eq!(follow.theme.resolve(ThemeMode::Dark), ThemeMode::Dark);
        for (old, expected) in [
            ("night", ThemeMode::Dark),
            ("tarmac", ThemeMode::Dark),
            ("concrete", ThemeMode::Light),
        ] {
            settings["chassis"] = old.into();
            let prefs: Preferences = serde_json::from_value(settings.clone()).unwrap();
            assert_eq!(prefs.theme.resolve(ThemeMode::Dark), expected);
            assert_eq!(prefs.theme.resolve(ThemeMode::Light), expected);
            assert!(prefs.keep_wrcg);
            let saved = serde_json::to_value(prefs).unwrap();
            assert!(saved.get("default_direction").is_none());
            assert!(saved.get("install_after_export").is_none());
            assert_eq!(saved["theme"], expected.name());
            assert!(saved.get("chassis").is_none());
        }
    }
}
