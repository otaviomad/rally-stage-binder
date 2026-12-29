use crate::app::{ActiveModal, StageStudioApp, StatusTone};
use crate::jobs::JobRequest;
use crate::queue::Phase;
use crate::settings_modal::{dialog, disclosure, heading, issue, link, row, section};
use crate::state::{format_elapsed, scan_repair_journals};
use crate::theme::{self, Palette};
use acr_builder::MaintenanceReport;
use gpui_kit::base::SelectableText;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    ClipboardItem, Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb,
};
use std::path::Path;

#[derive(Clone, Copy)]
enum MaintenanceAction {
    Check,
    Preview,
    Repair,
}

impl StageStudioApp {
    pub(crate) fn open_maintenance_modal(&mut self, cx: &mut Context<'_, Self>) {
        let profile = self.catalog.installs.resolved_profile();
        self.catalog.repair_journals = scan_repair_journals(&profile);
        self.active_modal = if self.active_modal == ActiveModal::Settings {
            ActiveModal::SettingsMaintenance
        } else {
            ActiveModal::Maintenance
        };
        cx.notify();
    }

    pub(crate) fn close_maintenance_modal(&mut self, cx: &mut Context<'_, Self>) {
        self.active_modal = if self.active_modal == ActiveModal::SettingsMaintenance {
            ActiveModal::Settings
        } else {
            ActiveModal::None
        };
        cx.notify();
    }

    fn run_maintenance_job(
        &mut self,
        action: MaintenanceAction,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        if self.is_busy() {
            return;
        }
        let cfg = &self.catalog.installs;
        if cfg.acr.as_os_str().is_empty() || !cfg.acr_stock_paks().join("global.utoc").is_file() {
            self.maintenance_notice = Some((
                StatusTone::Error,
                "Select a valid Assetto Corsa Rally folder in Settings first.".into(),
            ));
            cx.notify();
            return;
        }
        let acr = cfg.acr.clone();
        let profile = cfg.resolved_profile();
        let request = match action {
            MaintenanceAction::Check => JobRequest::CheckInstalled { acr, profile },
            MaintenanceAction::Preview => JobRequest::PreviewRepairs { acr, profile },
            MaintenanceAction::Repair => JobRequest::RepairInstalled { acr, profile },
        };
        self.start_background_job(request, window, cx);
    }

    pub(crate) fn render_maintenance_modal(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        let profile = self.catalog.installs.resolved_profile();
        let body = v_flex()
            .child(heading("INSTALLED STAGES"))
            .child(profile_line("maintenance-path", &profile, p))
            .child(self.maintenance_actions(cx))
            .child(self.maintenance_status())
            .when_some(self.latest_report.as_ref(), |el, report| {
                el.child(self.maintenance_report(report, &profile, cx))
            })
            .child(self.repair_backups(cx))
            .child(
                section(p)
                    .gap(px(10.))
                    .child(
                        disclosure("maintenance-log", "LOG", self.log_open).on_click(cx.listener(
                            |this, _, _, cx| {
                                this.log_open = !this.log_open;
                                cx.notify();
                            },
                        )),
                    )
                    .when(self.log_open, |el| el.child(self.render_logs(cx))),
            );
        let footer = row().justify_end().child(
            theme::button("maintenance-close", "Close", p, false, false)
                .on_click(cx.listener(|this, _, _, cx| this.close_maintenance_modal(cx))),
        );
        dialog("MAINTENANCE", body, footer, p, cx)
    }

    fn maintenance_actions(&self, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        let busy = self.is_busy();
        let actions = [
            (MaintenanceAction::Check, "Check installed"),
            (MaintenanceAction::Preview, "Preview repairs"),
            (MaintenanceAction::Repair, "Repair installed"),
        ];
        h_flex()
            .flex_wrap()
            .gap(px(12.))
            .mt(px(14.))
            .mb(px(4.))
            .children(actions.map(|(action, label)| {
                let repair = matches!(action, MaintenanceAction::Repair);
                theme::button(label, label, p, repair, busy).when(!busy, |el| {
                    el.on_click(cx.listener(move |this, _, window, cx| {
                        this.run_maintenance_job(action, window, cx);
                    }))
                })
            }))
    }

    fn maintenance_status(&self) -> Div {
        let p = self.colors();
        if self.is_busy() {
            if self.queue.phase == Phase::Running {
                return div()
                    .mt(px(12.))
                    .child("Maintenance is available after the export finishes.");
            }
            return v_flex()
                .mt(px(12.))
                .gap(px(6.))
                .child(
                    row()
                        .font_family(theme::MONO)
                        .text_size(px(12.))
                        .child(div().min_w_0().flex_1().child(self.status_text.clone()))
                        .child(format_elapsed(self.job_elapsed)),
                )
                .child(
                    div()
                        .border_2()
                        .border_color(p.border)
                        .child(theme::tape(p, 8.)),
                );
        }
        match &self.maintenance_notice {
            Some((StatusTone::Error, message)) => issue("maintenance-error", p, message.clone()),
            Some((_, message)) => div()
                .mt(px(12.))
                .child(SelectableText::new("maintenance-result", message.clone())),
            None => div(),
        }
    }

    fn maintenance_report(
        &self,
        report: &MaintenanceReport,
        profile: &Path,
        cx: &Context<'_, Self>,
    ) -> Div {
        let p = self.colors();
        let status = report.status.replace('_', " ").to_ascii_uppercase();
        section(p)
            .child(
                row()
                    .flex_wrap()
                    .child(heading(format!("LAST REPORT | {status}")))
                    .child(div().flex_1())
                    .child(mono().child(format!("{} checked", report.containers_checked)))
                    .child(
                        link("maintenance-copy", "Copy report", p).on_click(cx.listener(
                            |this, _, _, cx| {
                                let Some(report) = &this.latest_report else {
                                    return;
                                };
                                this.maintenance_notice =
                                    Some(match serde_json::to_string_pretty(report) {
                                        Ok(json) => {
                                            cx.write_to_clipboard(ClipboardItem::new_string(json));
                                            (
                                                StatusTone::Ok,
                                                "Copied maintenance report to clipboard.".into(),
                                            )
                                        }
                                        Err(err) => (
                                            StatusTone::Error,
                                            format!("Could not copy report: {err}"),
                                        ),
                                    });
                                cx.notify();
                            },
                        )),
                    ),
            )
            .when(report.profile != profile, |el| {
                el.child(profile_line("maintenance-report-path", &report.profile, p))
            })
            .when(!report.issues.is_empty(), |el| {
                el.child(subheading("Issues", report.issues.len()))
                    .children(
                        report.issues.iter().enumerate().map(|(i, message)| {
                            issue(("maintenance-issue", i), p, message.clone())
                        }),
                    )
            })
            .when(!report.repairs.is_empty(), |el| {
                el.child(subheading("Repairs", report.repairs.len()))
                    .children(report.repairs.iter().enumerate().map(|(i, repair)| {
                        record(p)
                            .child(div().font_weight(FontWeight::SEMIBOLD).child(
                                SelectableText::new(("repair-rule", i), repair.rule.clone()),
                            ))
                            .child(mono().child(SelectableText::new(
                                ("repair-file", i),
                                repair.file.clone(),
                            )))
                            .child(SelectableText::new(
                                ("repair-detail", i),
                                repair.detail.clone(),
                            ))
                    }))
            })
    }

    fn repair_backups(&self, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        let busy = self.is_busy();
        let journals = &self.catalog.repair_journals;
        section(p)
            .child(heading("REPAIR BACKUPS"))
            .when(journals.is_empty(), |el| {
                el.child(
                    div()
                        .mt(px(6.))
                        .text_color(p.muted)
                        .child("No repairs to undo."),
                )
            })
            .children(journals.iter().enumerate().map(|(i, journal)| {
                let id = &journal.repair_id;
                let count = journal.file_count;
                let noun = if count == 1 { "file" } else { "files" };
                let undo = theme::button(("maintenance-undo", i), "Undo repair", p, false, busy)
                    .aria_label(format!("Undo repair {id}"))
                    .when(!busy, |el| {
                        let repair_id = id.clone();
                        el.bg(p.red)
                            .text_color(rgb(0xff_ff_ff))
                            .hover(|s| s.bg(p.red.opacity(0.85)))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                if !this.is_busy() {
                                    this.start_background_job(
                                        JobRequest::RollbackRepair {
                                            profile: this.catalog.installs.resolved_profile(),
                                            repair_id: repair_id.clone(),
                                        },
                                        window,
                                        cx,
                                    );
                                }
                            }))
                    });
                row()
                    .child(
                        record(p)
                            .flex_1()
                            .child(
                                mono()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(SelectableText::new(("backup-id", i), id.clone())),
                            )
                            .child(format!("{} | {count} {noun}", journal.status)),
                    )
                    .child(undo)
            }))
    }
}

fn mono() -> Div {
    div().font_family(theme::MONO).text_size(px(12.))
}

fn profile_line(id: &'static str, profile: &Path, p: Palette) -> Div {
    let path = if profile.as_os_str().is_empty() {
        "No mods folder configured.".into()
    } else {
        profile.display().to_string()
    };
    mono()
        .mt(px(6.))
        .text_color(p.muted)
        .child(SelectableText::new(id, path))
}

fn record(p: Palette) -> Div {
    v_flex()
        .min_w_0()
        .mt(px(6.))
        .gap(px(2.))
        .px(px(10.))
        .py(px(7.))
        .bg(p.well)
}

fn subheading(label: &str, count: usize) -> Div {
    div()
        .mt(px(12.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(format!("{label} ({count})"))
}
