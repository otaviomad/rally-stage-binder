use crate::app::StageStudioApp;
use crate::queue::{Direction, Outcome, Phase, Row, VariantProgress};
use crate::settings_modal::check;
use crate::theme::{self, DISPLAY, MONO, Palette};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Animation, AnimationExt as _, Context, Div, FontWeight, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, div, px, relative,
};
use stage_core::config::StageStatus;
use std::time::Duration;

const DIRECTION_INSET: f32 = 8.;
const ROW_ACCENT_W: f32 = 3.;
const ROW_PAD_X: f32 = 12.;
const ROW_PAD_Y: f32 = 10.;
const BADGE_W: f32 = 46.;
const IDENTITY_GAP: f32 = 12.;
const STAGE_CONTENT_INSET: f32 = BADGE_W + IDENTITY_GAP;
const COL_GAP: f32 = 13.;
const DIRECTION_COL_W: f32 = 114.;
const STATUS_COL_W: f32 = 142.;
const REMOVE_BTN_W: f32 = 30.;
const REVIEW_STATUS_W: f32 = STATUS_COL_W - COL_GAP - REMOVE_BTN_W;
const VARIANT_COLS_W: f32 = DIRECTION_COL_W + COL_GAP + STATUS_COL_W;

fn stamp() -> Div {
    div()
        .font_family(MONO)
        .text_size(px(11.))
        .font_weight(FontWeight::SEMIBOLD)
}

fn notice(p: Palette, message: String, error: bool) -> Div {
    h_flex()
        .items_stretch()
        .bg(p.well)
        .gap(px(12.))
        .child(
            div()
                .w(px(8.))
                .flex_none()
                .bg(if error { p.red } else { p.yellow }),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .py(px(8.))
                .pr(px(10.))
                .child(message),
        )
}

fn running_pct_display(fraction: f32) -> u32 {
    (fraction.clamp(0.0, 0.99) * 100.0).round() as u32
}

impl StageStudioApp {
    pub(crate) fn render_export_modal(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        let reduce_motion = cx.reduce_motion();
        let rows = self.queue.rows();
        let count = rows.len();
        let count_label = format!("{count} stage{}", if count == 1 { "" } else { "s" });
        let title = match self.queue.phase {
            Phase::Review if self.queue.single => "CONVERT STAGE",
            Phase::Review => "EXPORT QUEUE",
            Phase::Running => "EXPORTING",
            Phase::Results => "EXPORT RESULTS",
        };
        let context = self.export_header_context(count, &count_label);

        let mut contents = v_flex().min_h_0().px(px(20.)).pt(px(14.));
        let mut replacements = 0;
        let common_error = if self.queue.phase == Phase::Results {
            let mut outcomes = rows
                .iter()
                .flat_map(|row| &row.variants)
                .map(|v| &v.outcome);
            match outcomes.next() {
                Some(Outcome::Failed(first))
                    if outcomes.all(|o| matches!(o, Outcome::Failed(e) if e == first)) =>
                {
                    Some(first.as_str())
                }
                _ => None,
            }
        } else {
            None
        };
        if rows.is_empty() {
            contents = contents.child(v_flex().flex_none().py(px(40.)).text_center().gap(px(6.))
                .child(div().font_family(DISPLAY).font_weight(FontWeight::EXTRA_BOLD).text_size(px(24.)).child("YOUR QUEUE IS EMPTY"))
                .child("Choose a direction and use Add to queue to export several stages together."));
        } else {
            contents = contents.child(
                h_flex()
                    .flex_none()
                    .gap(px(COL_GAP))
                    .pl(px(ROW_ACCENT_W + ROW_PAD_X))
                    .pr(px(ROW_PAD_X))
                    .pb(px(8.))
                    .pt(px(4.))
                    .border_b_2()
                    .border_color(p.border)
                    .text_color(p.muted)
                    .child(stamp().flex_1().min_w_0().child("STAGE"))
                    .child(
                        stamp()
                            .w(px(DIRECTION_COL_W))
                            .pl(px(DIRECTION_INSET))
                            .child("DIRECTION"),
                    )
                    .child(stamp().w(px(STATUS_COL_W)).child("STATUS")),
            );
            for (index, row) in rows.iter().enumerate() {
                let (line, replacing) = self.export_line(row, index, cx);
                replacements += replacing;
                contents = contents.child(self.export_entry(
                    row,
                    index,
                    line,
                    common_error.is_some(),
                    reduce_motion,
                    cx,
                ));
            }
        }
        let body = v_flex()
            .min_h_0()
            .child(contents.overflow_y_scrollbar())
            .when(count > 0, |el| {
                el.child(self.export_summary(replacements, common_error, reduce_motion, cx))
            });
        crate::settings_modal::dialog_frame(
            title,
            context,
            body,
            self.export_actions(&count_label, cx),
            p,
            cx,
        )
    }

    fn export_header_context(&self, count: usize, count_label: &str) -> Div {
        h_flex()
            .flex_1()
            .when(count > 0, |el| {
                el.child(stamp().opacity(0.8).child(count_label.to_uppercase()))
            })
            .child(div().flex_1())
            .when(self.queue.phase != Phase::Review, |el| {
                let s = self.job_elapsed.as_secs();
                let clock = format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60);
                let text = if self.queue.phase == Phase::Running {
                    if self.queue.is_waiting_for_game() {
                        format!("{clock} · waiting for ACR")
                    } else if let Some(eta) = self.queue.formatted_total_eta() {
                        format!("{clock} · {eta} left")
                    } else {
                        clock
                    }
                } else {
                    clock
                };
                el.child(div().font_family(MONO).child(text))
            })
    }

    fn export_identity(&self, row: &Row) -> Div {
        let p = self.colors();
        h_flex()
            .flex_1()
            .min_w_0()
            .gap(px(IDENTITY_GAP))
            .child(
                div()
                    .flex_none()
                    .w(px(BADGE_W))
                    .h(px(theme::CONTROL))
                    .flex()
                    .items_center()
                    .justify_center()
                    .border_2()
                    .border_color(p.border)
                    .bg(p.well)
                    .font_family(DISPLAY)
                    .font_weight(FontWeight::EXTRA_BOLD)
                    .text_size(px(17.))
                    .child(row.ss.clone()),
            )
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(15.))
                            .font_weight(FontWeight::BOLD)
                            .child(row.title.clone()),
                    )
                    .child(
                        stamp().text_color(p.muted).child(
                            row.variants
                                .first()
                                .and_then(|v| self.catalog.stage(&v.slug))
                                .map_or_else(
                                    || row.fia.clone(),
                                    |stage| {
                                        format!("{} | {}", row.fia, stage.route.distance_label())
                                    },
                                ),
                        ),
                    ),
            )
    }

    fn export_line(&self, row: &Row, index: usize, cx: &mut Context<'_, Self>) -> (Div, usize) {
        let p = self.colors();
        let mut line = h_flex().gap(px(COL_GAP)).child(self.export_identity(row));
        let mut replacements = 0;
        if self.queue.phase == Phase::Review {
            let mut incomplete = false;
            for v in &row.variants {
                if let Some(stage) = self.catalog.stage(&v.slug) {
                    match stage.status {
                        StageStatus::IncompleteInstall => incomplete = true,
                        StageStatus::Installed if self.queue.install => {
                            replacements += 1;
                        }
                        _ => {}
                    }
                }
            }
            let (status, color) = if incomplete {
                ("INCOMPLETE", p.red)
            } else if replacements > 0 {
                ("REPLACE", p.ink)
            } else {
                ("READY", p.muted)
            };
            line = line
                .child(self.export_direction(row, index, cx))
                .child(
                    stamp()
                        .w(px(REVIEW_STATUS_W))
                        .text_color(color)
                        .child(status),
                )
                .child(div().size(px(REMOVE_BTN_W)).when(!self.queue.single, |el| {
                    let key = row.key.clone();
                    el.child(
                        div()
                            .id(("remove-export", index))
                            .size_full()
                            .tab_index(0)
                            .flex()
                            .items_center()
                            .justify_center()
                            .aria_label("Remove from queue")
                            .hover(|el| el.bg(p.well).text_color(p.red))
                            .child(theme::icon("icons/close.svg", 18.))
                            .on_click(cx.listener(move |app, _, _, cx| {
                                app.toggle_queue(&key, cx);
                            })),
                    )
                }));
        } else {
            line = line.child(v_flex().w(px(VARIANT_COLS_W)).flex_none().children(
                row.variants.iter().map(|v| {
                    let (status, color): (SharedString, _) = match &v.outcome {
                        Outcome::Pending => ("WAITING".into(), p.muted),
                        Outcome::Running => {
                            let label = v.progress.as_ref().map_or_else(
                                || SharedString::from("CONVERTING"),
                                |vp| {
                                    format!("CONVERTING {}%", running_pct_display(vp.displayed_pct))
                                        .into()
                                },
                            );
                            (label, p.ink)
                        }
                        Outcome::Success(_) if self.queue.install => ("INSTALLED".into(), p.green),
                        Outcome::Success(_) => ("BUILT".into(), p.green),
                        Outcome::Failed(_) => ("FAILED".into(), p.red),
                    };
                    h_flex()
                        .gap(px(COL_GAP))
                        .child(
                            div()
                                .w(px(DIRECTION_COL_W))
                                .flex_none()
                                .pl(px(DIRECTION_INSET))
                                .child(direction_label(v.reverse)),
                        )
                        .child(stamp().flex_1().min_w_0().text_color(color).child(status))
                }),
            ));
        }
        (line, replacements)
    }

    fn export_entry(
        &self,
        row: &Row,
        index: usize,
        line: Div,
        shared_error: bool,
        reduce_motion: bool,
        cx: &mut Context<'_, Self>,
    ) -> Div {
        let p = self.colors();
        let active = row
            .variants
            .iter()
            .any(|v| matches!(v.outcome, Outcome::Running));
        let mut content = v_flex()
            .flex_1()
            .min_w_0()
            .px(px(ROW_PAD_X))
            .py(px(ROW_PAD_Y))
            .child(line);
        for variant in &row.variants {
            let label = direction_label(variant.reverse);
            match &variant.outcome {
                Outcome::Running => {
                    if let Some(vp) = &variant.progress {
                        content = content.child(self.variant_progress_bar(
                            index * 2 + usize::from(variant.reverse),
                            vp,
                            reduce_motion,
                        ));
                    }
                }
                Outcome::Failed(error) if !shared_error => {
                    content =
                        content.child(notice(p, format!("{label}: {error}"), true).mt(px(8.)));
                }
                Outcome::Success(metrics) if self.queue.phase == Phase::Results => {
                    let slug = variant.slug.clone();
                    let open = self.expanded_metrics.as_ref() == Some(&slug);
                    content = content.child(
                        v_flex()
                            .mt(px(8.))
                            .ml(px(STAGE_CONTENT_INSET))
                            .text_size(px(12.))
                            .text_color(p.muted)
                            .child(
                                h_flex()
                                    .gap(px(4.))
                                    .id((
                                        "export-details",
                                        index * 2 + usize::from(variant.reverse),
                                    ))
                                    .tab_index(0)
                                    .hover(Styled::underline)
                                    .child(theme::chevron(open))
                                    .child(format!("{label} build details"))
                                    .on_click(cx.listener(move |app, _, _, cx| {
                                        app.expanded_metrics = (!open).then(|| slug.clone());
                                        cx.notify();
                                    })),
                            )
                            .when(open, |el| {
                                el.child(div().pt(px(5.)).font_family(MONO).child(metrics.clone()))
                            }),
                    );
                }
                _ => {}
            }
        }
        h_flex()
            .flex_none()
            .items_stretch()
            .border_b_2()
            .border_color(p.soft)
            .when(active, |el| el.bg(p.yellow.opacity(0.11)))
            .child(
                div()
                    .w(px(ROW_ACCENT_W))
                    .flex_none()
                    .when(active, |el| el.bg(p.yellow)),
            )
            .child(content)
    }

    fn variant_progress_bar(
        &self,
        anim_id: usize,
        vp: &VariantProgress,
        reduce_motion: bool,
    ) -> Div {
        let p = self.colors();
        let mut fill = div()
            .relative()
            .h_full()
            .w(relative(vp.displayed_pct.clamp(0.0, 1.0)))
            .min_w(px(4.))
            .overflow_hidden()
            .bg(p.yellow);
        if !reduce_motion && !vp.waiting_for_game {
            fill = fill.child(
                div()
                    .absolute()
                    .top_0()
                    .left(px(-22.))
                    .right_0()
                    .opacity(0.32)
                    .child(theme::tape(p, 4.))
                    .with_animation(
                        ("variant-export-stripes", anim_id),
                        Animation::new(Duration::from_secs(1)).repeat(),
                        |el, delta| el.left(px(-22. + delta * 22.)).right(px(-delta * 22.)),
                    ),
            );
        }
        let left_caption = if vp.waiting_for_game {
            "Waiting for Assetto Corsa Rally to close...".to_owned()
        } else if vp.total > 1 {
            format!("{} · {} / {}", vp.detail, vp.completed, vp.total)
        } else {
            vp.detail.clone()
        };
        let pct = running_pct_display(vp.displayed_pct);
        let right_caption = if vp.waiting_for_game {
            "waiting for ACR".to_owned()
        } else if let Some(eta) = self.queue.formatted_variant_eta() {
            format!("{pct}% · {eta} left")
        } else {
            format!("{pct}% · estimating...")
        };
        v_flex()
            .mt(px(8.))
            .ml(px(STAGE_CONTENT_INSET))
            .child(
                div()
                    .h(px(8.))
                    .border_2()
                    .border_color(p.border)
                    .bg(p.well)
                    .overflow_hidden()
                    .child(fill),
            )
            .child(
                h_flex()
                    .mt(px(5.))
                    .gap(px(8.))
                    .text_color(p.muted)
                    .child(stamp().flex_1().min_w_0().truncate().child(left_caption))
                    .child(stamp().flex_none().child(right_caption)),
            )
    }

    fn export_direction(&self, row: &Row, index: usize, cx: &mut Context<'_, Self>) -> Div {
        let p = self.colors();
        let field = div().w(px(DIRECTION_COL_W)).flex_none();
        let current = row.direction;
        if !row.paired {
            return field
                .pl(px(DIRECTION_INSET))
                .text_color(p.muted)
                .child(current.label());
        }
        let app = cx.weak_entity();
        let key = row.key.clone();
        field.child(
            theme::dropdown(("export-direction", index), p, cx)
                .w_full()
                .label(current.label())
                .dropdown_menu(move |mut menu, _, _| {
                    for direction in Direction::ALL {
                        let app = app.clone();
                        let key = key.clone();
                        menu = menu.item(
                            PopupMenuItem::new(direction.label())
                                .checked(direction == current)
                                .on_click(move |_, _, cx| {
                                    let _ = app.update(cx, |app, cx| {
                                        app.set_direction(&key, direction, cx);
                                    });
                                }),
                        );
                    }
                    menu
                }),
        )
    }

    fn export_summary(
        &self,
        replacements: usize,
        error: Option<&str>,
        reduce_motion: bool,
        cx: &mut Context<'_, Self>,
    ) -> impl IntoElement {
        let p = self.colors();
        let mut summary = v_flex()
            .flex_none()
            .max_h(px(290.))
            .px(px(20.))
            .py(px(14.))
            .gap(px(10.));
        if self.queue.phase == Phase::Review {
            let install = self.queue.install;
            summary = summary.child(
                check(
                    "export-install",
                    "Install in Assetto Corsa Rally after conversion",
                    install,
                    p,
                )
                .on_click(cx.listener(|app, _, _, cx| {
                    app.queue.install = !app.queue.install;
                    cx.notify();
                })),
            );
            if !install {
                summary = summary.child(
                    div()
                        .pl(px(23.))
                        .text_size(px(13.))
                        .text_color(p.muted)
                        .child(
                            r"Files stay in work\acr\rust-builds\<stage>\out. ACR is unchanged.",
                        ),
                );
            }
            if replacements > 0 {
                let suffix = if replacements == 1 { "" } else { "s" };
                summary = summary.child(notice(
                    p,
                    format!("{replacements} installed variant{suffix} will be replaced."),
                    false,
                ));
            }
        } else {
            summary = summary.child(self.export_progress(reduce_motion));
            if let Some(error) = error {
                summary = summary.child(notice(p, error.to_owned(), true));
            }
            summary = summary.child(
                h_flex()
                    .gap(px(4.))
                    .id("export-log")
                    .tab_index(0)
                    .font_weight(FontWeight::SEMIBOLD)
                    .hover(Styled::underline)
                    .child(theme::chevron(self.log_open))
                    .child("Conversion log")
                    .on_click(cx.listener(|app, _, _, cx| {
                        app.log_open = !app.log_open;
                        cx.notify();
                    })),
            );
            if self.log_open {
                summary = summary.child(self.render_logs(cx));
            }
        }
        if !self.catalog.installs_valid
            && (self.queue.phase == Phase::Review
                || (self.queue.phase == Phase::Results && self.queue.len() > 0))
        {
            summary = summary.child(
                div()
                    .id("export-setup")
                    .text_color(p.red)
                    .tab_index(0)
                    .hover(Styled::underline)
                    .child("Set up game folders to export")
                    .on_click(cx.listener(|app, _, window, cx| {
                        app.close_modal(cx);
                        app.open_settings_modal(window, cx);
                    })),
            );
        }
        summary.overflow_y_scrollbar()
    }

    fn export_progress(&self, reduce_motion: bool) -> Div {
        let p = self.colors();
        let total = self.queue.total();
        let done = self.queue.completed();
        let failed = self.queue.failed();
        let finished = self.queue.phase == Phase::Results;
        let waiting = self.queue.is_waiting_for_game();
        let caption = if finished {
            let verb = if self.queue.install {
                "installed"
            } else {
                "built"
            };
            let passed = done - failed;
            if failed > 0 {
                format!("{passed} {verb} | {failed} failed")
            } else {
                format!("{passed} {verb}")
            }
        } else if let Some(active) = self.queue.rows().iter().find(|row| {
            row.variants
                .iter()
                .any(|v| matches!(v.outcome, Outcome::Running))
        }) {
            format!("Converting {}", active.title)
        } else {
            "Preparing export".to_owned()
        };
        let fraction = if finished {
            1.
        } else {
            self.queue.overall_progress()
        };
        let mut fill = div()
            .relative()
            .h_full()
            .w(relative(fraction))
            .when(!finished, |el| el.min_w(px(6.)))
            .overflow_hidden();
        if finished {
            fill = fill.bg(if failed > 0 { p.red } else { p.green });
        } else if reduce_motion || waiting {
            fill = fill.bg(p.yellow);
        } else {
            fill = fill.bg(p.yellow).child(
                div()
                    .absolute()
                    .top_0()
                    .left(px(-22.))
                    .right_0()
                    .child(theme::tape(p, 14.))
                    .with_animation(
                        "export-stripes",
                        Animation::new(Duration::from_secs(1)).repeat(),
                        |el, delta| el.left(px(-22. + delta * 22.)).right(px(-delta * 22.)),
                    ),
            );
        }
        let right_caption = (!finished).then(|| {
            let pct = running_pct_display(fraction);
            if total == 1 {
                format!("{pct}%")
            } else {
                format!("{done} / {total} processed · {pct}%")
            }
        });
        v_flex()
            .flex_none()
            .gap(px(8.))
            .child(
                h_flex()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .font_weight(FontWeight::BOLD)
                            .child(caption),
                    )
                    .when_some(right_caption, |el, text| el.child(stamp().child(text))),
            )
            .child(
                div()
                    .h(px(18.))
                    .border_2()
                    .border_color(p.border)
                    .bg(p.well)
                    .overflow_hidden()
                    .child(fill),
            )
    }

    fn export_actions(&self, count_label: &str, cx: &mut Context<'_, Self>) -> Div {
        let p = self.colors();
        let mut footer = h_flex().justify_end().gap(px(10.));
        let close = |label: &'static str, primary| {
            theme::button("export-dismiss", label, p, primary, false)
                .on_click(cx.listener(|app, _, _, cx| app.close_modal(cx)))
        };
        let action = match self.queue.phase {
            Phase::Running => {
                return footer
                    .child(
                        div()
                            .flex_1()
                            .text_size(px(12.))
                            .text_color(p.muted)
                            .child("You can keep browsing while the export runs."),
                    )
                    .child(close("Run in background", false));
            }
            Phase::Results if self.queue.len() == 0 => return footer.child(close("Done", true)),
            Phase::Results => {
                footer = footer
                    .child(
                        div()
                            .id("export-review")
                            .text_color(p.muted)
                            .tab_index(0)
                            .hover(Styled::underline)
                            .child("Review queue")
                            .on_click(cx.listener(|app, _, _, cx| app.review_queue(cx))),
                    )
                    .child(div().flex_1());
                "Retry failed".to_owned()
            }
            Phase::Review => {
                if !self.queue.single && !self.queue.rows().is_empty() {
                    footer = footer
                        .child(
                            div()
                                .id("export-clear")
                                .text_color(p.muted)
                                .tab_index(0)
                                .hover(Styled::underline)
                                .child("Clear queue")
                                .on_click(cx.listener(|app, _, _, cx| app.clear_queue(cx))),
                        )
                        .child(div().flex_1());
                }
                footer = footer.child(close("Continue browsing", false));
                if self.queue.rows().is_empty() {
                    return footer;
                }
                if self.queue.install {
                    format!("Export {count_label}")
                } else {
                    "Build only".to_owned()
                }
            }
        };
        let disabled = !self.catalog.installs_valid || self.is_busy();
        footer.child(
            theme::button("export-start", action, p, true, disabled).when(!disabled, |el| {
                el.on_click(cx.listener(|app, _, window, cx| app.start_export(window, cx)))
            }),
        )
    }
}

fn direction_label(reverse: bool) -> &'static str {
    if reverse {
        Direction::Reverse
    } else {
        Direction::Forward
    }
    .label()
}
