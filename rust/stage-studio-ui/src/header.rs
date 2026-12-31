use crate::app::{ActiveModal, StageStudioApp};
use crate::queue::Phase;
use crate::theme::{self, Palette};
use crate::util::ISSUES_URL;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled, div, px, svg, transparent_black,
};

impl StageStudioApp {
    pub(crate) fn render_header(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        let servicing = self.is_busy() && self.queue.phase != Phase::Running;
        let label = if servicing {
            "MAINTENANCE".into()
        } else {
            match self.queue.phase {
                Phase::Review => format!("QUEUE   |   {}", self.queue.len()),
                Phase::Running => {
                    let pct =
                        (self.queue.overall_progress().clamp(0.0, 0.99) * 100.0).round() as u32;
                    if self.queue.total() == 1 {
                        format!("EXPORTING  {pct}%")
                    } else {
                        format!(
                            "EXPORTING  {}/{} · {pct}%",
                            self.queue.completed(),
                            self.queue.total()
                        )
                    }
                }
                Phase::Results if self.queue.failed() == 0 => "RESULTS".into(),
                Phase::Results => format!("RESULTS   |   {} TO RETRY", self.queue.failed()),
            }
        };
        let highlighted = self.queue.phase != Phase::Review || self.queue.len() > 0;
        h_flex()
            .flex_shrink_0()
            .w_full()
            .h(px(68.))
            .px(px(18.))
            .gap(px(14.))
            .border_b_2()
            .border_color(p.border)
            .bg(p.card)
            .child(brand(p))
            .child(div().flex_1())
            .when(!self.catalog.installs_valid, |bar| {
                bar.child(
                    theme::button("paths", "Check game folders", p, false, false)
                        .border_color(p.red)
                        .on_click(
                            cx.listener(|this, _, window, cx| this.open_settings_modal(window, cx)),
                        ),
                )
            })
            .child(report_issue_button(p))
            .child(
                theme::button("queue", label, p, highlighted, false)
                    .font_family(theme::DISPLAY)
                    .font_weight(FontWeight::EXTRA_BOLD)
                    .text_size(px(17.))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if servicing {
                            this.open_maintenance_modal(cx);
                        } else {
                            this.active_modal = ActiveModal::Export;
                            cx.notify();
                        }
                    })),
            )
            .child(
                theme::button("settings", "", p, false, self.is_busy())
                    .w(px(theme::CONTROL))
                    .px_0()
                    .aria_label("Settings")
                    .tooltip(|window, cx| theme::tooltip("Settings").build(window, cx))
                    .child(
                        svg()
                            .path("icons/settings.svg")
                            .size(px(19.))
                            .text_color(p.ink),
                    )
                    .when(!self.is_busy(), |b| {
                        b.on_click(
                            cx.listener(|this, _, window, cx| this.open_settings_modal(window, cx)),
                        )
                    }),
            )
    }
}

fn brand(p: Palette) -> impl IntoElement {
    h_flex()
        .items_stretch()
        .border_2()
        .border_color(p.plate_head)
        .shadow(vec![theme::shadow(p, 2.)])
        .child(
            v_flex()
                .w(px(128.))
                .bg(p.plate)
                .child(
                    div()
                        .bg(p.plate_head)
                        .text_color(p.plate_label)
                        .text_center()
                        .font_family(theme::MONO)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(10.))
                        .line_height(px(14.))
                        .child("RALLY STAGE BINDER"),
                )
                .child(
                    h_flex()
                        .h(px(26.))
                        .justify_center()
                        .gap(px(6.))
                        .text_color(p.plate_ink)
                        .font_family(theme::DISPLAY)
                        .font_weight(FontWeight::EXTRA_BOLD)
                        .text_size(px(21.))
                        .line_height(px(24.))
                        .child("WRCG")
                        .child(
                            svg()
                                .path("icons/arrow-right.svg")
                                .size(px(17.))
                                .text_color(p.plate_ink),
                        )
                        .child("ACR"),
                ),
        )
        .child(
            v_flex()
                .w(px(12.))
                .border_l_2()
                .border_color(p.plate_head)
                .child(div().flex_1().bg(p.yellow))
                .child(div().flex_1().bg(p.red)),
        )
}

fn report_issue_button(p: Palette) -> impl IntoElement {
    h_flex()
        .id("report-issue")
        .role(Role::Link)
        .aria_label("Report an issue on GitHub")
        .tooltip(|window, cx| theme::tooltip("Report an issue on GitHub").build(window, cx))
        .tab_index(0)
        .flex_shrink_0()
        .h(px(theme::CONTROL))
        .px(px(10.))
        .gap(px(6.))
        .items_center()
        .border_2()
        .border_color(transparent_black())
        .cursor_pointer()
        .font_family(theme::UI)
        .text_size(px(13.))
        .line_height(px(18.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(p.muted)
        .whitespace_nowrap()
        .hover(move |el| el.bg(p.hover).border_color(p.soft).text_color(p.ink))
        .focus_visible(move |el| el.border_color(p.blue_badge).text_color(p.ink))
        .active(move |el| el.bg(p.well).text_color(p.ink))
        .child("Report an issue")
        .child(theme::icon("icons/github.svg", 15.))
        .on_click(|_, _, cx| cx.open_url(ISSUES_URL))
}
