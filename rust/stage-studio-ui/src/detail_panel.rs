pub(crate) mod route_map;

use crate::app::StageStudioApp;
use crate::queue::Direction;
use crate::state::StageItem;
use crate::theme::{self, DISPLAY, MONO, Palette, UI};
use gpui_kit::base::SelectableText;
use gpui_kit::component::{h_flex, scroll::ScrollableElement as _, tooltip::Tooltip, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, Toggled, Window, div, px, relative,
};
use stage_core::config::{STAGE_PREFIX, StageStatus};

impl StageStudioApp {
    pub(crate) fn render_right_pane(
        &self,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) -> impl IntoElement {
        let p = self.colors();
        let viewport = window.viewport_size();
        let width = f32::from(viewport.width);
        let height = f32::from(viewport.height);
        let pane_width = (width * 0.33).clamp((width * 0.4).clamp(280., 350.), 475.);
        let compact = height <= 710. || pane_width < 350.;
        let pane = v_flex()
            .id("stage-roadbook")
            .role(Role::Group)
            .aria_label("Stage roadbook")
            .w(px(pane_width))
            .flex_none()
            .h_full()
            .min_h_0()
            .overflow_hidden()
            .border_l_2()
            .border_color(p.border)
            .bg(p.card)
            .text_color(p.muted);
        let Some(primary) = self.selected_stage() else {
            return pane
                .items_center()
                .justify_center()
                .child("Select a stage to see its roadbook.");
        };

        let reverse = primary
            .partner_slug
            .as_deref()
            .and_then(|slug| self.catalog.stage(slug));
        let direction = self.direction(primary);
        let active = match direction {
            Direction::Reverse => reverse.unwrap_or(primary),
            Direction::Forward | Direction::Both => primary,
        };
        let key = SharedString::from(primary.base_key.clone());
        let queued = self.queue.contains(&key);
        let busy = self.is_busy();
        let sheet = v_flex()
            .flex_1()
            .min_h_0()
            .p(px(if compact {
                11.
            } else {
                (width * 0.016).clamp(15., 25.)
            }))
            .gap(px(if compact {
                10.
            } else {
                (height * 0.028).clamp(16., 29.)
            }))
            .overflow_y_scrollbar()
            .child(door_plate(
                primary,
                active,
                p,
                (width * 0.02).clamp(23., 30.),
            ))
            .child(route_map::render(
                active,
                direction,
                p,
                (height - 477.).min(height * 0.24).clamp(98., 225.),
            ))
            .when(reverse.is_some(), |sheet| {
                sheet.child(direction_switch(&key, direction, queued, busy, p, cx))
            })
            .when(active.status == StageStatus::IncompleteInstall, |sheet| {
                sheet.child(
                    div()
                        .id("roadbook-repair")
                        .role(Role::Button)
                        .flex_none()
                        .text_size(px(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(p.red)
                        .when(busy, |el| el.opacity(0.5))
                        .when(!busy, |el| {
                            el.tab_index(0)
                                .hover(Styled::underline)
                                .focus_visible(Styled::underline)
                                .on_click(
                                    cx.listener(|this, _, _, cx| this.open_maintenance_modal(cx)),
                                )
                        })
                        .child("Incomplete installation: Open maintenance"),
                )
            })
            .child(self.details(primary, reverse, cx));
        pane.child(sheet)
            .child(self.roadbook_actions(key, queued, compact, window, cx))
    }

    fn details(
        &self,
        primary: &StageItem,
        reverse: Option<&StageItem>,
        cx: &mut Context<'_, Self>,
    ) -> Div {
        let p = self.colors();
        v_flex()
            .flex_none()
            .gap(px(12.))
            .text_size(px(13.))
            .child(
                h_flex()
                    .gap(px(5.))
                    .id("roadbook-details")
                    .role(Role::Button)
                    .aria_expanded(self.details_open)
                    .tab_index(0)
                    .hover(move |style| style.text_color(p.ink))
                    .focus_visible(move |style| style.text_color(p.ink).underline())
                    .child(theme::chevron(self.details_open))
                    .child("Stage details")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.details_open = !this.details_open;
                        cx.notify();
                    })),
            )
            .when(self.details_open, |details| {
                details.children(std::iter::once(primary).chain(reverse).map(variant_details))
            })
    }

    fn roadbook_actions(
        &self,
        key: SharedString,
        queued: bool,
        compact: bool,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) -> impl IntoElement {
        let p = self.colors();
        let reason = self.convert_reason();
        let busy = self.is_busy();
        let focus = window.use_state(cx, |_, cx| cx.focus_handle().tab_index(0).tab_stop(true));
        let keyboard_focus = window.last_input_was_keyboard() && focus.read(cx).is_focused(window);
        let convert = theme::button("roadbook-convert", "CONVERT", p, true, reason.is_some())
            .role(Role::Button)
            .track_focus(focus.read(cx))
            .w_full()
            .font_family(DISPLAY)
            .font_weight(FontWeight::EXTRA_BOLD)
            .text_size(px(18.))
            .line_height(px(22.))
            .h(px(theme::ACTION))
            .px(px(5.))
            .when_some(reason, |button, message| {
                button
                    .border_dashed()
                    .border_color(p.muted)
                    .focus_visible(move |style| style.border_color(p.blue_badge))
                    .aria_description(message)
                    .tooltip(move |window, cx| {
                        Tooltip::element(move |_, _| reason_tip(message, p))
                            .p_0()
                            .border_0()
                            .bg(p.ink)
                            .build(window, cx)
                    })
            })
            .when(reason.is_none(), |button| {
                button.on_click(cx.listener(|this, _, _, cx| this.review_single(cx)))
            });
        let queue_label = match (queued, window.viewport_size().width < px(825.)) {
            (false, _) => "ADD TO QUEUE",
            (true, true) => "REMOVE",
            (true, false) => "REMOVE FROM QUEUE",
        };
        let queue_action = theme::button(
            "roadbook-queue",
            queue_label,
            p,
            self.queue.len() > 0 && !queued,
            busy,
        )
        .role(Role::Button)
        .aria_label(if queued {
            "Remove from queue"
        } else {
            "Add to queue"
        })
        .flex_1()
        .flex_grow(3.)
        .min_w_0()
        .h(px(theme::ACTION))
        .px(px(5.))
        .font_family(DISPLAY)
        .font_weight(FontWeight::EXTRA_BOLD)
        .text_size(px(18.))
        .line_height(px(22.))
        .when(!busy, |button| {
            button.on_click(cx.listener(move |this, _, _, cx| this.toggle_queue(&key, cx)))
        });

        h_flex()
            .flex_none()
            .border_t_2()
            .border_color(p.soft)
            .bg(p.well)
            .gap(px(12.))
            .px(px(if compact { 16. } else { 21. }))
            .pt(px(if compact { 12. } else { 17. }))
            .pb(px(if compact { 15. } else { 20. }))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .flex_grow(2.)
                    .min_w_0()
                    .child(convert)
                    .when_some(reason.filter(|_| keyboard_focus), |el, message| {
                        el.child(reason_tip(message, p).absolute().bottom(px(54.)).left_0())
                    }),
            )
            .child(queue_action)
    }
}

fn reason_tip(reason: &'static str, p: Palette) -> Div {
    div()
        .bg(p.ink)
        .text_color(p.card)
        .font_family(UI)
        .text_size(px(13.))
        .line_height(px(17.))
        .w(px(258.))
        .px(px(13.))
        .py(px(10.))
        .shadow(vec![theme::shadow(p, 2.)])
        .child(reason)
}

fn status_label(status: StageStatus) -> &'static str {
    match status {
        StageStatus::Installed => "IN ACR",
        StageStatus::IncompleteInstall => "INCOMPLETE",
        StageStatus::BuiltLocally => "BUILT",
        StageStatus::NotExportedHere => "READY",
        StageStatus::NotSupported => "UNSUPPORTED",
    }
}

fn door_plate(primary: &StageItem, stage: &StageItem, p: Palette, title_size: f32) -> Div {
    let border = p.border;
    let muted = p.plate_ink.opacity(0.68);
    let header = h_flex()
        .justify_between()
        .gap(px(8.))
        .px(px(10.))
        .py(px(6.))
        .bg(p.plate_head)
        .text_color(p.plate_label)
        .font_weight(FontWeight::BOLD)
        .child(
            div()
                .id("roadbook-rally")
                .min_w_0()
                .truncate()
                .child(format!(
                    "{} | {}",
                    stage.rally_name.to_uppercase(),
                    stage.fia_code
                ))
                .tooltip({
                    let rally = SharedString::from(stage.rally_name.clone());
                    move |window, cx| theme::tooltip(rally.clone()).build(window, cx)
                }),
        )
        .when(stage.status != StageStatus::NotExportedHere, |el| {
            el.child(div().flex_none().child(status_label(stage.status)))
        });
    let badge = roadbook_number(stage, p, border);
    let name = v_flex()
        .flex_1()
        .min_w_0()
        .justify_center()
        .px(px(12.))
        .gap(px(4.))
        .child(
            div()
                .font_family(DISPLAY)
                .font_weight(FontWeight::EXTRA_BOLD)
                .text_size(px(title_size))
                .line_height(px(title_size))
                .line_clamp(2)
                .child(primary.display_name.to_uppercase()),
        )
        .child(
            h_flex()
                .gap(px(15.))
                .text_size(px(13.))
                .child(stage.route.distance_label())
                .when(stage.route.is_real_spline, |line| {
                    line.child(
                        div()
                            .text_color(muted)
                            .child(format!("+{} m", stage.route.elev_gain_m)),
                    )
                }),
        );
    v_flex()
        .flex_none()
        .font_family(MONO)
        .text_size(px(11.))
        .line_height(px(14.))
        .font_weight(FontWeight::SEMIBOLD)
        .bg(p.plate)
        .text_color(p.plate_ink)
        .border_2()
        .border_color(border)
        .shadow(vec![theme::shadow(p, 2.)])
        .child(header)
        .child(h_flex().h(px(84.)).items_stretch().child(badge).child(name))
        .child(
            div()
                .border_t_2()
                .border_color(border)
                .child(theme::ribbon(p, stage.split, 6.)),
        )
        .child(
            div()
                .px(px(10.))
                .py(px(6.))
                .text_color(muted)
                .child(theme::surface_text(stage.split)),
        )
}

fn roadbook_number(stage: &StageItem, p: Palette, border: gpui_kit::Hsla) -> Div {
    let sss = stage.ss_code == "SSS";
    let number = stage.ss_code.strip_prefix("SS ").unwrap_or(&stage.ss_code);
    v_flex()
        .flex_none()
        .w(relative(0.22))
        .justify_center()
        .items_center()
        .bg(p.yellow)
        .text_color(p.on_yellow)
        .border_r_2()
        .border_color(border)
        .font_weight(FontWeight::BOLD)
        .child(
            div()
                .text_size(px(10.))
                .child(if sss { "SUPER" } else { "STAGE" }),
        )
        .child(
            div()
                .font_family(DISPLAY)
                .font_weight(FontWeight::EXTRA_BOLD)
                .text_size(px(if sss { 36. } else { 40. }))
                .line_height(px(40.))
                .child(number.to_owned()),
        )
}

fn direction_switch(
    key: &SharedString,
    active: Direction,
    queued: bool,
    busy: bool,
    p: Palette,
    cx: &mut Context<'_, StageStudioApp>,
) -> Div {
    let choices = Direction::ALL
        .into_iter()
        .enumerate()
        .map(|(index, direction)| {
            let selected = active == direction;
            h_flex()
                .id(("roadbook-direction", index))
                .role(Role::Button)
                .aria_toggled(if selected {
                    Toggled::True
                } else {
                    Toggled::False
                })
                .flex_1()
                .h_full()
                .justify_center()
                .when(index > 0, |el| el.border_l_2().border_color(p.border))
                .bg(if selected { p.ink } else { p.well })
                .text_color(if selected { p.card } else { p.muted })
                .font_family(UI)
                .font_weight(FontWeight::SEMIBOLD)
                .text_size(px(14.))
                .child(direction.label())
                .when(!busy, |el| {
                    let key = key.clone();
                    el.tab_index(0)
                        .when(!selected, |el| {
                            el.hover(move |style| style.bg(p.hover).text_color(p.ink))
                        })
                        .focus_visible(Styled::underline)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.set_direction(&key, direction, cx);
                        }))
                })
        });
    v_flex()
        .flex_none()
        .gap(px(8.))
        .child(
            h_flex()
                .justify_between()
                .font_family(MONO)
                .font_weight(FontWeight::BOLD)
                .text_size(px(11.))
                .line_height(px(14.))
                .child("DIRECTION")
                .when(queued, |label| label.child("IN QUEUE")),
        )
        .child(
            h_flex()
                .id("roadbook-directions")
                .role(Role::Group)
                .aria_label("Direction")
                .h(px(theme::CONTROL))
                .border_2()
                .border_color(p.border)
                .when(busy, |el| el.opacity(0.35))
                .children(choices),
        )
}

fn variant_details(stage: &StageItem) -> Div {
    let index = usize::from(stage.reverse);
    let direction = if stage.reverse {
        Direction::Reverse
    } else {
        Direction::Forward
    };
    v_flex()
        .gap(px(3.))
        .child(format!(
            "{} | {}",
            direction.label(),
            status_label(stage.status)
        ))
        .child(
            div()
                .font_family(MONO)
                .text_size(px(10.))
                .child(SelectableText::new(
                    ("roadbook-output", index),
                    format!("{STAGE_PREFIX}_{}_P", stage.slug),
                )),
        )
}
