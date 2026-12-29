use crate::app::{Filter, StageStudioApp};
use crate::state::StageItem;
use crate::theme::{self, Palette};
use gpui_kit::component::input::Input;
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Icon, IconName, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, Div, Focusable as _, FontWeight, Hsla, InteractiveElement, IntoElement,
    ParentElement, Pixels, Role, SharedString, Size, StatefulInteractiveElement, Styled, Toggled,
    Window, container_query, div, px,
};
use serde::{Deserialize, Serialize};
use stage_core::config::StageStatus;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum StageView {
    #[default]
    List,
    Grid,
}

impl StageStudioApp {
    pub(crate) fn render_center_pane(cx: &mut Context<'_, Self>) -> impl IntoElement {
        container_query(cx.processor(|this, size: Size<Pixels>, window, cx| {
            this.render_ledger(size.width, window, cx)
        }))
        .flex_1()
        .min_w_0()
        .min_h_0()
    }

    fn render_ledger(&self, width: Pixels, window: &Window, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        let compact = width <= px(600.);
        let narrow = width < px(456.);
        let stages = self.filtered_stages();
        let count = stages.len();
        let list = v_flex()
            .size_full()
            .p(px(if compact { 12. } else { 16. }))
            .gap(px(if compact { 10. } else { 12. }))
            .overflow_y_scrollbar()
            .id("stage-ledger")
            .when(count == 0, |list| {
                list.items_center().child(
                    div()
                        .my(px(24.))
                        .px(px(18.))
                        .py(px(14.))
                        .max_w(px(460.))
                        .bg(p.card)
                        .border_2()
                        .border_color(p.border)
                        .shadow(vec![theme::shadow(p, 2.)])
                        .child("No stages match this rally or filter."),
                )
            })
            .when(self.prefs.stage_view == StageView::List, |list| {
                list.children(
                    stages
                        .iter()
                        .map(|stage| self.stage_card(stage, compact, narrow, cx)),
                )
            })
            .when(self.prefs.stage_view == StageView::Grid, |list| {
                let columns = if narrow { 1 } else { 2 };
                list.children(stages.chunks(columns).map(|group| {
                    h_flex()
                        .w_full()
                        .flex_none()
                        .gap(px(12.))
                        .children(
                            group
                                .iter()
                                .map(|stage| self.stage_card(stage, compact, narrow, cx)),
                        )
                        .when(group.len() < columns, |row| row.child(div().flex_1()))
                }))
            });

        v_flex()
            .size_full()
            .min_w_0()
            .min_h_0()
            .text_color(p.ink)
            .child(self.ledger_header(count, width, compact, window, cx))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .overflow_hidden()
                    .bg(p.floor)
                    .child(theme::hatch(p))
                    .child(list),
            )
    }

    fn ledger_header(
        &self,
        count: usize,
        width: Pixels,
        compact: bool,
        window: &Window,
        cx: &Context<'_, Self>,
    ) -> Div {
        let p = self.colors();
        let focused = self.search_input.focus_handle(cx).is_focused(window);
        // Resolve the heading from the full rally, even if a search hid every stage.
        let (fia, title) = self
            .selected_location
            .as_deref()
            .and_then(|code| {
                self.catalog
                    .stages
                    .iter()
                    .find(|stage| stage.rally_code == code)
            })
            .map_or(("WRC", "All rallies"), |stage| {
                (stage.fia_code.as_str(), stage.rally_name.as_str())
            });
        let noun = if count == 1 { "STAGE" } else { "STAGES" };
        let title_size = (width * 0.04).clamp(px(24.), px(32.));
        let heading = v_flex()
            .min_w_0()
            .flex_1()
            .gap(px(3.))
            .child(
                div()
                    .font_family(theme::MONO)
                    .text_color(p.muted)
                    .text_size(px(10.))
                    .line_height(px(13.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(format!("FIA {fia} | {count} {noun}")),
            )
            .child(
                div()
                    .font_family(theme::DISPLAY)
                    .font_weight(FontWeight::EXTRA_BOLD)
                    .text_size(title_size)
                    .line_height(title_size)
                    .truncate()
                    .child(title.to_uppercase()),
            );
        let controls = h_flex()
            .flex_none()
            .h(px(theme::CONTROL))
            .gap(px(8.))
            .w(if compact {
                width - px(24.)
            } else {
                (width * 0.44).clamp(px(270.), px(390.))
            })
            .child(
                h_flex()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .bg(p.well)
                    .border_2()
                    .border_color(if focused { p.yellow } else { p.border })
                    .child(
                        Input::new(&self.search_input)
                            .aria_label("Search stages")
                            .small()
                            .appearance(false)
                            .cleanable(true)
                            .text_color(p.ink)
                            .font_family(theme::UI)
                            .text_size(px(14.)),
                    ),
            )
            .child(self.status_filter(cx))
            .child(self.rescan_button(cx));

        h_flex()
            .flex_none()
            .bg(p.card)
            .border_b_2()
            .border_color(p.border)
            .px(px(if compact { 12. } else { 16. }))
            .py(px(if compact { 10. } else { 12. }))
            .gap(px(if compact { 9. } else { 12. }))
            .when(compact, |header| header.flex_col().items_stretch())
            .child(
                h_flex()
                    .min_w_0()
                    .gap(px(10.))
                    .when(!compact, Styled::flex_1)
                    .child(heading)
                    .child(self.view_switch(cx)),
            )
            .child(controls)
    }

    fn view_switch(&self, cx: &Context<'_, Self>) -> Div {
        let p = self.colors();
        h_flex()
            .flex_none()
            .h(px(theme::CONTROL))
            .border_2()
            .border_color(p.border)
            .children([(StageView::List, "LIST"), (StageView::Grid, "GRID")].map(
                |(view, label)| {
                    let active = self.prefs.stage_view == view;
                    h_flex()
                        .id(label)
                        .role(Role::Button)
                        .aria_label(format!("{label} view"))
                        .aria_toggled(if active {
                            Toggled::True
                        } else {
                            Toggled::False
                        })
                        .tab_index(0)
                        .w(px(46.))
                        .h_full()
                        .justify_center()
                        .bg(if active { p.ink } else { p.well })
                        .text_color(if active { p.card } else { p.ink })
                        .font_family(theme::DISPLAY)
                        .font_weight(FontWeight::EXTRA_BOLD)
                        .text_size(px(15.))
                        .focus_visible(Styled::underline)
                        .when(!active, |el| {
                            el.hover(|s| s.bg(p.hover)).on_click(cx.listener(
                                move |this, _, _, cx| {
                                    this.prefs.stage_view = view;
                                    if let Err(e) = this.prefs.save(&this.catalog.root) {
                                        this.status_text =
                                            format!("Could not save stage view: {e:#}");
                                        this.status_tone = crate::app::StatusTone::Error;
                                    }
                                    cx.notify();
                                },
                            ))
                        })
                        .child(label)
                },
            ))
    }

    fn status_filter(&self, cx: &Context<'_, Self>) -> AnyElement {
        let p = self.colors();
        let selected = self.filter;
        let trigger = theme::dropdown("stage-status", p, cx)
            .accessibility_label("Filter by stage status")
            .label(selected.label())
            .w(px(102.));

        let app = cx.entity();
        trigger
            .dropdown_menu(move |mut menu, _, _| {
                for filter in Filter::ALL {
                    let app = app.clone();
                    menu = menu.item(
                        PopupMenuItem::new(filter.label())
                            .checked(selected == filter)
                            .on_click(move |_, _, cx| {
                                app.update(cx, |this, cx| {
                                    this.filter = filter;
                                    this.ensure_valid_selection();
                                    cx.notify();
                                });
                            }),
                    );
                }
                menu.min_w(px(126.))
            })
            .into_any_element()
    }

    fn rescan_button(&self, cx: &Context<'_, Self>) -> impl IntoElement + use<> {
        const LABEL: &str = "Rescan stages and installed packages";
        let p = self.colors();
        let busy = self.is_busy();
        h_flex()
            .id("rescan-stages")
            .role(Role::Button)
            .aria_label(LABEL)
            .flex_none()
            .size(px(theme::CONTROL))
            .justify_center()
            .bg(p.card)
            .border_2()
            .border_color(p.border)
            .tooltip(|window, cx| theme::tooltip(LABEL).build(window, cx))
            .when(busy, |button| button.opacity(0.45))
            .when(!busy, |button| {
                button
                    .tab_index(0)
                    .hover(|style| style.bg(p.hover))
                    .focus_visible(|style| style.border_color(p.yellow))
                    .on_click(cx.listener(|this, _, _, cx| this.refresh_status(cx)))
            })
            .child(
                Icon::new(IconName::RefreshCw)
                    .with_size(px(16.))
                    .text_color(p.ink),
            )
    }

    fn stage_card(
        &self,
        stage: &StageItem,
        compact: bool,
        narrow: bool,
        cx: &Context<'_, Self>,
    ) -> impl IntoElement + use<> {
        let p = self.colors();
        let selected = self.selected_slug.as_deref() == Some(stage.base_key.as_str());
        let key = SharedString::from(stage.base_key.clone());
        let title = SharedString::from(stage.display_name.clone());
        let grid = self.prefs.stage_view == StageView::Grid;
        let card = h_flex()
            .id(key.clone())
            .role(Role::Button)
            .aria_label(title.clone())
            .aria_toggled(if selected {
                Toggled::True
            } else {
                Toggled::False
            })
            .min_w_0()
            .bg(p.card)
            .border_2()
            .border_color(if (grid || narrow) && selected {
                p.yellow
            } else {
                p.border
            })
            .shadow(vec![theme::shadow(p, 2.)])
            .tab_index(0)
            .hover(|style| style.bg(p.hover))
            .focus_visible(|style| style.bg(p.hover))
            .on_click(cx.listener({
                let key = key.clone();
                move |this, _, _, cx| {
                    this.selected_slug = Some(key.to_string());
                    cx.notify();
                }
            }));
        let queue = self.queue_button(stage, key, cx);
        if grid || narrow {
            return card
                .when(grid, Styled::flex_1)
                .when(!grid, |card| card.w_full().flex_none())
                .flex_col()
                .items_stretch()
                .child(self.card_heading(stage, title, p))
                .when(grid, |card| {
                    card.child(crate::detail_panel::route_map::thumbnail(
                        stage.route.clone(),
                        p,
                    ))
                })
                .child(
                    h_flex()
                        .px(px(9.))
                        .py(px(6.))
                        .gap(px(6.))
                        .when(grid, |line| line.border_t_2().border_color(p.soft))
                        .font_family(theme::MONO)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(11.))
                        .child(stage.route.distance_label())
                        .children(self.status_stamp(stage, p))
                        .child(div().flex_1())
                        .child(queue),
                )
                .child(theme::ribbon(p, stage.split, 5.));
        }
        card.w_full()
            .flex_none()
            .pr(px(if compact { 10. } else { 14. }))
            .child(ss_plate(&stage.ss_code, selected, p).self_stretch())
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .px(px(if compact { 10. } else { 14. }))
                    .py(px(if compact { 8. } else { 10. }))
                    .gap(px(if compact { 5. } else { 6. }))
                    .child(self.card_title(stage, title, compact))
                    .child(card_meta(stage, p))
                    .child(theme::ribbon(p, stage.split, 3.)),
            )
            .child(queue)
    }

    fn card_heading(&self, stage: &StageItem, title: SharedString, p: Palette) -> Div {
        let selected = self.selected_slug.as_deref() == Some(&stage.base_key);
        h_flex()
            .gap(px(7.))
            .px(px(8.))
            .h(px(34.))
            .border_b_2()
            .border_color(p.border)
            .child(
                div()
                    .flex_none()
                    .px(px(4.))
                    .border_2()
                    .border_color(p.border)
                    .bg(if selected { p.yellow } else { p.well })
                    .text_color(if selected { p.on_yellow } else { p.ink })
                    .font_family(theme::MONO)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_size(px(10.))
                    .child(format!("{} {}", stage.rally_code, stage.ss_code)),
            )
            .child(
                div()
                    .id("grid-title")
                    .min_w_0()
                    .truncate()
                    .font_family(theme::DISPLAY)
                    .font_weight(FontWeight::EXTRA_BOLD)
                    .text_size(px(17.))
                    .child(title.to_uppercase())
                    .tooltip(move |window, cx| theme::tooltip(title.clone()).build(window, cx)),
            )
    }

    fn card_title(&self, stage: &StageItem, title: SharedString, compact: bool) -> Div {
        let p = self.colors();
        h_flex()
            .gap(px(9.))
            .whitespace_nowrap()
            .child(
                div()
                    .id("stage-title")
                    .min_w_0()
                    .truncate()
                    .font_family(theme::DISPLAY)
                    .font_weight(FontWeight::EXTRA_BOLD)
                    .text_size(px(if compact { 19. } else { 21. }))
                    .line_height(px(if compact { 20. } else { 22. }))
                    .child(title.to_uppercase())
                    .tooltip(move |window, cx| theme::tooltip(title.clone()).build(window, cx)),
            )
            .when(self.selected_location.is_none(), |row| {
                let rally = SharedString::from(stage.rally_name.clone());
                row.child(
                    div()
                        .id("stage-rally")
                        .flex_none()
                        .font_family(theme::MONO)
                        .text_color(p.muted)
                        .text_size(px(11.))
                        .line_height(px(14.))
                        .child(stage.rally_code.clone())
                        .tooltip(move |window, cx| theme::tooltip(rally.clone()).build(window, cx)),
                )
            })
            .children(self.status_stamp(stage, p))
    }

    fn status_stamp(&self, stage: &StageItem, p: Palette) -> Option<Div> {
        let (label, bg) = match self.aggregate_status(stage) {
            StageStatus::NotExportedHere => return None,
            StageStatus::IncompleteInstall => ("INCOMPLETE", p.red),
            StageStatus::BuiltLocally => ("BUILT", p.blue_badge),
            StageStatus::NotSupported => ("UNSUPPORTED", p.well),
            StageStatus::Installed => {
                let partial = stage.status != StageStatus::Installed
                    || stage
                        .partner_slug
                        .as_deref()
                        .and_then(|slug| self.catalog.stage(slug))
                        .is_some_and(|partner| partner.status != StageStatus::Installed);
                (if partial { "1/2 IN ACR" } else { "IN ACR" }, p.green)
            }
        };
        let ink = if bg == p.well {
            p.muted
        } else if bg.l > 0.48 {
            p.on_yellow
        } else {
            Hsla::white()
        };
        Some(
            div()
                .flex_none()
                .ml_auto()
                .px(px(6.))
                .py(px(1.))
                .border_2()
                .border_color(if bg == p.well { p.soft } else { p.border })
                .bg(bg)
                .font_family(theme::MONO)
                .font_weight(FontWeight::BOLD)
                .text_color(ink)
                .text_size(px(10.))
                .line_height(px(13.))
                .child(label),
        )
    }

    fn queue_button(
        &self,
        stage: &StageItem,
        key: SharedString,
        cx: &Context<'_, Self>,
    ) -> impl IntoElement + use<> {
        let p = self.colors();
        let busy = self.is_busy();
        let queued = self.queue.contains(&stage.base_key);
        let direction = self.direction(stage).label();
        let (verb, target) = if queued {
            ("Remove", "from")
        } else {
            ("Add", "to")
        };
        let label = SharedString::from(format!(
            "{verb} {} ({direction}) {target} queue",
            stage.display_name
        ));
        theme::button("quick-queue", "", p, queued, busy)
            .role(Role::Button)
            .aria_label(label.clone())
            .px_0()
            .w(px(theme::CONTROL))
            .tooltip(move |window, cx| theme::tooltip(label.clone()).build(window, cx))
            .when(!busy, |button| {
                button.on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.toggle_queue(&key, cx);
                }))
            })
            .child(theme::icon(
                if queued {
                    "icons/minus.svg"
                } else {
                    "icons/plus.svg"
                },
                19.,
            ))
    }
}

fn ss_plate(code: &str, selected: bool, p: Palette) -> Div {
    let (label, number) = if code == "SSS" {
        ("SUPER", code)
    } else {
        ("SS", code.trim_start_matches("SS").trim_start())
    };
    v_flex()
        .flex_none()
        .w(px(56.))
        .items_center()
        .justify_center()
        .bg(if selected { p.yellow } else { p.well })
        .text_color(if selected { p.on_yellow } else { p.ink })
        .border_r_2()
        .border_color(p.border)
        .child(
            div()
                .font_family(theme::MONO)
                .font_weight(FontWeight::BOLD)
                .text_size(px(10.))
                .line_height(px(13.))
                .child(label),
        )
        .child(
            div()
                .font_family(theme::DISPLAY)
                .font_weight(FontWeight::EXTRA_BOLD)
                .text_size(px(27.))
                .line_height(px(27.))
                .child(number.to_owned()),
        )
}

fn card_meta(stage: &StageItem, p: Palette) -> Div {
    let surface = SharedString::from(if stage.split == [0; 3] {
        stage.surface.clone()
    } else {
        theme::surface_text(stage.split)
    });
    let field = || div().border_l_2().border_color(p.soft).pl(px(9.));
    h_flex()
        .gap(px(9.))
        .whitespace_nowrap()
        .font_family(theme::MONO)
        .text_size(px(11.))
        .line_height(px(14.))
        .text_color(p.muted)
        .child(
            div()
                .flex_none()
                .font_weight(FontWeight::BOLD)
                .text_color(p.ink)
                .child(stage.route.distance_label()),
        )
        .when(stage.route.is_real_spline, |line| {
            line.child(
                field()
                    .id("stage-gain")
                    .flex_none()
                    .tooltip(|window, cx| theme::tooltip("Elevation gain").build(window, cx))
                    .child(format!("+{} m", stage.route.elev_gain_m)),
            )
        })
        .child(
            field()
                .id("stage-surface")
                .min_w_0()
                .truncate()
                .child(surface.clone())
                .tooltip(move |window, cx| theme::tooltip(surface.clone()).build(window, cx)),
        )
}
