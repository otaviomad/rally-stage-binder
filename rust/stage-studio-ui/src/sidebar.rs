use crate::app::StageStudioApp;
use crate::state::LocationGroup;
use crate::theme;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::v_flex;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, Toggled, div, px,
};

impl StageStudioApp {
    pub(crate) fn render_left_pane(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        div()
            .flex_none()
            .w(px(74.))
            .h_full()
            .min_h_0()
            .bg(p.well)
            .border_r_2()
            .border_color(p.border)
            .child(
                v_flex()
                    .size_full()
                    .gap(px(4.))
                    .py(px(6.))
                    .px(px(6.))
                    .overflow_y_scrollbar()
                    .id("rally-rail")
                    .child(self.rally_plate(None, cx))
                    .children(
                        self.catalog
                            .locations
                            .iter()
                            .map(|location| self.rally_plate(Some(location), cx)),
                    ),
            )
    }

    fn rally_plate(
        &self,
        location: Option<&LocationGroup>,
        cx: &Context<'_, Self>,
    ) -> impl IntoElement + use<> {
        let p = self.colors();
        let (key, name, installed, total) = if let Some(rally) = location {
            (
                Some(rally.key.as_str()),
                rally.label.as_str(),
                rally.installed_count,
                rally.total_count,
            )
        } else {
            let (installed, total) = self.catalog.stage_counts();
            (None, "All rallies", installed, total)
        };
        let selected = self.selected_location.as_deref() == key;
        let code = SharedString::from(key.unwrap_or("ALL").to_owned());
        let noun = if total == 1 { "stage" } else { "stages" };
        let label = SharedString::from(format!("{name}: {installed}/{total} {noun} installed"));
        let ink = if selected { p.on_yellow } else { p.ink };

        v_flex()
            .id(code.clone())
            .role(Role::Button)
            .aria_label(label.clone())
            .aria_toggled(if selected {
                Toggled::True
            } else {
                Toggled::False
            })
            .flex_none()
            .size(px(60.))
            .items_center()
            .gap(px(3.))
            .justify_center()
            .border_2()
            .border_color(p.border)
            .bg(if selected { p.yellow } else { p.card })
            .text_color(ink)
            .when(selected, |plate| plate.shadow(vec![theme::shadow(p, 2.)]))
            .tooltip(move |window, cx| {
                theme::tooltip(label.clone())
                    .px(px(10.))
                    .py(px(6.))
                    .bg(p.ink)
                    .border_color(p.ink)
                    .text_color(p.card)
                    .font_family(theme::UI)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_size(px(13.))
                    .build(window, cx)
            })
            .tab_index(0)
            .when(!selected, |plate| plate.hover(|style| style.bg(p.hover)))
            .focus_visible(|style| style.border_color(p.ink).shadow(vec![theme::shadow(p, 2.)]))
            .on_click(cx.listener({
                let rally = key.map(str::to_owned);
                move |this, _, _, cx| {
                    this.selected_location.clone_from(&rally);
                    this.ensure_valid_selection();
                    cx.notify();
                }
            }))
            .child(
                div()
                    .font_family(theme::DISPLAY)
                    .font_weight(FontWeight::EXTRA_BOLD)
                    .text_size(px(19.))
                    .line_height(px(19.))
                    .child(code),
            )
            .child(
                div()
                    .font_family(theme::MONO)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if selected { ink } else { p.muted })
                    .text_size(px(10.))
                    .line_height(px(11.))
                    .child(format!("{installed}/{total}")),
            )
    }
}
