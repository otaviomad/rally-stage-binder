use crate::app::StageStudioApp;
use crate::settings_modal::{heading, row};
use crate::theme::{self, Palette};
use crate::util::ISSUES_URL;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::{
    Context, FontWeight, HighlightStyle, InteractiveElement, InteractiveText, IntoElement,
    ParentElement, Role, StatefulInteractiveElement, Styled, StyledText, UnderlineStyle, div, px,
    relative,
};

const TITLE: &str = "Beware, this is alpha software!";
const LINK_LABEL: &str = "GitHub";
const BODY_TEXT: &str = "Expect visual and physics jank. Some stuff may not compile well! \
Pacenotes may also not work properly. If you encounter any issues, please open an issue in our GitHub.";

impl StageStudioApp {
    pub(crate) fn render_alpha_notice(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        let header = row()
            .flex_none()
            .bg(p.plate_head)
            .text_color(p.plate_label)
            .pl(px(20.))
            .pr(px(14.))
            .h(px(48.))
            .child(
                heading(TITLE)
                    .flex_1()
                    .min_w_0()
                    .text_size(px(22.))
                    .line_height(px(27.)),
            )
            .child(
                div()
                    .id("modal-close")
                    .tab_index(0)
                    .role(Role::Button)
                    .aria_label("Close")
                    .flex()
                    .flex_none()
                    .size(px(32.))
                    .items_center()
                    .justify_center()
                    .hover(|s| s.text_color(p.yellow))
                    .child(theme::icon("icons/close.svg", 20.))
                    .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
            );
        let footer = h_flex()
            .flex_none()
            .items_center()
            .justify_end()
            .px(px(20.))
            .pt(px(12.))
            .pb(px(14.))
            .bg(p.well)
            .border_t_2()
            .border_color(p.border)
            .child(
                theme::button("alpha-notice-dismiss", "Got it", p, true, false)
                    .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
            );
        let card = v_flex()
            .id(TITLE)
            .occlude()
            .tab_group()
            .role(Role::Dialog)
            .aria_label(TITLE)
            .w(px(520.))
            .max_w_full()
            .max_h(relative(1.))
            .border_2()
            .border_color(p.border)
            .bg(p.card)
            .text_color(p.ink)
            .font_family(theme::UI)
            .text_size(px(14.))
            .line_height(px(20.))
            .shadow(vec![theme::shadow(p, 5.)])
            .child(header)
            .child(theme::tape(p, 6.))
            .child(alpha_notice_body(p))
            .child(footer);

        // Backdrop is a sibling behind the occluded card so clicking inside the card
        // or activating the GitHub link never triggers backdrop dismissal.
        div()
            .relative()
            .size_full()
            .p(px(16.))
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .id("alpha-notice-backdrop")
                    .absolute()
                    .inset_0()
                    .bg(p.scrim)
                    .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
            )
            .child(card)
    }
}

fn alpha_notice_body(p: Palette) -> impl IntoElement {
    let highlight = HighlightStyle {
        color: Some(p.blue_badge),
        font_weight: Some(FontWeight::SEMIBOLD),
        underline: Some(UnderlineStyle {
            thickness: px(1.),
            color: Some(p.blue_badge),
            wavy: false,
        }),
        ..Default::default()
    };
    let link_range = BODY_TEXT
        .find(LINK_LABEL)
        .map(|start| start..start + LINK_LABEL.len());
    let highlights = link_range.clone().map(|range| (range, highlight));
    let text = StyledText::new(BODY_TEXT).with_highlights(highlights);
    let interactive = match link_range {
        Some(range) => {
            InteractiveText::new("alpha-notice-body", text).on_click(vec![range], |_, _, cx| {
                cx.open_url(ISSUES_URL);
            })
        }
        None => InteractiveText::new("alpha-notice-body", text),
    };
    div().px(px(20.)).py(px(18.)).child(interactive)
}
