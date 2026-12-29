use crate::app::StageStudioApp;
use crate::state::open_logs_folder;
use crate::theme;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::{
    ClipboardItem, Context, IntoElement, ParentElement, StatefulInteractiveElement, Styled, div, px,
};

impl StageStudioApp {
    pub(crate) fn render_logs(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let p = self.colors();
        let file = self
            .last_log_file
            .as_ref()
            .and_then(|path| path.file_name())
            .map_or_else(
                || "Session log".into(),
                |name| name.to_string_lossy().into_owned(),
            );
        v_flex()
            .gap(px(8.))
            .min_h_0()
            .child(
                h_flex()
                    .gap(px(9.))
                    .child(
                        div()
                            .flex_1()
                            .truncate()
                            .font_family(theme::MONO)
                            .text_size(px(11.))
                            .child(file),
                    )
                    .child(
                        theme::button("copy-log", "Copy log", p, false, self.logs.is_empty())
                            .h(px(26.))
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.logs.is_empty() {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        this.logs.join("\n"),
                                    ));
                                }
                            })),
                    )
                    .child(
                        theme::button("open-logs", "Open folder", p, false, false)
                            .h(px(26.))
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Err(e) = open_logs_folder(&this.catalog.root) {
                                    this.push_log(&format!("Could not open logs folder: {e}"));
                                    cx.notify();
                                }
                            })),
                    )
                    .child(
                        theme::button("clear-logs", "Clear", p, false, self.logs.is_empty())
                            .h(px(26.))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.logs.clear();
                                cx.notify();
                            })),
                    ),
            )
            .child(
                v_flex()
                    .h(px(135.))
                    .p_2()
                    .bg(p.well)
                    .border_2()
                    .border_color(p.soft)
                    .overflow_y_scrollbar()
                    .font_family(theme::MONO)
                    .text_size(px(11.))
                    .children(self.logs.iter().rev().map(|line| {
                        div()
                            .flex_shrink_0()
                            .text_color(if line.contains("ERROR:") {
                                p.red
                            } else {
                                p.ink
                            })
                            .child(line.clone())
                    })),
            )
    }
}
