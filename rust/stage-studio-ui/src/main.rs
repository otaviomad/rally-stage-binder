#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod jobs;
mod state;
mod theme;

use crate::app::StageStudioApp;
use crate::state::find_tool_root;
use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::*;

fn main() {
    let root = find_tool_root();
    gpui_kit::application().run(move |cx| {
        gpui_kit::init(cx);
        Theme::change(ThemeMode::Dark, None, cx);

        let bounds = Bounds::centered(None, size(px(1320.), px(840.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(1080.), px(680.))),
            titlebar: Some(TitlebarOptions {
                title: Some("Stage Studio".into()),
                ..Default::default()
            }),
            ..Default::default()
        };

        gpui_kit::open_window(options, cx, move |window, cx| {
            cx.new(|cx| StageStudioApp::new(root, window, cx))
        })
        .expect("Failed to open Stage Studio window");
    });
}
