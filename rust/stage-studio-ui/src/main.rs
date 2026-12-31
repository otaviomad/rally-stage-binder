#![cfg_attr(not(test), windows_subsystem = "windows")]

mod alpha_modal;
mod app;
mod detail_panel;
mod export_modal;
mod footer;
mod header;
mod jobs;
mod maintenance_modal;
mod queue;
mod route_preview;
mod settings_modal;
mod sidebar;
mod stage_table;
mod state;
mod theme;
mod util;

use crate::app::StageStudioApp;
use crate::state::find_tool_root;
use gpui_kit::{AppContext as _, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};

fn main() {
    let root = find_tool_root();
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            if let Err(error) = theme::load_fonts(cx) {
                eprintln!("Could not register bundled typefaces: {error:#}");
            }
            let bounds = Bounds::centered(None, size(px(960.), px(600.)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(640.), px(560.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("Rally Stage Binder".into()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();
            if let Err(error) = gpui_kit::open_window(options, cx, move |window, cx| {
                cx.new(|cx| StageStudioApp::new(root, window, cx))
            }) {
                eprintln!("Could not open Rally Stage Binder: {error:#}");
                cx.quit();
            }
        });
}
