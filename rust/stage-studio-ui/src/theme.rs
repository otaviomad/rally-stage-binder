use gpui_kit::{Hsla, rgb};
use stage_core::config::StageStatus;

/// Stage Studio dark palette matching `_internal/wr_ui.py`.
pub fn bg() -> Hsla {
    rgb(0x0f1216).into()
}
pub fn panel() -> Hsla {
    rgb(0x161a20).into()
}
pub fn panel2() -> Hsla {
    rgb(0x1c2129).into()
}
pub fn panel_hover() -> Hsla {
    rgb(0x232933).into()
}
pub fn row_selected() -> Hsla {
    rgb(0x2a313c).into()
}
pub fn border() -> Hsla {
    rgb(0x272d36).into()
}
pub fn text() -> Hsla {
    rgb(0xe8ebef).into()
}
pub fn muted() -> Hsla {
    rgb(0x8b94a3).into()
}
pub fn dim() -> Hsla {
    rgb(0x5b6472).into()
}
pub fn accent() -> Hsla {
    rgb(0xff6b2c).into()
}
pub fn ok() -> Hsla {
    rgb(0x3ecf8e).into()
}
pub fn warn() -> Hsla {
    rgb(0xf5b041).into()
}
pub fn danger() -> Hsla {
    rgb(0xef5350).into()
}
pub fn info() -> Hsla {
    rgb(0x58a6ff).into()
}
pub fn tarmac_color() -> Hsla {
    rgb(0x9aa7ff).into()
}
pub fn snow_color() -> Hsla {
    rgb(0x9ee7ff).into()
}
pub fn gravel_color() -> Hsla {
    rgb(0xf5b041).into()
}
pub fn overlay_backdrop() -> Hsla {
    let mut c: Hsla = rgb(0x06080a).into();
    c.a = 0.72;
    c
}

pub fn surface_color(surface: &str) -> Hsla {
    match surface.to_ascii_lowercase().as_str() {
        "tarmac" | "asphalt" => tarmac_color(),
        "snow" | "ice" => snow_color(),
        _ => gravel_color(),
    }
}

pub fn status_colors(status: StageStatus) -> (Hsla, Hsla) {
    let fg = match status {
        StageStatus::Installed => ok(),
        StageStatus::IncompleteInstall => warn(),
        StageStatus::BuiltLocally => info(),
        StageStatus::NotSupported => danger(),
        StageStatus::NotExportedHere => muted(),
    };
    let mut bg_tint = fg;
    bg_tint.a = 0.14;
    (bg_tint, fg)
}
