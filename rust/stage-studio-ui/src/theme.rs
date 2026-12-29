use gpui_kit::component::button::{Button, ButtonCustomVariant, ButtonVariants as _};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Sizable as _, ThemeMode, h_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, BoxShadow, Div, ElementId, FontWeight, Hsla, InteractiveElement, IntoElement,
    ParentElement, PathBuilder, SharedString, Stateful, StatefulInteractiveElement, Styled, canvas,
    div, point, px, relative, rgb,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

// DINish Condensed Heavy, registered as a standalone normal-width family:
// GPUI's DirectWrite backend always requests DWRITE_FONT_STRETCH_NORMAL.
pub(crate) const DISPLAY: &str = "Service Park Display";
pub(crate) const MONO: &str = "IBM Plex Mono";
pub(crate) const UI: &str = "DINish";
pub(crate) const CONTROL: f32 = 34.;
pub(crate) const ACTION: f32 = 44.;

pub(crate) fn load_fonts(cx: &App) -> anyhow::Result<()> {
    cx.text_system().add_fonts(vec![
        Cow::Borrowed(include_bytes!("../fonts/ServiceParkDisplay.ttf")),
        Cow::Borrowed(include_bytes!("../fonts/DINish-Regular.ttf")),
        Cow::Borrowed(include_bytes!("../fonts/DINish-SemiBold.ttf")),
        Cow::Borrowed(include_bytes!("../fonts/DINish-Bold.ttf")),
        Cow::Borrowed(include_bytes!("../fonts/IBMPlexMono-Regular.ttf")),
        Cow::Borrowed(include_bytes!("../fonts/IBMPlexMono-SemiBold.ttf")),
    ])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Appearance {
    #[default]
    System,
    #[serde(alias = "concrete")]
    Light,
    #[serde(alias = "night", alias = "tarmac")]
    Dark,
}

pub(crate) type Palette = &'static Colors;

pub(crate) struct Colors {
    pub(crate) floor: Hsla,
    pub(crate) hatch: Hsla,
    pub(crate) card: Hsla,
    pub(crate) well: Hsla,
    pub(crate) hover: Hsla,
    pub(crate) ink: Hsla,
    pub(crate) muted: Hsla,
    pub(crate) border: Hsla,
    pub(crate) soft: Hsla,
    pub(crate) yellow: Hsla,
    pub(crate) on_yellow: Hsla,
    pub(crate) red: Hsla,
    pub(crate) green: Hsla,
    pub(crate) blue_badge: Hsla,
    pub(crate) plate: Hsla,
    pub(crate) plate_ink: Hsla,
    pub(crate) plate_head: Hsla,
    pub(crate) plate_label: Hsla,
    pub(crate) shadow: Hsla,
    pub(crate) grid: Hsla,
    pub(crate) tarmac: Hsla,
    pub(crate) gravel: Hsla,
    pub(crate) snow: Hsla,
    pub(crate) scrim: Hsla,
}

fn color(value: u32) -> Hsla {
    rgb(value).into()
}

impl Appearance {
    pub(crate) const ALL: [Self; 3] = [Self::System, Self::Light, Self::Dark];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }

    pub(crate) fn resolve(self, system: ThemeMode) -> ThemeMode {
        match self {
            Self::System => system,
            Self::Light => ThemeMode::Light,
            Self::Dark => ThemeMode::Dark,
        }
    }
}

pub(crate) fn palette(mode: ThemeMode) -> Palette {
    use std::sync::LazyLock;
    static LIGHT: LazyLock<Colors> = LazyLock::new(|| Colors {
        floor: color(0xdc_d7_cb),
        hatch: color(0xd2_cc_b9),
        card: color(0xf5_f2_ea),
        well: color(0xe6_e1_d5),
        hover: color(0xdd_d7_c8),
        ink: color(0x18_1a_1c),
        muted: color(0x58_5b_5e),
        border: color(0x18_1a_1c),
        soft: color(0xb9_b2_a2),
        yellow: color(0xe8_b6_19),
        on_yellow: color(0x18_1a_1c),
        red: color(0xc4_31_26),
        green: color(0x26_73_47),
        blue_badge: color(0x2c_5b_82),
        plate: color(0xf5_f2_ea),
        plate_ink: color(0x18_1a_1c),
        plate_head: color(0x18_1a_1c),
        plate_label: color(0xf5_f2_ea),
        shadow: color(0x18_1a_1c),
        grid: color(0xcd_c9_c0),
        tarmac: color(0x32_36_3b),
        gravel: color(0xc7_82_2e),
        snow: color(0x5b_98_c2),
        scrim: color(0x14_16_18).opacity(0.58),
    });
    static DARK: LazyLock<Colors> = LazyLock::new(|| Colors {
        floor: color(0x16_18_1a),
        hatch: color(0x1d_20_23),
        card: color(0x20_23_26),
        well: color(0x11_13_15),
        hover: color(0x27_2b_30),
        ink: color(0xec_ea_e2),
        muted: color(0xa3_a9_ae),
        border: color(0x39_3f_46),
        soft: color(0x35_3b_41),
        yellow: color(0xeb_b9_1e),
        on_yellow: color(0x14_16_18),
        red: color(0xf0_63_54),
        green: color(0x58_c1_83),
        blue_badge: color(0x4c_8b_bf),
        plate: color(0x20_23_26),
        plate_ink: color(0xec_ea_e2),
        plate_head: color(0x11_13_15),
        plate_label: color(0xec_ea_e2),
        shadow: color(0x09_0a_0b),
        grid: color(0x25_27_29),
        tarmac: color(0x6b_73_7d),
        gravel: color(0xd6_8e_38),
        snow: color(0x7b_b7_df),
        scrim: color(0x06_07_08).opacity(0.72),
    });
    match mode {
        ThemeMode::Light => &LIGHT,
        ThemeMode::Dark => &DARK,
    }
}

pub(crate) fn shadow(p: Palette, offset: f32) -> BoxShadow {
    BoxShadow::new(px(offset), px(offset), p.shadow)
}

pub(crate) fn icon(path: &'static str, size: f32) -> impl IntoElement {
    gpui_kit::component::Icon::default()
        .path(path)
        .with_size(px(size))
}

pub(crate) fn chevron(open: bool) -> impl IntoElement {
    icon(
        if open {
            "icons/chevron-down.svg"
        } else {
            "icons/chevron-right.svg"
        },
        14.,
    )
}

pub(crate) fn tooltip(label: impl Into<SharedString>) -> Tooltip {
    Tooltip::new(label.into()).border_2()
}

pub(crate) fn dropdown(id: impl Into<ElementId>, p: Palette, cx: &App) -> Button {
    // The custom variant uses its base color for the border in every state.
    Button::new(id)
        .custom(
            ButtonCustomVariant::new(cx)
                .color(p.border)
                .foreground(p.ink)
                .hover(p.hover)
                .active(p.hover),
        )
        .small()
        .dropdown_caret(true)
        .h(px(CONTROL))
        .px(px(6.))
        .border_2()
        .border_color(p.border)
        .rounded_none()
        .bg(p.well)
        .font_family(UI)
        .text_size(px(14.))
}

pub(crate) fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    p: Palette,
    primary: bool,
    disabled: bool,
) -> Stateful<Div> {
    let (bg, fg) = if disabled {
        (p.well, p.muted)
    } else if primary {
        (p.yellow, p.on_yellow)
    } else {
        (p.card, p.ink)
    };
    h_flex()
        .id(id)
        .justify_center()
        .items_center()
        .flex_shrink_0()
        .h(px(CONTROL))
        .px(px(12.))
        .border_2()
        .border_color(if disabled { p.soft } else { p.border })
        .font_family(UI)
        .text_size(px(14.))
        .line_height(px(18.))
        .font_weight(FontWeight::BOLD)
        .bg(bg)
        .text_color(fg)
        .whitespace_nowrap()
        .when(!disabled, |el| {
            el.tab_index(0)
                .shadow(vec![shadow(p, 2.)])
                .hover(move |el| {
                    el.bg(if primary {
                        p.yellow.blend(color(0xff_ff_ff).opacity(0.12))
                    } else {
                        p.hover
                    })
                })
                .focus_visible(move |el| el.border_color(p.blue_badge))
                .active(|el| el.relative().top(px(2.)).left(px(2.)).shadow(Vec::new()))
        })
        .child(label.into())
}

fn stripes(ink: Hsla, width: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            let mut path = PathBuilder::fill();
            let height = bounds.size.height;
            let step = px(width);
            let top = bounds.top();
            let mut x = bounds.left() - step;
            while x < bounds.right() + height {
                path.move_to(point(x, top));
                path.line_to(point(x + step, top));
                path.line_to(point(x + step - height, top + height));
                path.line_to(point(x - height, top + height));
                path.close();
                x += step * 2.;
            }
            if let Ok(path) = path.build() {
                window.paint_path(path, ink);
            }
        },
    )
    .size_full()
}

pub(crate) fn tape(p: Palette, height: f32) -> impl IntoElement {
    div()
        .w_full()
        .h(px(height))
        .flex_shrink_0()
        .overflow_hidden()
        .bg(p.on_yellow)
        .child(stripes(p.yellow, 11.))
}

pub(crate) fn hatch(p: Palette) -> impl IntoElement {
    div()
        .absolute()
        .inset_0()
        .overflow_hidden()
        .bg(p.floor)
        .child(stripes(p.hatch, 13.))
}

pub(crate) fn ribbon(p: Palette, split: [u8; 3], height: f32) -> impl IntoElement {
    h_flex().w_full().h(px(height)).flex_shrink_0().children(
        split
            .into_iter()
            .zip([p.tarmac, p.gravel, p.snow])
            .filter(|(percent, _)| *percent > 0)
            .map(|(percent, color)| {
                div()
                    .h_full()
                    .w(relative(f32::from(percent) / 100.))
                    .bg(color)
            }),
    )
}

pub(crate) fn surface_text(split: [u8; 3]) -> String {
    use std::fmt::Write as _;
    let mut label = String::new();
    for (pct, name) in split.into_iter().zip(["Tarmac", "Gravel", "Snow"]) {
        if pct > 0 {
            if !label.is_empty() {
                label.push_str(" / ");
            }
            let _ = write!(label, "{pct}% {name}");
        }
    }
    label
}
