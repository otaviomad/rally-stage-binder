use std::sync::Arc;
use std::time::Duration;

use crate::queue::Direction;
use crate::route_preview::StageRoutePreview;
use crate::state::StageItem;
use crate::theme::{MONO, Palette};
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Animation, AnimationExt as _, App, Bounds, Div, FontWeight, Hsla, InteractiveElement,
    IntoElement, ParentElement, PathBuilder, Pixels, Point, Role, SharedString,
    StatefulInteractiveElement, Styled, TextAlign, TextRun, Window, canvas, div, fill, font, point,
    px, quad, size,
};

pub(super) fn render(stage: &StageItem, direction: Direction, p: Palette, height: f32) -> Div {
    let route = stage.route.clone();
    let available = route.points.len() >= 2;
    let (heading, description) = if route.is_real_spline {
        ("ROADBOOK", "Stage route map and elevation profile")
    } else {
        (
            "ILLUSTRATIVE ROUTE",
            "Illustration, not the actual stage route",
        )
    };
    v_flex()
        .flex_none()
        .overflow_hidden()
        .border_2()
        .border_color(p.border)
        .bg(p.well)
        .font_family(MONO)
        .text_size(px(10.))
        .line_height(px(13.))
        .text_color(p.muted)
        .child(
            h_flex()
                .justify_between()
                .px(px(9.))
                .py(px(5.))
                .border_b_2()
                .border_color(p.soft)
                .font_weight(FontWeight::BOLD)
                .child(heading)
                .child(
                    h_flex()
                        .gap(px(4.))
                        .when(direction == Direction::Both, |el| el.child("BOTH  |  "))
                        .child("TC")
                        .child(crate::theme::icon("icons/arrow-right.svg", 13.))
                        .child("FF"),
                ),
        )
        .child(
            div()
                .id(direction.label())
                .role(Role::Image)
                .aria_label(if available {
                    description
                } else {
                    "Route unavailable"
                })
                .relative()
                .h(px(height + 12.))
                .child(
                    div().size_full().with_animation(
                        SharedString::from(stage.slug.clone()),
                        Animation::new(Duration::from_millis(420))
                            .with_easing(|t| 1. - (1. - t).powi(2)),
                        move |el, progress| el.child(plot(route.clone(), p, progress, true)),
                    ),
                )
                .when(!available, |el| {
                    el.child(
                        h_flex()
                            .absolute()
                            .inset_0()
                            .justify_center()
                            .text_size(px(11.))
                            .child("Route unavailable"),
                    )
                }),
        )
}

pub(crate) fn thumbnail(route: Arc<StageRoutePreview>, p: Palette) -> Div {
    div()
        .h(px(92.))
        .w_full()
        .flex_none()
        .bg(p.well)
        .child(plot(route, p, 1., false))
}

fn plot(
    route: Arc<StageRoutePreview>,
    p: Palette,
    progress: f32,
    labels: bool,
) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, cx| {
            paint_grid(bounds, p.grid, window);
            if let [start, .., finish] = route.points.as_slice() {
                let map = ViewBox::fit(bounds);
                map.paint_elevation(&route.elev_profile, p.ink, window);
                map.paint_spline(&route.points, progress, p, window);
                for (control, at) in [(Control::Start, start), (Control::Finish, finish)] {
                    map.paint_control(control, *at, labels, p, window, cx);
                }
            }
        },
    )
    .size_full()
}

fn paint_grid(bounds: Bounds<Pixels>, color: Hsla, window: &mut Window) {
    let mut x = bounds.left();
    while x < bounds.right() {
        let line = Bounds::new(point(x, bounds.top()), size(px(1.), bounds.size.height));
        window.paint_quad(fill(line, color));
        x += px(16.);
    }
    let mut y = bounds.top();
    while y < bounds.bottom() {
        let line = Bounds::new(point(bounds.left(), y), size(bounds.size.width, px(1.)));
        window.paint_quad(fill(line, color));
        y += px(16.);
    }
}

#[derive(Clone, Copy)]
enum Control {
    Start,
    Finish,
}

/// The catalog normalizes the route into a 280 × 124 roadbook, including the
/// elevation strip. Fit it uniformly so the route never stretches on resize.
struct ViewBox {
    origin: Point<Pixels>,
    scale: f32,
}

impl ViewBox {
    fn fit(bounds: Bounds<Pixels>) -> Self {
        let width = f32::from(bounds.size.width);
        let height = f32::from(bounds.size.height);
        let scale = ((width - 12.) / 280.).min((height - 12.) / 124.);
        let origin = point(
            bounds.left() + px((width - 280. * scale) / 2.),
            bounds.top() + px((height - 124. * scale) / 2.),
        );
        Self { origin, scale }
    }

    fn at(&self, x: f32, y: f32) -> Point<Pixels> {
        point(
            self.origin.x + px(x * self.scale),
            self.origin.y + px(y * self.scale),
        )
    }

    fn paint_elevation(&self, heights: &[f64], ink: Hsla, window: &mut Window) {
        if heights.len() < 2 {
            return;
        }
        let step = 280. / (heights.len() - 1) as f32;
        let mut area = PathBuilder::fill();
        let mut ridge = PathBuilder::stroke(px(1.2 * self.scale));
        area.move_to(self.at(0., 124.));
        for (index, &height) in heights.iter().enumerate() {
            let pt = self.at(index as f32 * step, 122. - height as f32 * 0.2);
            area.line_to(pt);
            if index == 0 {
                ridge.move_to(pt);
            } else {
                ridge.line_to(pt);
            }
        }
        area.line_to(self.at(280., 124.));
        area.close();
        if let Ok(path) = area.build() {
            window.paint_path(path, ink.opacity(0.22));
        }
        if let Ok(path) = ridge.build() {
            window.paint_path(path, ink.opacity(0.55));
        }
    }

    fn paint_spline(&self, points: &[[f64; 2]], progress: f32, p: Palette, window: &mut Window) {
        if progress <= 0. {
            return;
        }
        let mut halo = PathBuilder::stroke(px(5.8 * self.scale));
        let mut route = PathBuilder::stroke(px(2.8 * self.scale));
        let first = self.at(points[0][0] as f32, points[0][1] as f32);
        halo.move_to(first);
        route.move_to(first);
        // Trace by distance, not sample index. Static maps skip the length pass.
        let distance = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
        let mut remaining = if progress < 1. {
            points.windows(2).map(|w| distance(w[0], w[1])).sum::<f64>() * f64::from(progress)
        } else {
            f64::INFINITY
        };
        for segment in points.windows(2) {
            let [mut x, mut y] = segment[1];
            if remaining.is_finite() {
                let [ax, ay] = segment[0];
                let length = distance(segment[0], segment[1]);
                if length > remaining {
                    let t = remaining / length;
                    x = ax + t * (x - ax);
                    y = ay + t * (y - ay);
                }
                remaining -= length;
            }
            let pt = self.at(x as f32, y as f32);
            halo.line_to(pt);
            route.line_to(pt);
            if remaining <= 0. {
                break;
            }
        }
        if let Ok(path) = halo.build() {
            window.paint_path(path, p.card.opacity(0.88));
        }
        if let Ok(path) = route.build() {
            window.paint_path(path, p.red);
        }
    }

    fn paint_control(
        &self,
        control: Control,
        [x, y]: [f64; 2],
        labels: bool,
        p: Palette,
        window: &mut Window,
        cx: &mut App,
    ) {
        let (x, y) = (x as f32, y as f32);
        let (label, color, radius, width, offset) = match control {
            Control::Start => ("TC", p.green, 5.25, 20., if x > 230. { -27. } else { 7. }),
            Control::Finish => ("FF", p.ink, 0., 21., if x < 48. { 7. } else { -28. }),
        };
        let side = px(self.scale * 10.5);
        window.paint_quad(quad(
            Bounds::new(self.at(x - 5.25, y - 5.25), size(side, side)),
            px(radius * self.scale),
            color,
            px(1.5 * self.scale),
            p.card,
            gpui_kit::BorderStyle::default(),
        ));
        if !labels {
            return;
        }
        let rect = Bounds::new(
            self.at(x + offset, y - 7.5),
            size(px(width * self.scale), px(13. * self.scale)),
        );
        window.paint_quad(quad(
            rect,
            px(self.scale),
            color,
            px(self.scale),
            p.border,
            gpui_kit::BorderStyle::default(),
        ));
        let run = TextRun {
            len: label.len(),
            font: font(MONO).bold(),
            color: p.card,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let line = window
            .text_system()
            .shape_line(label.into(), px(8. * self.scale), &[run], None);
        let _ = line.paint(
            rect.origin,
            rect.size.height,
            TextAlign::Center,
            Some(rect.size.width),
            window,
            cx,
        );
    }
}
